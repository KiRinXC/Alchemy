"""核验 A 端点并制备固定查询发布包及训练集探针。"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import sys
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from unittest.mock import patch
from zipfile import ZipFile

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch

from autopaper.experiments.E0001.run import seed_training
from autopaper.experiments.E0071 import a as basis, release_probe
from autopaper.experiments.E0071.a_model import StrippedModel, load_train, make_model
from autopaper.experiments.E0072.inputs import load_bundle as load_reference
from autopaper.experiments.E0074 import inputs, train_a
from config import load_config


def load_teacher(teacher: str):
    """在 CPU 核验干预端点、冻结状态及训练起点后返回合法模型。"""
    checkpoint = train_a.load_state(train_a.source_path(teacher))
    state = checkpoint["state_dict"]
    digest = inputs.state_digest(state)
    model = make_model().eval().requires_grad_(False)
    template = model.state_dict()
    if (state.keys() != template.keys() or any(
        (value.shape, value.dtype) != (template[name].shape, template[name].dtype)
        or not torch.isfinite(value).all() for name, value in state.items()
    )):
        raise ValueError(f"{teacher} 模型状态不符合公开结构。")
    model.load_state_dict(state, strict=True)
    if teacher == "E0":
        if (checkpoint["epoch"] != 69 or checkpoint["selection"]["accuracy"] != 61.72
                or checkpoint["metadata"]["seed"] != 42):
            raise ValueError("E0 与锁定的旧 A 不符。")
        return model, digest

    epoch = 0 if teacher == "E1" else basis.EPOCHS
    training = train_a.training_config(teacher) if teacher in train_a.OBJECTIVES else basis.TRAINING
    frozen = basis.bn_digest(model)
    if (checkpoint["epoch"] != epoch or checkpoint["sha256"] != digest or checkpoint["training"] != training
            or frozen != checkpoint["frozen_bn_sha256"]):
        raise ValueError(f"{teacher} 的训练端点或 BN 指纹不符。")
    if teacher in train_a.OBJECTIVES:
        initial = train_a.initial_payload(teacher)
        if checkpoint["init_sha256"] != initial["sha256"] or frozen != initial["frozen_bn_sha256"]:
            raise ValueError(f"{teacher} 端点与锁定起点不一致。")
    elif teacher == "E5":
        initial = train_a.load_state(train_a.source_path("E1"))
        if checkpoint["init_sha256"] != initial["sha256"] or frozen != initial["frozen_bn_sha256"]:
            raise ValueError("E5 端点与原 E0071 合法初值不一致。")
    return model, digest


def probe_path(teacher: str) -> Path:
    if teacher == "E5":
        return release_probe.PROBE
    if teacher not in inputs.TEACHERS:
        raise ValueError(f"未知 A 条件：{teacher}")
    return inputs.HERE / f"results/probe/{teacher}/weights/last.pth"


def load_probe(teacher: str, teacher_sha: str | None = None) -> dict:
    """在 CPU 按 E0071 的训练集探针协议核验端点。"""
    if teacher_sha is None:
        _, teacher_sha = load_teacher(teacher)
    with patch.object(release_probe, "PROBE", probe_path(teacher)):
        return release_probe.load_probe(teacher_sha)


def load_evaluation(teacher: str):
    """在 CPU 同时重载合法 A、剥离模型及探针；剥离模型保持批统计。"""
    model, digest = load_teacher(teacher)
    return model, StrippedModel(model).train().requires_grad_(False), load_probe(teacher, digest)


def save_bundle(path: Path, teacher: str, visibility: str, scheme: str, expected: dict,
                model, digest: str, images: torch.Tensor, probabilities: torch.Tensor) -> None:
    state = model.state_dict()
    visible = {name: state[name].detach().clone(memory_format=torch.contiguous_format)
               for name in expected}
    metadata = {"format": scheme, "teacher": teacher, "visibility": visibility, "teacher_sha256": digest,
                "images_sha256": inputs.state_digest({"images": images}),
                "probabilities_sha256": inputs.state_digest({"probabilities": probabilities}),
                "visible_sha256": inputs.state_digest(visible)}
    bundle = {"visible_state": visible, "images": images.clone(memory_format=torch.contiguous_format),
              "probabilities": probabilities.clone(memory_format=torch.contiguous_format), "metadata": metadata}
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(bundle, temporary)
        saved = train_a.load_state(temporary)
        inputs.validate_bundle(saved, teacher, visibility, scheme, expected)
        if saved["metadata"] != metadata:
            raise ValueError("写盘后的发布元数据不符。")
        with ZipFile(temporary) as archive:
            storage = sorted(member.file_size for member in archive.infolist() if "/data/" in member.filename)
        if storage != sorted(value.numel() * value.element_size() for value in [images, probabilities, *visible.values()]):
            raise ValueError("发布档案存在额外张量储存。")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def existing_query(teacher, digest, images):
    """从已验证包取出训练图及对应 A 概率，避免额外查询。"""
    if teacher in ("E0", "E5"):
        bundle = load_reference("old" if teacher == "E0" else "new", "blackbox")
    else:
        query = inputs.bundle_path(teacher, "blackbox")
        if not query.is_file():
            return None
        bundle = inputs.load_bundle(teacher, "blackbox")
    if bundle["metadata"]["teacher_sha256"] != digest or not torch.equal(bundle["images"], images):
        raise ValueError(f"{teacher} 的已有查询缓存与 A 或图序不符。")
    return bundle["probabilities"]


@torch.inference_mode()
def query_probabilities(teacher, model, digest, images, device, check_time):
    """用固定 500 图按 E0071 批大小查询一次，记录下溢并拒绝发布。"""
    rows = []
    model.to(device)
    try:
        for batch in images.split(release_probe.BATCH_SIZE):
            check_time()
            logits = model(batch.to(device)).double()
            if not torch.isfinite(logits).all():
                raise ValueError(f"{teacher} 查询产生非有限 logits。")
            rows.append(logits.softmax(dim=1).float().cpu())
    finally:
        model.cpu()
    probabilities = torch.cat(rows)
    zeros = int((probabilities == 0).sum())
    if zeros:
        path = inputs.HERE / f"results/a/{teacher}/query_underflow.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"float32_zeros": zeros, "teacher_sha256": digest}) + "\n", encoding="utf-8")
        raise ValueError(f"{teacher} 查询发生 float32 下溢，{zeros} 个零概率；已记录，未发布。")
    return probabilities


def prepare_queries(teacher, model, digest, images, device, check_time):
    probabilities = existing_query(teacher, digest, images)
    if probabilities is None:
        probabilities = query_probabilities(teacher, model, digest, images, device, check_time)
    for visibility in inputs.VISIBILITIES:
        expected = inputs.visible_template(visibility)
        save_bundle(inputs.bundle_path(teacher, visibility), teacher, visibility, inputs.FORMAT,
                    expected, model, digest, images, probabilities)
    print(f"{teacher} 查询包已核验，最低概率 {probabilities.min().item():.6e}。", flush=True)


def prepare_probe(teacher, model, digest, train_images, labels, device, check_time):
    """原样运行 E0071 探针；E5 原探针通过核验后直接使用。"""
    path = probe_path(teacher)
    if teacher == "E5" or path.is_file():
        load_probe(teacher, digest)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with patch.multiple(release_probe, PROBE=path, atomic_save=lambda value, target: basis.save_checkpoint(target, value)):
            release_probe.prepare_probe(model, digest, train_images, labels, device, check_time)
    print(f"{teacher} 训练集探针已核验。", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", required=True, choices=inputs.TEACHERS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--max-seconds", type=float, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--release-only", action="store_true")
    mode.add_argument("--probe-only", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.max_seconds) or args.max_seconds <= 0:
        parser.error("时间预算须为有限正数。")
    started = time.monotonic()

    def check_time():
        if time.monotonic() - started >= args.max_seconds:
            raise TimeoutError("达到本次墙钟额度。")

    def work():
        torch.set_num_threads(4)
        seed_training(load_config(seed=42))
        device = torch.device(args.device)
        model, digest = load_teacher(args.teacher)
        train_images, labels = load_train()
        if not args.probe_only:
            images, _ = release_probe.checked_inputs(train_images)
            prepare_queries(args.teacher, model, digest, images, device, check_time)
        if not args.release_only:
            prepare_probe(args.teacher, model, digest, train_images, labels, device, check_time)

    if args.device == "cuda":
        basis.LOCK.parent.mkdir(parents=True, exist_ok=True)
        with basis.LOCK.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            work()
    else:
        work()


if __name__ == "__main__":
    main()
