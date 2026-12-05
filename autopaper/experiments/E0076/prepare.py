"""用 E7 在固定 500 图上的回答制备玩家 B 的过滤发布包。"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import sys
import time
from collections.abc import Callable
from pathlib import Path

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch
from torch import Tensor, nn

from autopaper.experiments.E0001.run import seed_training
from autopaper.experiments.E0071 import a as basis
from autopaper.experiments.E0071.a_model import load_train
from autopaper.experiments.E0071.release_probe import BATCH_SIZE, checked_inputs
from autopaper.experiments.E0074.prepare import save_bundle
from autopaper.experiments.E0076 import inputs, train_a
from config import load_config


def load_teacher(teacher: str) -> tuple[nn.Module, str]:
    """在可信侧返回核验通过的正常 CPU 模型和状态指纹。"""
    if teacher not in inputs.TEACHERS:
        raise ValueError(f"未知 E0076 A 条件：{teacher}")
    model, digest, _ = train_a.validated_final()
    return model, digest


@torch.inference_mode()
def query_probabilities(model: nn.Module, digest: str, images: Tensor,
                        device: torch.device, check_time: Callable[[], None]) -> Tensor:
    """沿用 E0074 的输入顺序和 softmax 精度，拒绝发布下溢概率。"""
    estimated = []
    model.to(device)
    try:
        for batch in images.split(BATCH_SIZE):
            check_time()
            logits = model(batch.to(device)).double()
            if not torch.isfinite(logits).all():
                raise ValueError("E7 查询产生非有限 logits。")
            estimated.append(logits.softmax(dim=1).float().cpu())
    finally:
        model.cpu()
    probabilities = torch.cat(estimated)
    zeros = int((probabilities == 0).sum())
    if zeros:
        path = train_a.OUTPUT / "query_underflow.json"
        path.write_text(json.dumps({"float32_zeros": zeros, "teacher_sha256": digest}) + "\n",
                        encoding="utf-8")
        raise ValueError(f"E7 查询的 {zeros} 项 float32 概率下溢，未发布。")
    return probabilities


def prepare_queries(teacher: str, model: nn.Module, digest: str, images: Tensor,
                    device: torch.device, check_time: Callable[[], None]) -> None:
    """核对现有发布包，复用同一端点和固定图片的查询。"""
    state = model.state_dict()
    probabilities = None
    missing = []
    for visibility in inputs.VISIBILITIES:
        check_time()
        path = inputs.bundle_path(teacher, visibility)
        if not path.is_file():
            missing.append(visibility)
            continue
        bundle = inputs.load_bundle(teacher, visibility)
        if (bundle["metadata"]["teacher_sha256"] != digest or not torch.equal(bundle["images"], images)
                or any(not torch.equal(value, state[name]) for name, value in bundle["visible_state"].items())
                or (probabilities is not None and not torch.equal(probabilities, bundle["probabilities"]))):
            raise ValueError(f"E7 的 {visibility} 查询缓存与当前端点、图片或另一个发布包不符。")
        probabilities = bundle["probabilities"]

    if probabilities is None:
        probabilities = query_probabilities(model, digest, images, device, check_time)
    for visibility in missing:
        check_time()
        save_bundle(inputs.bundle_path(teacher, visibility), teacher, visibility, inputs.FORMAT,
                    inputs.visible_template(visibility), model, digest, images, probabilities)
    print(f"E7 查询包已核验，最低概率 {probabilities.min().item():.6e}。", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", choices=inputs.TEACHERS, default="E7")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--max-seconds", type=float, required=True)
    args = parser.parse_args()
    if not math.isfinite(args.max_seconds) or args.max_seconds <= 0:
        parser.error("时间预算须为有限正数。")
    started = time.monotonic()

    def check_time() -> None:
        if time.monotonic() - started >= args.max_seconds:
            raise TimeoutError("达到本次墙钟额度。")

    def work() -> None:
        torch.set_num_threads(4)
        seed_training(load_config(seed=basis.A_SEED))
        model, digest = load_teacher(args.teacher)
        check_time()
        train_images, _ = load_train()
        images, _ = checked_inputs(train_images)
        prepare_queries(args.teacher, model, digest, images, torch.device(args.device), check_time)

    if args.device == "cpu":
        work()
        return
    basis.LOCK.parent.mkdir(parents=True, exist_ok=True)
    with basis.LOCK.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("E0001.lock 已被其他 GPU 实验占用。")
        work()


if __name__ == "__main__":
    main()
