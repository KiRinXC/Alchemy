"""使用 E0071 训练循环完成四个 A 目标消融。"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import signal
import sys
import time
from pathlib import Path

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch
from torch import nn
from torch.nn import functional as F

from autopaper.experiments.E0071 import a as original
from autopaper.experiments.E0071.a_model import make_model

HERE = Path(__file__).resolve().parent
PRIVATE_INIT = original.OUTPUT / "weights/init.pth"
PRIVATE_LAST = original.OUTPUT / "weights/last.pth"
OBJECTIVES = {"E2": (), "E3": ("kl",), "E4": ("relation",), "E6": ("kl", "relation")}
BASE_TRAINING = original.TRAINING
BASE_STEP = original.train_step


def source_path(teacher: str) -> Path:
    """定位每个角色的固定端点权重。"""
    if teacher == "E0":
        return original.SOURCE_PATH
    if teacher == "E1":
        return PRIVATE_INIT
    if teacher == "E5":
        return PRIVATE_LAST
    if teacher in OBJECTIVES:
        return HERE / f"results/a/{teacher}/weights/last.pth"
    raise ValueError(f"未知 A 条件：{teacher}")


def load_state(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def initial_payload(teacher: str) -> dict:
    """拷贝起点状态并核对现有私有初值或旧 A 的出处。"""
    source = load_state(source_path("E0" if teacher == "E6" else "E1"))
    state = source["state_dict"]
    digest = original.state_digest(state)
    model = make_model()
    model.load_state_dict(state, strict=True)
    frozen = original.bn_digest(model)
    if teacher == "E6":
        if source["epoch"] != 69 or source["selection"]["accuracy"] != 61.72 or source["metadata"]["seed"] != 42:
            raise ValueError("E6 起点与已锁定旧 A 不符。")
    elif source["epoch"] != 0 or source["sha256"] != digest or source["frozen_bn_sha256"] != frozen:
        raise ValueError("消融起点与固定的 E0071 合法初值不符。")
    return {"state_dict": state, "sha256": digest, "epoch": 0, "frozen_bn_sha256": frozen,
            "training": training_config(teacher)}


def training_config(teacher: str) -> dict:
    return BASE_TRAINING | {"teacher": teacher, "strip_objectives": OBJECTIVES[teacher]}


def ablation_step(terms: tuple[str, ...], model, stripped, optimizer, params, inputs, labels):
    """保持基线 CE 和统计，仅按角色切换剥离损失的梯度。"""
    if terms == ("kl", "relation"):
        return BASE_STEP(model, stripped, optimizer, params, inputs, labels)
    optimizer.zero_grad(set_to_none=True)
    clean = model(inputs)
    ce = F.cross_entropy(clean, labels)
    with torch.set_grad_enabled(bool(terms)):
        features, strip_logits = stripped(inputs)
        entropy, kl, relation = original.strip_losses(features, strip_logits)
    auxiliary = {"kl": kl, "relation": relation}
    loss = ce
    for name in terms:
        loss = loss + auxiliary[name]
    loss.backward()
    nn.utils.clip_grad_norm_(params, BASE_TRAINING["clip"], foreach=True)
    optimizer.step()
    with torch.no_grad():
        correct = clean.argmax(dim=1).eq(labels).float().mean() * 100
        return torch.stack((ce, entropy, kl, relation, correct))


def run(teacher: str, args, started: float, interrupted) -> None:
    """向基线循环注入角色专属起点、损失和输出目录。"""
    from functools import partial
    from unittest.mock import patch

    output = source_path(teacher).parents[1]

    def initialize(path, train_images, config):
        payload = initial_payload(teacher)
        original.save_checkpoint(path, payload)
        return payload

    # 基线循环负责批序、调度、共享 BN、逐轮和批中断恢复。
    with patch.multiple(original, OUTPUT=output, TRAINING=training_config(teacher),
                        initialize=initialize, train_step=partial(ablation_step, OBJECTIVES[teacher])):
        original.run(args, started, interrupted)


def verify_output(teacher: str) -> None:
    """在 CPU 核验四个训练消融的固定端点并写入概要指标。"""
    last = source_path(teacher)
    if not last.is_file():
        raise SystemExit(f"{teacher} 缺少第 100 轮最终权重，暂不能生成摘要。")
    torch.set_num_threads(2)
    reference = initial_payload(teacher)
    start, end = load_state(last.with_name("init.pth")), load_state(last)
    initial, final = start["state_dict"], end["state_dict"]
    training = training_config(teacher)
    initial_sha, final_sha = original.state_digest(initial), original.state_digest(final)
    if (start["epoch"] != 0 or end["epoch"] != original.EPOCHS
            or start["training"] != training or end["training"] != training
            or initial_sha != start["sha256"] or initial_sha != reference["sha256"]
            or end["init_sha256"] != initial_sha or final_sha != end["sha256"]
            or initial.keys() != final.keys()):
        raise ValueError(f"{teacher} 训练计划、源初值或最终权重指纹不符。")

    model = make_model()
    model.load_state_dict(initial, strict=True)
    frozen = [f"{name}.{key}" for name, bn in original.bn_layers(model).items() for key in bn.state_dict()]
    frozen_digest = original.bn_digest(model)
    if (len(frozen) != 100 or start["frozen_bn_sha256"] != frozen_digest
            or end["frozen_bn_sha256"] != frozen_digest or reference["frozen_bn_sha256"] != frozen_digest
            or original.state_digest({name: final[name] for name in frozen}) != frozen_digest):
        raise ValueError(f"{teacher} 的 BN 参数、统计量或计数器发生变化。")

    conv = [f"{name}.weight" for name, module in model.named_modules() if isinstance(module, nn.Conv2d)]
    fc = [f"last_linear.{name}" for name, _ in model.last_linear.named_parameters()]
    if len(conv) != 20 or len(fc) != 2 or set(frozen + conv + fc) != initial.keys():
        raise ValueError(f"{teacher} 的已冻结和可训练张量未完整覆盖模型状态。")
    if any(final[name].shape != initial[name].shape or final[name].dtype != initial[name].dtype
           for name in conv + fc):
        raise ValueError(f"{teacher} 的末态卷积或分类头张量形状或精度不符。")

    output = last.parents[1]
    metrics, seconds = original.verify_history(output / "history.csv")
    summary = {
        "epochs": original.EPOCHS,
        "source": "E0" if teacher == "E6" else "E1",
        "source_sha256": initial_sha,
        "final_sha256": final_sha,
        "strip_objectives": OBJECTIVES[teacher],
        "frozen_bn_tensors_unchanged": len(frozen),
        "weight_displacement": {
            "changed_convolution_tensors": len(conv),
            "convolution_relative_l2": original.displacement(initial, final, conv),
            "changed_fc_tensors": len(fc),
            "fc_relative_l2": original.displacement(initial, final, fc),
        },
        "final_train_metrics": metrics,
        "train_seconds": seconds,
    }
    path = output / "summary.json"
    temporary = path.with_suffix(".json.tmp")
    try:
        temporary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"{teacher} 核验通过，已写入 {path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", required=True, choices=OBJECTIVES)
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument("--stop-after-epoch", type=int, default=original.EPOCHS)
    parser.add_argument("--verify-only", action="store_true", help="只在 CPU 核验已完成的训练并生成摘要")
    args = parser.parse_args()
    if args.verify_only:
        verify_output(args.teacher)
        return
    if (args.max_seconds is None or not math.isfinite(args.max_seconds) or args.max_seconds <= 0
            or not 1 <= args.stop_after_epoch <= original.EPOCHS):
        parser.error("时间预算须为有限正数，停止轮数须在 1 至 100 之间。")
    stop = False

    def request_stop(signum, frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    original.LOCK.parent.mkdir(parents=True, exist_ok=True)
    with original.LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.teacher, args, time.monotonic(), lambda: stop)


if __name__ == "__main__":
    main()
