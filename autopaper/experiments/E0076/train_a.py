"""从 E0 出发，以正常路径的真实标签 CE 训练 E7。"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import signal
import sys
import time
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile
from unittest.mock import patch

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch
from torch import nn

from autopaper.experiments.E0071 import a as basis
from autopaper.experiments.E0071.a_model import make_model
from autopaper.experiments.E0074.train_a import ablation_step, load_state

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "results/a/E7"
E6_INIT = HERE.parent / "E0074/results/a/E6/weights/init.pth"
TRAINING = basis.TRAINING | {"teacher": "E7", "strip_objectives": ()}
E6_TRAINING = basis.TRAINING | {"teacher": "E6", "strip_objectives": ("kl", "relation")}


def initial_payload() -> dict:
    """读取锁定的 E0，并核对其状态与 E6 初值逐位一致。"""
    source = load_state(basis.SOURCE_PATH)
    if (source["epoch"] != 69 or source["selection"]["accuracy"] != 61.72
            or source["metadata"]["seed"] != basis.A_SEED):
        raise ValueError("E7 需要原始 E0 的 seed 42、第 69 轮权重。")
    state = source["state_dict"]
    digest = basis.state_digest(state)
    matched = load_state(E6_INIT)
    if (matched["epoch"] != 0 or matched["training"] != E6_TRAINING
            or matched["sha256"] != digest or basis.state_digest(matched["state_dict"]) != digest):
        raise ValueError("原始 E0 的状态指纹与 E6 保存的初值不一致。")
    model = make_model()
    model.load_state_dict(state, strict=True)
    frozen = basis.bn_digest(model)
    if matched["frozen_bn_sha256"] != frozen:
        raise ValueError("原始 E0 的 BN 指纹与 E6 保存的初值不一致。")
    return {"state_dict": state, "sha256": digest, "epoch": 0,
            "frozen_bn_sha256": frozen, "training": TRAINING}


def verify_initial(initial: dict, source: dict) -> None:
    """核对保存的 E7 初值及其 E0 来源。"""
    if (initial["epoch"] != 0 or initial["training"] != TRAINING
            or initial["sha256"] != source["sha256"]
            or initial["sha256"] != basis.state_digest(initial["state_dict"])
            or initial["frozen_bn_sha256"] != source["frozen_bn_sha256"]):
        raise ValueError("已保存的 E7 初值不符合协议或原始 E0 指纹。")


def run(args: argparse.Namespace, started: float, interrupted) -> None:
    """沿用 E0071 的训练批序、增强、调度及断点恢复。"""
    initial = initial_payload()
    init_path = OUTPUT / "weights/init.pth"
    if init_path.is_file():
        verify_initial(load_state(init_path), initial)

    def initialize(path, train_images, config):
        basis.save_checkpoint(path, initial)
        return initial

    # 空目标列表保留 E0074 的剥离统计，反向传播仅使用正常 CE。
    with patch.multiple(basis, OUTPUT=OUTPUT, TRAINING=TRAINING,
                        initialize=initialize, train_step=partial(ablation_step, ())):
        basis.run(args, started, interrupted)


def validated_final() -> tuple[nn.Module, str, dict]:
    """核验固定端点，并返回正常 CPU 模型及参数位移。"""
    initial = load_state(OUTPUT / "weights/init.pth")
    final = load_state(OUTPUT / "weights/last.pth")
    verify_initial(initial, initial_payload())
    before, after = initial["state_dict"], final["state_dict"]
    digest = basis.state_digest(after)
    if (final["epoch"] != basis.EPOCHS or final["training"] != TRAINING
            or final["init_sha256"] != initial["sha256"] or final["sha256"] != digest
            or before.keys() != after.keys()
            or any((value.shape, value.dtype) != (before[name].shape, before[name].dtype)
                   for name, value in after.items())):
        raise ValueError("E7 第 100 轮权重的训练设置、形状、精度或校验和不符。")

    model = make_model().eval().requires_grad_(False)
    bn = [f"{name}.{key}" for name, layer in basis.bn_layers(model).items() for key in layer.state_dict()]
    conv = [f"{name}.weight" for name, layer in model.named_modules() if isinstance(layer, nn.Conv2d)]
    fc = [f"last_linear.{name}" for name, _ in model.last_linear.named_parameters()]
    if (len(bn) != 100 or len(conv) != 20 or len(fc) != 2 or set(bn + conv + fc) != before.keys()):
        raise ValueError("E7 的 100 个 BN、20 个卷积和 2 个分类头张量未完整覆盖模型状态。")
    frozen = basis.state_digest({name: after[name] for name in bn})
    if frozen != initial["frozen_bn_sha256"] or frozen != final["frozen_bn_sha256"]:
        raise ValueError("E7 的 BN 仿射、统计量或计数器发生变化。")
    displacement = {
        "changed_convolution_tensors": len(conv),
        "convolution_relative_l2": basis.displacement(before, after, conv),
        "changed_fc_tensors": len(fc),
        "fc_relative_l2": basis.displacement(before, after, fc),
    }
    model.load_state_dict(after, strict=True)
    return model, digest, displacement


def verify_output() -> None:
    """在 CPU 核验 E7 已完成的权重和逐轮记录。"""
    if not (OUTPUT / "weights/last.pth").is_file():
        raise SystemExit("E7 缺少第 100 轮最终权重，暂不能生成摘要。")
    torch.set_num_threads(2)
    _, digest, displacement = validated_final()
    metrics, seconds = basis.verify_history(OUTPUT / "history.csv")
    summary = {
        "epochs": basis.EPOCHS,
        "source": "E0",
        "source_sha256": load_state(OUTPUT / "weights/init.pth")["sha256"],
        "final_sha256": digest,
        "strip_objectives": TRAINING["strip_objectives"],
        "frozen_bn_tensors_unchanged": 100,
        "weight_displacement": displacement,
        "final_train_metrics": metrics,
        "train_seconds": seconds,
    }
    path = OUTPUT / "summary.json"
    with NamedTemporaryFile(dir=OUTPUT, suffix=".json.tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"E7 核验通过，已写入 {path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument("--stop-after-epoch", type=int, default=basis.EPOCHS)
    parser.add_argument("--verify-only", action="store_true", help="在 CPU 核验端点并生成摘要")
    args = parser.parse_args()
    if args.verify_only:
        verify_output()
        return
    if (args.max_seconds is None or not math.isfinite(args.max_seconds) or args.max_seconds <= 0
            or not 1 <= args.stop_after_epoch <= basis.EPOCHS):
        parser.error("时间预算须为有限正数，停止轮数须在 1 至 100 之间。")
    stop = False

    def request_stop(signum, frame) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    basis.LOCK.parent.mkdir(parents=True, exist_ok=True)
    with basis.LOCK.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("E0001.lock 已被其他 GPU 实验占用。")
        last_path = OUTPUT / "weights/last.pth"
        if not last_path.is_file():
            run(args, time.monotonic(), lambda: stop)
        if last_path.is_file():
            verify_output()
        elif args.stop_after_epoch == basis.EPOCHS:
            print("E7 当前轨迹暂停，未完成第 100 轮。可用同一命令续跑。", flush=True)
            raise SystemExit(2)


if __name__ == "__main__":
    main()
