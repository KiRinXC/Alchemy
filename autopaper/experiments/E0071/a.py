#!/usr/bin/env python3
"""从已有 A 权重构造等价的合法初值，并完成固定轮数的二次训练。"""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import secrets
import signal
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from autopaper.experiments.E0071.a_model import StrippedModel, load_train, make_model, normalization, normalize
from config import load_config
from randomness import seed_everything, torch_generator

A_SEED = 42
EPOCHS = 100
BATCH_SIZE = 64
SOURCE_PATH = ROOT / "weights/exp/01_train_base/resnet18/c100/seed_42/best.pth"
OUTPUT = Path(__file__).resolve().parent / "results/a"
CACHE = ROOT / "autopaper/.local/cache"
LOCK = CACHE / "E0001.lock"
TRAINING = {"seed": A_SEED, "epochs": EPOCHS, "batch_size": BATCH_SIZE,
            "momentum": 0.5, "weight_decay": 5e-4, "lr_start": 0.001,
            "lr_peak": 0.01, "lr_final": 0.0001, "clip": 5.0,
            "warmup_epochs": 2, "precision": "float32", "deterministic": True}
METRIC_NAMES = ("ce", "entropy", "kl", "relation", "clean_top1")


def state_digest(state: dict[str, Tensor]) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(json.dumps((name, str(tensor.dtype), list(tensor.shape))).encode())
        array = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        digest.update(memoryview(array))
    return digest.hexdigest()


def bn_layers(model: nn.Module) -> dict[str, nn.BatchNorm2d]:
    layers = {name: layer for name, layer in model.named_modules() if isinstance(layer, nn.BatchNorm2d)}
    if len(layers) != 20:
        raise ValueError("预期 ResNet18 恰有 20 个 BN 层。")
    return layers


def bn_digest(model: nn.Module) -> str:
    state = {f"{name}.{key}": value for name, bn in bn_layers(model).items()
             for key, value in bn.state_dict().items()}
    return state_digest(state)


@torch.no_grad()
def reparameterize(model: nn.Module, generator: torch.Generator) -> dict[str, int]:
    """按上一卷积输出通道重新参数化 BN，将合法推理映射保持不变。"""
    counts = {}
    for name, bn in bn_layers(model).items():
        if name.endswith("downsample.1"):
            conv_name = name.removesuffix(".1") + ".0"
        else:
            parent, _, leaf = name.rpartition(".")
            conv_name = f"{parent + '.' if parent else ''}conv{leaf[-1]}"
        conv = model.get_submodule(conv_name)
        count = bn.num_features
        if conv.bias is not None or conv.out_channels != count or count % 2:
            raise ValueError(f"通道数或卷积结构不符合协议：{name}")
        flipped = torch.randperm(count, generator=generator)[:count // 2]
        sign = torch.ones(count)
        sign[flipped] = -1
        gain = torch.empty(count).uniform_(-math.log(2), math.log(2), generator=generator).exp_()
        shift = torch.empty(count).uniform_(-0.5, 0.5, generator=generator)
        row_scale = sign / gain
        conv.weight.mul_(row_scale.view(-1, 1, 1, 1))
        bn.weight.mul_(sign * gain)
        bn.bias.add_(bn.weight * shift)
        bn.running_mean.mul_(row_scale).add_(shift * (bn.running_var + bn.eps).sqrt())
        counts[name] = int(flipped.numel())
    return counts


def verify_fixed_bn(model: nn.Module, expected_digest: str) -> None:
    if any(bn.training or any(param.requires_grad for param in bn.parameters())
           for bn in bn_layers(model).values()) or bn_digest(model) != expected_digest:
        raise RuntimeError("冻结 BN 的模式、参数或缓冲区发生变化。")


def save_checkpoint(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(".pth.tmp")
    try:
        with open(temporary, "wb", opener=private_open) as stream:
            torch.save(payload, stream)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def private_open(path: str, flags: int) -> int:
    return os.open(path, flags, 0o600)


def save_history(path: Path, history: list[dict]) -> None:
    if not history:
        return
    temporary = path.with_suffix(".csv.tmp")
    try:
        with temporary.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


@torch.no_grad()
def initialize(path: Path, train_images: Tensor, config) -> dict:
    """核对起点、等价推理和每层翻转数，将审核证据保存在私有权重中。"""
    old = torch.load(SOURCE_PATH, map_location="cpu", weights_only=True)
    if old["epoch"] != 69 or old["selection"]["accuracy"] != 61.72:
        raise ValueError("A 起点须为 seed 42、epoch 69、已记录准确率 61.72% 的权重。")
    model = make_model().eval()
    model.load_state_dict(old["state_dict"], strict=True)
    generator = torch_generator(config)
    batches = {
        "random": torch.randn(64, 3, 32, 32, generator=generator),
        "official_train": normalize(train_images[:64]),
    }
    expected = {key: model(batch) for key, batch in batches.items()}
    # 使用 A 种子与私有随机材料派生独立 CPU 流，初始化权重是恢复依据。
    material = secrets.token_bytes(32) + config.seed.to_bytes(4, "little")
    private_seed = int.from_bytes(hashlib.sha256(material).digest()[:8], "little")
    counts = reparameterize(model, torch.Generator(device="cpu").manual_seed(private_seed))
    errors = {key: float((model(batch) - expected[key]).abs().max()) for key, batch in batches.items()}
    if not all(error <= 5e-5 for error in errors.values()):
        raise ValueError(f"A 合法初值与原始模型的最大 logits 差超出容差：{errors}")
    state = model.state_dict()
    with SOURCE_PATH.open("rb") as stream:
        source_hash = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024**2), b""):
            source_hash.update(chunk)
    initial = {"state_dict": state, "sha256": state_digest(state), "epoch": 0,
               "frozen_bn_sha256": bn_digest(model), "training": TRAINING,
               "audit": {"source_sha256": source_hash.hexdigest(),
                         "source_state_sha256": state_digest(old["state_dict"]),
                         "source_selection": dict(old["selection"]),
                         "private_seed": private_seed,
                         "flipped_channels": counts, "max_abs_logit_difference": errors}}
    save_checkpoint(path, initial)
    return initial


class TrainBatches:
    """批量进行零填充裁剪及翻转，在设备上缓存原始训练数据。"""

    def __init__(self, images: Tensor, labels: Tensor, device: torch.device) -> None:
        self.images = F.pad(images.to(device), (4, 4, 4, 4)).permute(0, 2, 3, 1).contiguous()
        self.labels = labels.to(device)
        self.axis = torch.arange(32, device=device)
        self.constants = normalization(device)
        self.device = device

    def make_schedule(self, generator: torch.Generator) -> Tensor:
        count = len(self.labels)
        indices = torch.randperm(count, generator=generator)
        crops = torch.randint(9, (2, count), generator=generator)
        flips = torch.randint(2, (count,), generator=generator)
        return torch.vstack((indices, crops, flips))

    def batch(self, plan: Tensor) -> tuple[Tensor, Tensor]:
        indices, row, col, flips = plan
        rows = (row[:, None] + self.axis)[:, :, None]
        width = torch.where(flips[:, None].bool(), 31 - self.axis, self.axis)
        columns = (col[:, None] + width)[:, None, :]
        cropped = self.images[indices[:, None, None], rows, columns].permute(0, 3, 1, 2)
        return normalize(cropped, self.constants), self.labels[indices]


def learning_rate(epoch: int) -> float:
    start, peak, final = TRAINING["lr_start"], TRAINING["lr_peak"], TRAINING["lr_final"]
    if epoch <= TRAINING["warmup_epochs"]:
        return start if epoch == 1 else peak
    phase = (epoch - TRAINING["warmup_epochs"]) / (EPOCHS - TRAINING["warmup_epochs"])
    return final + (peak - final) * (1 + math.cos(math.pi * phase)) / 2


def verify_history(path: Path) -> tuple[dict, float]:
    """核对 100 轮训练、学习率及逐轮冻结检查，取最终轮指标和训练用时。"""
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [int(row["epoch"]) for row in rows] != list(range(1, EPOCHS + 1)):
        raise ValueError("A 训练记录缺少连续的 100 个完整轮次。")
    seconds = 0.0
    for epoch, row in enumerate(rows, start=1):
        metrics = {name: float(row[name]) for name in METRIC_NAMES}
        duration = float(row["seconds"])
        if (row["frozen_bn_ok"] != "True" or float(row["lr"]) != learning_rate(epoch)
                or not all(math.isfinite(value) for value in metrics.values())
                or not math.isfinite(duration) or duration <= 0):
            raise ValueError(f"A 第 {epoch} 轮的训练指标、学习率或冻结检查不符。")
        seconds += duration
    return metrics, seconds


def displacement(initial: dict[str, Tensor], final: dict[str, Tensor], names: list[str]) -> float:
    """确认每个张量已变化，返回整个参数组的相对 L2 位移。"""
    shift_squared, initial_squared = 0.0, 0.0
    for name in names:
        before, after = initial[name].double(), final[name].double()
        shift = (after - before).square().sum().item()
        if not math.isfinite(shift) or shift <= 0:
            raise ValueError(f"A 可训练参数未移动或产生非有限值：{name}")
        shift_squared += shift
        initial_squared += before.square().sum().item()
    return math.sqrt(shift_squared / initial_squared)


def verify_output(output: Path) -> None:
    """只读核验 CPU 权重和训练记录，并写入不含私有初始化细节的摘要。"""
    end_path = output / "weights/last.pth"
    if not end_path.is_file():
        raise SystemExit("未找到 A 的第 100 轮最终权重，暂不能生成摘要。")
    torch.set_num_threads(2)
    start, end = (torch.load(path, map_location="cpu", weights_only=True)
                  for path in (output / "weights/init.pth", end_path))
    initial, final = start["state_dict"], end["state_dict"]
    if (start["epoch"] != 0 or end["epoch"] != EPOCHS or start["training"] != TRAINING
            or end["training"] != TRAINING or end["init_sha256"] != start["sha256"]
            or start["sha256"] != state_digest(initial) or end["sha256"] != state_digest(final)
            or initial.keys() != final.keys()):
        raise ValueError("A 的初值、最终权重或训练协议校验失败。")

    model = make_model()
    model.load_state_dict(initial, strict=True)
    layers = bn_layers(model)
    frozen = [f"{name}.{key}" for name, bn in layers.items() for key in bn.state_dict()]
    frozen_hash = bn_digest(model)
    if (frozen_hash != start["frozen_bn_sha256"] or frozen_hash != end["frozen_bn_sha256"]
            or state_digest({name: final[name] for name in frozen}) != frozen_hash):
        raise ValueError("A 的 BN 参数、统计量或计数器在训练前后不一致。")

    audit = start["audit"]
    counts = audit["flipped_channels"]
    errors = audit["max_abs_logit_difference"]
    if (counts != {name: bn.num_features // 2 for name, bn in layers.items()}
            or errors.keys() != {"random", "official_train"}
            or not all(0 <= error <= 5e-5 for error in errors.values())):
        raise ValueError("A 的合法初值等价验证或翻转数量校验失败。")
    convolution = [f"{name}.weight" for name, module in model.named_modules() if isinstance(module, nn.Conv2d)]
    head = [f"last_linear.{name}" for name, _ in model.last_linear.named_parameters()]
    if (len(convolution) != 20 or len(head) != 2
            or set(frozen + convolution + head) != initial.keys()):
        raise ValueError("A 的公开卷积与隐藏 BN、分类头未完整覆盖模型状态。")

    metrics, seconds = verify_history(output / "history.csv")
    hidden = frozen + head
    summary = {
        "epochs": EPOCHS,
        "initial_max_abs_logit_difference": max(errors.values()),
        "hidden": {"bn_layers": len(layers), "fc_layers": 1,
                   "state_tensors": len(hidden), "state_elements": sum(initial[name].numel() for name in hidden)},
        "frozen_bn_tensors_unchanged": len(frozen),
        "weight_displacement": {
            "changed_convolution_tensors": len(convolution),
            "convolution_relative_l2": displacement(initial, final, convolution),
            "changed_fc_tensors": len(head),
            "fc_relative_l2": displacement(initial, final, head),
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
    print(f"A 核验通过，已写入 {path}", flush=True)


def strip_losses(features: Tensor, logits: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    log_probs = F.log_softmax(logits, dim=1)
    entropy = -(log_probs.exp() * log_probs).sum(dim=1).mean()
    kl = math.log(logits.shape[1]) - entropy
    unit = F.normalize(features, dim=1)
    # 去掉相似度矩阵的对角项，保留所有有序的不同样本对。
    similarity = unit @ unit.T
    count = len(unit)
    relation = 1 - (similarity.sum() - similarity.diagonal().sum()) / (count * (count - 1))
    return entropy, kl, relation


def train_step(model: nn.Module, stripped: StrippedModel, optimizer, params: list[Tensor],
               inputs: Tensor, labels: Tensor) -> Tensor:
    optimizer.zero_grad(set_to_none=True)
    clean = model(inputs)
    ce = F.cross_entropy(clean, labels)
    features, strip_logits = stripped(inputs)
    entropy, kl, relation = strip_losses(features, strip_logits)
    (ce + kl + relation).backward()
    nn.utils.clip_grad_norm_(params, TRAINING["clip"], foreach=True)
    optimizer.step()
    with torch.no_grad():
        correct = clean.argmax(dim=1).eq(labels).float().mean() * 100
        return torch.stack((ce, entropy, kl, relation, correct))


def run(args: argparse.Namespace, started: float, interrupted) -> None:
    config = load_config(seed=A_SEED)
    if not config.deterministic:
        raise ValueError("E0071 要求严格确定性。")
    seed_everything(config)
    os.environ["CUDA_CACHE_PATH"] = str(CACHE / "cuda")
    os.environ["TORCH_HOME"] = str(CACHE / "torch")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    weights = OUTPUT / "weights"
    weights.mkdir(parents=True, exist_ok=True)
    init_path, progress_path, last_path = (weights / name for name in ("init.pth", "progress.pth", "last.pth"))
    if last_path.exists():
        last = torch.load(last_path, map_location="cpu", weights_only=True)
        if last["epoch"] != EPOCHS or last["sha256"] != state_digest(last["state_dict"]):
            raise ValueError("现有最终权重未通过验证。")
        print(f"A 已完成固定终点 epoch={EPOCHS} sha256={last['sha256']}", flush=True)
        return

    images, labels = load_train()
    initial = (torch.load(init_path, map_location="cpu", weights_only=True) if init_path.exists()
               else initialize(init_path, images, config))
    if initial["training"] != TRAINING or initial["sha256"] != state_digest(initial["state_dict"]):
        raise ValueError("已保存的 A 初值不符合训练协议或校验值。")
    if not progress_path.exists():
        print("A 合法初值通过等价检查，开始二次训练。", flush=True)
    model = make_model()
    model.load_state_dict(initial["state_dict"], strict=True)
    model.eval().to(device=device, memory_format=torch.channels_last)
    for bn in bn_layers(model).values():
        bn.requires_grad_(False)
    frozen_hash = initial["frozen_bn_sha256"]
    stripped = StrippedModel(model)
    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.SGD(params, lr=learning_rate(1), momentum=TRAINING["momentum"],
                                weight_decay=TRAINING["weight_decay"], foreach=True)
    generator = torch_generator(config)
    history, schedule, processed, elapsed = [], None, 0, 0.0
    totals = torch.zeros(len(METRIC_NAMES), device=device, dtype=torch.float64)
    if progress_path.exists():
        state = torch.load(progress_path, map_location="cpu", weights_only=True)
        if state["training"] != TRAINING or state["init_sha256"] != initial["sha256"]:
            raise ValueError("训练断点与当前协议或 A 初值不匹配。")
        model.load_state_dict(state["state_dict"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        generator.set_state(state["batch_rng"])
        history, schedule, processed, elapsed = (state[key] for key in ("history", "schedule", "processed", "elapsed"))
        if state["epoch"] != len(history):
            raise ValueError("断点中的已完成轮数与历史不符。")
        totals.copy_(state["totals"])
        save_history(OUTPUT / "history.csv", history)
        del state
        print(f"A 从第 {len(history) + 1} 轮、已处理 {processed} 张图恢复。", flush=True)

    verify_fixed_bn(model, frozen_hash)
    if len(history) < args.stop_after_epoch:
        data = TrainBatches(images, labels, device)
        del images, labels
    stopped = False
    for epoch in range(len(history) + 1, args.stop_after_epoch + 1):
        epoch_started = time.monotonic()
        if schedule is None:
            schedule = data.make_schedule(generator)
        plan = schedule.to(device)
        lr = learning_rate(epoch)
        optimizer.param_groups[0]["lr"] = lr
        for offset in range(processed, plan.shape[1], BATCH_SIZE):
            inputs, targets = data.batch(plan[:, offset:offset + BATCH_SIZE])
            totals.add_(train_step(model, stripped, optimizer, params, inputs, targets) * len(targets))
            processed += len(targets)
            if processed % (16 * BATCH_SIZE) == 0:
                torch.cuda.synchronize()
            stopped = interrupted() or time.monotonic() - started >= args.max_seconds
            if stopped:
                break
        torch.cuda.synchronize()
        elapsed += time.monotonic() - epoch_started
        if not torch.isfinite(totals).all():
            raise RuntimeError(f"A 第 {epoch} 轮训练产生非有限指标。")
        verify_fixed_bn(model, frozen_hash)
        completed = processed == plan.shape[1]
        if completed:
            metrics = dict(zip(METRIC_NAMES, (totals / processed).tolist()))
            history.append({"epoch": epoch, "lr": lr, **metrics, "seconds": elapsed,
                            "eta_seconds": (EPOCHS - epoch) * sum(row["seconds"] for row in history + [{"seconds": elapsed}]) / epoch,
                            "frozen_bn_ok": True})
            schedule, processed, elapsed = None, 0, 0.0
            totals.zero_()
        state = {"state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "training": TRAINING, "epoch": len(history), "init_sha256": initial["sha256"],
                 "history": history, "schedule": schedule, "processed": processed, "elapsed": elapsed,
                 "totals": totals.cpu(), "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
                 "batch_rng": generator.get_state()}
        save_checkpoint(progress_path, state)
        if completed:
            save_history(OUTPUT / "history.csv", history)
            row = history[-1]
            print(f"A {epoch:03d}/{EPOCHS} lr={lr:.6g} CE={row['ce']:.4f} "
                  f"entropy={row['entropy']:.4f} KL={row['kl']:.4f} relation={row['relation']:.4f} "
                  f"clean_top1={row['clean_top1']:.2f}% {row['seconds']:.1f}s "
                  f"ETA={row['eta_seconds']:.0f}s frozen_bn=ok", flush=True)
        if stopped:
            print(f"A 已原子保存断点，完成 {len(history)} 轮，当前轮已处理 {processed} 张图。", flush=True)
            break

    if len(history) == EPOCHS:
        state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        sha = state_digest(state)
        save_checkpoint(last_path, {"state_dict": state, "epoch": EPOCHS, "sha256": sha,
                                    "frozen_bn_sha256": frozen_hash, "training": TRAINING,
                                    "init_sha256": initial["sha256"]})
        progress_path.unlink(missing_ok=True)
        print(f"A 完成固定终点 epoch={EPOCHS} sha256={sha}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-seconds", type=float, default=6500)
    parser.add_argument("--stop-after-epoch", type=int, default=EPOCHS)
    parser.add_argument("--verify-only", action="store_true", help="在 CPU 核验已完成的正式训练并生成摘要")
    args = parser.parse_args()
    if args.verify_only:
        verify_output(OUTPUT)
        return
    if not math.isfinite(args.max_seconds) or args.max_seconds <= 0 or not 1 <= args.stop_after_epoch <= EPOCHS:
        parser.error("时间预算须为有限正数，停止轮数须在 1 至 100 之间。")
    stop = False

    def request_stop(signum, frame) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with LOCK.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("E0001.lock 已被其他 GPU 实验占用。")
        run(args, time.monotonic(), lambda: stop)


if __name__ == "__main__":
    main()
