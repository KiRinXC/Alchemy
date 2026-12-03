"""顺序运行 E0001 并按轮次保存可恢复的共同训练状态。"""

from __future__ import annotations

import argparse
import copy
import csv
import fcntl
import importlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
AUTOPAPER = HERE.parents[1]
ROOT = AUTOPAPER.parent
CACHE = AUTOPAPER / ".local/cache"
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
os.environ["MPLCONFIGDIR"] = str(CACHE / "matplotlib")

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from autopaper.experiments.E0001.method import (
    DIAGNOSTIC_EPOCHS, HEAD_L2, HEAD_SOLVER, backbone_relative_change, fit_head, scaled_soft_ce, soften_probabilities,
)
from autopaper.src.inputs import DATASET, HEAD, MODEL, TOP_K, load_inputs
from config import load_config
from models.build import build_model
from randomness import seed_everything, seed_worker, torch_generator

exp03 = importlib.import_module("exp.03_topk.train")
RECIPES = ("sgd_reference", "joint", "probe_once", "probe_refresh")
DEFAULT_GROUPS = tuple(f"{source}/{recipe}" for recipe in RECIPES for source in ("H", "P"))
GROUPS = DEFAULT_GROUPS + ("H/probe_once_fixed", "P/probe_once_fixed")
FIXED_HEAD_RECIPES = {"probe_refresh", "probe_once_fixed"}
HISTORY_FIELDS = ("epoch", "lr", "head_lr", "train_loss", "test_accuracy", "seconds")
REFERENCE = ROOT / "results/exp/03_topk/resnet18/c100/a_seed_42/b_seed_42"
NUMERICAL_ERRORS = {"软标签训练出现非有限损失。", "评测输出包含非有限值。"}


class BudgetExhausted(RuntimeError):
    """本次运行的墙钟预算用完。"""


def seed_training(config) -> None:
    seed_everything(config)
    os.environ["CUDA_CACHE_PATH"] = str(CACHE / "cuda")
    os.environ["TORCH_HOME"] = str(CACHE / "torch")


def capture_rng(generator) -> dict:
    kind, keys, position, has_gaussian, gaussian = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (kind, keys.tolist(), position, has_gaussian, gaussian),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
        "loader": generator.get_state(),
    }


def restore_rng(state: dict, generator) -> None:
    random.setstate(state["python"])
    kind, keys, position, has_gaussian, gaussian = state["numpy"]
    np.random.set_state((kind, np.asarray(keys, dtype=np.uint32), position, has_gaussian, gaussian))
    torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"]:
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    generator.set_state(state["loader"])


def checkpoint(path: Path, signature: dict) -> dict:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["signature"] != signature:
        raise ValueError(f"已有 checkpoint 的输入或训练配置与本次运行不符：{path}")
    return saved


def save_best(path: Path, progress: dict) -> None:
    exp03.base.save_checkpoint(path, {
        "signature": progress["signature"], "state_dict": progress["state_dict"],
        "epoch": progress["best_epoch"], "test_accuracy": progress["best_accuracy"],
    })


def compare_reference(group: str, progress: dict) -> dict | None:
    source, recipe = group.split("/")
    signature = progress["signature"]
    if recipe != "sgd_reference" or signature["b_seed"] != 42 or signature.get("temperature", 1.0) != 1.0:
        return None
    strategy, k = ("joint", "12") if source == "H" else ("all_shield", "")
    with (REFERENCE / "accuracy.tsv").open(newline="") as stream:
        expected = next(row for row in csv.DictReader(stream, delimiter="\t")
                        if (row["strategy"], row["k"]) == (strategy, k))
    with (REFERENCE / "history.csv").open(newline="") as stream:
        history = [row for row in csv.DictReader(stream) if (row["strategy"], row["k"]) == (strategy, k)]
    actual = progress["history"]
    if len(history) != len(actual):
        raise ValueError("Exp03 历史轮次数与本轮对照不一致。")
    accuracy_delta = max(abs(row["test_accuracy"] - float(ref["test_accuracy"])) for row, ref in zip(actual, history))
    loss_delta = max(abs(row["train_loss"] - float(ref["train_loss"])) for row, ref in zip(actual, history))
    return {
        "initial_accuracy": float(expected["initial_accuracy"]),
        "best_accuracy": float(expected["best_accuracy"]),
        "best_epoch": int(expected["best_epoch"]),
        "final_accuracy": float(expected["final_accuracy"]),
        "max_epoch_accuracy_delta_pp": accuracy_delta,
        "max_epoch_loss_delta": loss_delta,
        "lr_matches": all(row["lr"] == float(ref["lr"]) for row, ref in zip(actual, history)),
    }


def training_for(recipe: str, reference: dict) -> dict:
    if recipe == "sgd_reference":
        return reference.copy()
    training = {key: value for key, value in reference.items() if key not in {"optimizer", "lr", "momentum"}}
    training.update(optimizer="adam", lr=1e-4, betas=(0.9, 0.999), eps=1e-8)
    if recipe not in FIXED_HEAD_RECIPES:
        training["head_lr"] = 1e-3
    return training


def make_optimizer(model, recipe: str, training: dict):
    if recipe == "sgd_reference":
        return torch.optim.SGD(model.parameters(), lr=training["lr"], momentum=training["momentum"],
                               weight_decay=training["weight_decay"])
    backbone = [parameter for name, parameter in model.named_parameters() if name not in HEAD]
    groups = [{"params": backbone}]
    if recipe in FIXED_HEAD_RECIPES:
        model.last_linear.requires_grad_(False)
    else:
        groups.append({"params": model.last_linear.parameters(), "lr": training["head_lr"]})
    return torch.optim.Adam(groups, lr=training["lr"], weight_decay=training["weight_decay"],
                            betas=training["betas"], eps=training["eps"])


def write_curves(output: Path, progress: dict) -> None:
    exp03.write_table(output / "history.csv", progress["history"], HISTORY_FIELDS)
    if any(progress["diagnostics"].values()):
        exp03.base.save_json(output / "diagnostics.json", progress["diagnostics"])


def train_tempered_epoch(model, batches, optimizer, device, temperature: float) -> float:
    """沿用 Exp03 的批次训练顺序，统一重加权概率并缩放损失。"""
    model.train()
    total, count = 0.0, 0
    for images, probabilities in batches:
        images = images.to(device, non_blocking=True)
        probabilities = probabilities.to(device, non_blocking=True)
        targets = soften_probabilities(probabilities, temperature)
        optimizer.zero_grad(set_to_none=True)
        loss = scaled_soft_ce(model(images), targets, temperature)
        if not torch.isfinite(loss):
            raise FloatingPointError("软标签训练出现非有限损失。")
        loss.backward()
        optimizer.step()
        total += loss.item() * len(images)
        count += len(images)
    return total / count


def train_group(group: str, output: Path, signature: dict, context: dict, status: dict) -> dict:
    inputs = context["inputs"]
    config, device, training = context["config"], context["device"], signature["training"]
    temperature = signature.get("temperature", 1.0)
    check_time, evaluation = context["check_time"], context["evaluation"]
    source, recipe = group.split("/")
    if source == "P":
        inputs = inputs.with_public_sources()
    source_state = inputs.initial_state()

    weights = output / "weights"
    rolling, last = weights / "progress.pth", weights / "last.pth"
    best = weights / "best.pth"
    recovery = rolling if rolling.is_file() else last if last.is_file() else None
    model = copy.deepcopy(context["template"])
    seed_training(config)
    generator = torch_generator(config)
    if recovery is not None:
        progress = checkpoint(recovery, signature)
        state = progress["state_dict"]
        status["epochs_completed"] = progress["epoch"]
        if progress["epoch"] and progress["best_epoch"] == progress["epoch"]:
            # 改善轮的恢复文件可能先于最佳权重写完。
            save_best(best, progress)
        print(f"{group} 从第 {progress['epoch']} 轮恢复。", flush=True)
    else:
        state = source_state
        exp03.base.save_checkpoint(weights / "initial.pth", {"signature": signature, "state_dict": state})

    model.load_state_dict(state, strict=True)
    model.to(device)
    loader = DataLoader(
        TensorDataset(inputs.images, inputs.probabilities), batch_size=training["batch_size"],
        shuffle=True, num_workers=0, worker_init_fn=seed_worker, generator=generator,
        pin_memory=device.type == "cuda", drop_last=False, persistent_workers=False,
    )
    optimizer = make_optimizer(model, recipe, training)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=training["step_size"], gamma=training["gamma"])
    if recovery is not None:
        optimizer.load_state_dict(progress["optimizer"])
        scheduler.load_state_dict(progress["scheduler"])
        restore_rng(progress["rng"], generator)
    else:
        status["stage"] = "initial_evaluation"
        initial = exp03.evaluate(model, *evaluation, training["batch_size"])
        progress = {"signature": signature, "epoch": 0, "initial_accuracy": initial, "history": [],
                    "best_accuracy": -1.0, "best_epoch": 0, "diagnostics": {"head_fits": [], "head_residuals": []},
                    "state_dict": state, "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "rng": capture_rng(generator)}
        exp03.base.save_checkpoint(rolling, progress)
        print(f"{group} 初始准确率 {initial:.2f}%。", flush=True)

    history, diagnostics = progress["history"], progress["diagnostics"]
    epochs, batch_size = training["epochs"], training["batch_size"]
    fixed_batches = list(zip(inputs.images.split(batch_size), inputs.probabilities.split(batch_size)))
    for epoch in range(progress["epoch"] + 1, epochs + 1):
        check_time()
        started = time.monotonic()
        status["stage"] = "batch_order"
        lr = optimizer.param_groups[0]["lr"]
        head_lr = None if recipe in FIXED_HEAD_RECIPES else optimizer.param_groups[-1]["lr"]
        batches = loader if recipe == "sgd_reference" else list(loader)
        if recipe == "probe_refresh" or (epoch == 1 and recipe in {"probe_once", "probe_once_fixed"}):
            status["stage"] = "head_fit"
            fit_started = time.monotonic()
            fit = fit_head(model, batches, device, apply=True, temperature=temperature)
            diagnostics["head_fits"].append({"epoch": epoch, **fit, "seconds": time.monotonic() - fit_started})
            check_time()
        status["stage"] = "training"
        if temperature == 1.0:
            loss = exp03.train_epoch(model, batches, optimizer, device)
        else:
            loss = train_tempered_epoch(model, batches, optimizer, device, temperature)
        if epoch in DIAGNOSTIC_EPOCHS:
            status["stage"] = "head_diagnostic"
            check_time()
            probe_started = time.monotonic()
            probe = fit_head(model, fixed_batches, device, apply=False, temperature=temperature)
            change = backbone_relative_change(model, source_state)
            diagnostics["head_residuals"].append({"epoch": epoch, **probe, "backbone_relative_change": change,
                                                   "seconds": time.monotonic() - probe_started})
        status["stage"] = "evaluation"
        accuracy = exp03.evaluate(model, *evaluation, batch_size)
        improved = accuracy >= progress["best_accuracy"]
        if improved:
            progress.update(best_accuracy=accuracy, best_epoch=epoch)
        scheduler.step()
        history.append({"epoch": epoch, "lr": lr, "head_lr": head_lr, "train_loss": loss, "test_accuracy": accuracy,
                        "seconds": time.monotonic() - started})
        status["stage"] = "checkpoint"
        progress.update(epoch=epoch, state_dict={name: value.detach().cpu() for name, value in model.state_dict().items()},
                        optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), rng=capture_rng(generator))
        exp03.base.save_checkpoint(rolling, progress)
        status["epochs_completed"] = epoch
        if improved:
            save_best(best, progress)
        write_curves(output, progress)
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"{group} {epoch:03d}/{epochs} 损失 {loss:.6f}，准确率 {accuracy:.2f}%。", flush=True)

    status["stage"] = "finalization"
    reference = compare_reference(group, progress)
    if rolling.is_file():
        rolling.replace(last)
    write_curves(output, progress)
    return {"initial_accuracy": progress["initial_accuracy"], "best_accuracy": progress["best_accuracy"],
            "best_epoch": progress["best_epoch"], "final_accuracy": history[-1]["test_accuracy"],
            "exp03_reference": reference}


def run_group(group: str, args, context: dict, *, experiment_dir: Path = HERE, temperature: float = 1.0) -> None:
    started = time.monotonic()
    output = experiment_dir / "results" / f"b_seed_{args.b_seed}" / group
    weights = output / "weights"
    summary = output / "summary.json"
    _, recipe = group.split("/")
    signature = {"group": group, "b_seed": args.b_seed, "inputs_sha256": context["inputs_sha256"],
                 "training": training_for(recipe, context["reference_training"]),
                 "head_solver": HEAD_SOLVER | {"l2": HEAD_L2, "diagnostic_epochs": DIAGNOSTIC_EPOCHS},
                 "deterministic": context["config"].deterministic}
    loss_metadata = {}
    if temperature != 1.0:
        signature["temperature"] = temperature
        loss_metadata = {"temperature": temperature, "loss": "temperature_scaled_soft_cross_entropy"}
    if output.exists() and not args.resume:
        raise FileExistsError(f"已有分组目录，请使用 --resume：{output}")
    if summary.is_file() and json.loads(summary.read_text())["status"] == "complete":
        for required in (weights / "initial.pth", weights / "best.pth", weights / "last.pth",
                         output / "history.csv", output / "diagnostics.json"):
            if not required.is_file():
                raise FileNotFoundError(f"已完成组缺少产物：{required}")
        checkpoint(weights / "last.pth", signature)
        print(f"{group} 已完成，跳过。", flush=True)
        return
    weights.mkdir(parents=True, exist_ok=True)
    status = {"stage": "setup", "epochs_completed": 0}
    try:
        outcome = train_group(group, output, signature, context, status)
    except (Exception, KeyboardInterrupt) as error:
        interrupted = isinstance(error, (BudgetExhausted, KeyboardInterrupt))
        exp03.base.save_json(summary, {
            "status": "interrupted" if interrupted else "failed", **status, **loss_metadata,
            "error": f"{type(error).__name__}: {error}", "elapsed_seconds": time.monotonic() - started,
        })
        numerical = isinstance(error, FloatingPointError) or str(error) in NUMERICAL_ERRORS
        if numerical and recipe != "sgd_reference":
            print(f"{group} 在 {status['stage']} 失败：{error}", flush=True)
            return
        raise
    exp03.base.save_json(summary, {"status": "complete", "epochs_completed": status["epochs_completed"],
                                   **outcome, **loss_metadata, "elapsed_seconds": time.monotonic() - started})


def main(*, experiment_dir: Path = HERE, temperature: float = 1.0,
         default_groups: tuple[str, ...] = DEFAULT_GROUPS, available_groups: tuple[str, ...] = GROUPS) -> int:
    parser = argparse.ArgumentParser(description=f"顺序运行 {experiment_dir.name} 并按轮次保存可恢复的训练状态。")
    parser.add_argument("--groups", nargs="+", choices=available_groups, default=default_groups, help="按指定顺序执行分组")
    parser.add_argument("--b-seed", type=int, default=42, help="已制备的 B 独立初始化种子")
    parser.add_argument("--resume", action="store_true", help="跳过已完成组，从最新轮次恢复其他组")
    parser.add_argument("--max-seconds", type=float, default=3600, help="本次运行的墙钟预算")
    args = parser.parse_args()
    if len(args.groups) != len(set(args.groups)):
        parser.error("分组不能重复。")
    if not math.isfinite(args.max_seconds) or not 0 < args.max_seconds <= 28800:
        parser.error("本次墙钟预算必须在 0 到 28800 秒之间。")

    started = time.monotonic()

    def check_time() -> None:
        if time.monotonic() - started >= args.max_seconds:
            raise BudgetExhausted("达到本次墙钟预算，可按当前组状态恢复。")

    try:
        CACHE.mkdir(parents=True, exist_ok=True)
        # 沿用原锁文件，使两个实验不能同时占用 GPU。
        with (CACHE / "E0001.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            config = load_config(seed=args.b_seed, b_ratio="0.01")
            settings = exp03.read_settings(ROOT / "exp/03_topk/config.toml")
            training = exp03.read_training(ROOT / settings["training_config"])
            fixed = (settings["cpu_threads"], training["epochs"], training["batch_size"], training["lr"],
                     training["momentum"], training["weight_decay"], training["step_size"], training["gamma"])
            if fixed != (2, 100, 64, 0.1, 0.5, 5e-4, 60, 0.1):
                raise ValueError("当前 Exp03 设置与固定 SGD 超参数对照不一致。")
            torch.set_num_threads(settings["cpu_threads"])
            template = build_model(MODEL, DATASET, config)
            bundle = AUTOPAPER / "inputs" / f"top{TOP_K}_b_seed_{args.b_seed}.pth"
            inputs = load_inputs(bundle, template, b_seed=args.b_seed)
            check_time()
            seed_training(config)
            device = torch.device("cuda")
            evaluation = exp03.load_evaluation(settings, device)
            context = {"inputs": inputs, "inputs_sha256": exp03.base.digest(bundle), "template": template,
                       "config": config, "device": device, "reference_training": training,
                       "evaluation": evaluation, "check_time": check_time}
            for group in args.groups:
                check_time()
                run_group(group, args, context, experiment_dir=experiment_dir, temperature=temperature)
    except (BudgetExhausted, KeyboardInterrupt) as error:
        print(f"运行中断。{error}", file=sys.stderr, flush=True)
        return 2
    finally:
        print(f"run_elapsed_seconds={time.monotonic() - started:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
