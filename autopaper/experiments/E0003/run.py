"""运行 T4 固定中心实验，并核对同种子的 E0002 SGD 对照。"""

from __future__ import annotations

import argparse
import copy
import fcntl
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
AUTOPAPER = HERE.parents[1]
ROOT = AUTOPAPER.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader, TensorDataset

from autopaper.experiments.E0001.run import (
    CACHE, NUMERICAL_ERRORS, BudgetExhausted, capture_rng, checkpoint, exp03, make_optimizer,
    restore_rng, save_best, seed_training,
)
from autopaper.experiments.E0003.method import (
    ANCHOR_STRENGTH, MIX_PROBABILITY, TEMPERATURE, derive_mask_seed, relative_displacement, train_epoch, visible_centers,
)
from autopaper.src.inputs import DATASET, MODEL, TOP_K, load_inputs
from config import load_config
from models.build import build_model
from randomness import seed_worker, torch_generator

GROUPS = ("H/l2_anchor", "P/l2_anchor", "H/mixconnect", "P/mixconnect")
HISTORY_FIELDS = ("epoch", "lr", "train_ce", "anchor_penalty", "optimizer_steps", "test_accuracy", "seconds")
DIAGNOSTIC_EPOCHS = (1, 20, 60, 100)
REFERENCE = HERE.parent / "E0002/results"


def reference_for(source: str, context: dict) -> dict:
    """核对 E0002 实际训练配置、输入、初值和完整回合。"""
    config, training = context["config"], context["training"]
    folder = REFERENCE / f"b_seed_{config.seed}" / source / "sgd_reference"
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    epochs = training["epochs"]
    if (summary["status"], summary["temperature"], summary["epochs_completed"]) != ("complete", TEMPERATURE, epochs):
        raise ValueError(f"缺少同温度的完整 SGD 对照：{folder}")
    initial = torch.load(folder / "weights/initial.pth", map_location="cpu", weights_only=True)
    expected = {"group": f"{source}/sgd_reference", "b_seed": config.seed, "temperature": TEMPERATURE,
                "inputs_sha256": context["inputs_sha256"], "training": training, "deterministic": config.deterministic}
    signature = initial["signature"]
    if any(signature.get(key) != value for key, value in expected.items()):
        raise ValueError(f"SGD 对照的输入标识或配置不匹配：{folder}")
    state = context["inputs"].initial_state()
    saved = initial["state_dict"]
    if state.keys() != saved.keys() or any(not torch.equal(value, saved[name]) for name, value in state.items()):
        raise ValueError(f"SGD 对照的原生初值不匹配：{folder}")
    last = checkpoint(folder / "weights/last.pth", signature)
    if (last["epoch"] != epochs or [row["epoch"] for row in last["history"]] != list(range(1, epochs + 1))
            or last["history"][-1]["test_accuracy"] != summary["final_accuracy"]):
        raise ValueError(f"SGD 对照的轮次或末态与摘要不一致：{folder}")
    return {"final_accuracy": summary["final_accuracy"], "loader_state": last["rng"]["loader"]}


def snapshot_rng(loader_generator, mask_generator) -> dict:
    state = capture_rng(loader_generator)
    if mask_generator is not None:
        state["mask"] = mask_generator.get_state()
    return state


def write_curves(output: Path, progress: dict) -> None:
    exp03.write_table(output / "history.csv", progress["history"], HISTORY_FIELDS)
    if progress["diagnostics"]:
        exp03.base.save_json(output / "diagnostics.json", progress["diagnostics"])


def train_group(group: str, output: Path, signature: dict, context: dict, status: dict) -> dict:
    inputs, config, device = context["inputs"], context["config"], context["device"]
    training, check_time = signature["training"], context["check_time"]
    weights = output / "weights"
    rolling, last, best = weights / "progress.pth", weights / "last.pth", weights / "best.pth"
    recovery = rolling if rolling.is_file() else last if last.is_file() else None
    model = copy.deepcopy(context["template"])
    seed_training(config)
    generator = torch_generator(config)
    mask_generator = None
    if "mask_seed" in signature:
        mask_generator = torch.Generator(device=device).manual_seed(signature["mask_seed"])

    if recovery is None:
        state = inputs.initial_state()
        exp03.base.save_checkpoint(weights / "initial.pth", {"signature": signature, "state_dict": state})
    else:
        progress = checkpoint(recovery, signature)
        state = progress["state_dict"]
        status["epochs_completed"] = progress["epoch"]
        if progress["epoch"] and progress["best_epoch"] == progress["epoch"]:
            save_best(best, progress)
        print(f"{group} 从第 {progress['epoch']} 轮恢复。", flush=True)

    model.load_state_dict(state, strict=True)
    model.to(device)
    centers = visible_centers(model, inputs.task_parameters)
    batch_size = training["batch_size"]
    loader = DataLoader(TensorDataset(inputs.images, inputs.probabilities), batch_size=batch_size, shuffle=True,
                        num_workers=0, worker_init_fn=seed_worker, generator=generator,
                        pin_memory=device.type == "cuda", drop_last=False, persistent_workers=False)
    optimizer = make_optimizer(model, "sgd_reference", training)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=training["step_size"], gamma=training["gamma"])
    if recovery is None:
        status["stage"] = "initial_evaluation"
        initial = exp03.evaluate(model, *context["evaluation"], batch_size)
        progress = {"signature": signature, "epoch": 0, "initial_accuracy": initial, "history": [], "diagnostics": [],
                    "best_accuracy": -1.0, "best_epoch": 0, "state_dict": state, "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "rng": snapshot_rng(generator, mask_generator)}
        exp03.base.save_checkpoint(rolling, progress)
        print(f"{group} 初始准确率 {initial:.2f}%。", flush=True)
    else:
        optimizer.load_state_dict(progress["optimizer"])
        scheduler.load_state_dict(progress["scheduler"])
        restore_rng(progress["rng"], generator)
        if mask_generator is not None:
            mask_generator.set_state(progress["rng"]["mask"])

    epochs = training["epochs"]
    for epoch in range(progress["epoch"] + 1, epochs + 1):
        check_time()
        started = time.monotonic()
        status["stage"] = "training"
        lr = optimizer.param_groups[0]["lr"]
        ce, penalty, steps = train_epoch(model, loader, optimizer, device, centers,
                                        anchor_strength=signature.get("anchor_strength", 0.0),
                                        mask_generator=mask_generator, mix_probability=signature.get("mix_probability", 0.0))
        if steps != len(loader):
            raise RuntimeError("本轮实际 SGD 步数与数据划分不一致。")
        check_time()
        if epoch in DIAGNOSTIC_EPOCHS:
            progress["diagnostics"].append({"epoch": epoch, "visible_relative_displacement": relative_displacement(model, centers)})
        status["stage"] = "evaluation"
        accuracy = exp03.evaluate(model, *context["evaluation"], batch_size)
        improved = accuracy >= progress["best_accuracy"]
        if improved:
            progress.update(best_accuracy=accuracy, best_epoch=epoch)
        scheduler.step()
        progress["history"].append({"epoch": epoch, "lr": lr, "train_ce": ce, "anchor_penalty": penalty,
                                    "optimizer_steps": steps, "test_accuracy": accuracy, "seconds": time.monotonic() - started})
        status["stage"] = "checkpoint"
        progress.update(epoch=epoch, state_dict={key: value.detach().cpu() for key, value in model.state_dict().items()},
                        optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                        rng=snapshot_rng(generator, mask_generator))
        exp03.base.save_checkpoint(rolling, progress)
        status["epochs_completed"] = epoch
        if improved:
            save_best(best, progress)
        write_curves(output, progress)
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"{group} {epoch:03d}/{epochs} CE {ce:.6f}，中心罚项 {penalty:.6f}，准确率 {accuracy:.2f}%。", flush=True)

    status["stage"] = "finalization"
    reference = context["reference"]
    if not torch.equal(progress["rng"]["loader"], reference["loader_state"]):
        raise ValueError("最终数据迭代器随机状态与 E0002 SGD 对照不符。")
    if rolling.is_file():
        rolling.replace(last)
    write_curves(output, progress)
    final = progress["history"][-1]["test_accuracy"]
    return {"initial_accuracy": progress["initial_accuracy"], "best_accuracy": progress["best_accuracy"],
            "best_epoch": progress["best_epoch"], "final_accuracy": final,
            "optimizer_steps": sum(row["optimizer_steps"] for row in progress["history"]),
            "reference_final_accuracy": reference["final_accuracy"],
            "delta_to_sgd_pp": final - reference["final_accuracy"], "reference_loader_matches": True}


def run_group(group: str, args, context: dict) -> None:
    started = time.monotonic()
    output = HERE / "results" / f"b_seed_{args.b_seed}" / group
    weights, summary = output / "weights", output / "summary.json"
    recipe = group.split("/")[1]
    signature = {"group": group, "b_seed": args.b_seed, "temperature": TEMPERATURE, "training": context["training"],
                 "inputs_sha256": context["inputs_sha256"], "deterministic": context["config"].deterministic}
    if recipe == "mixconnect":
        signature.update(mix_probability=MIX_PROBABILITY, mask_seed=derive_mask_seed(args.b_seed))
    else:
        signature["anchor_strength"] = ANCHOR_STRENGTH
    if output.exists() and not args.resume:
        raise FileExistsError(f"已有分组目录，请使用 --resume：{output}")
    if summary.is_file() and json.loads(summary.read_text(encoding="utf-8"))["status"] == "complete":
        for path in (weights / "initial.pth", weights / "best.pth", weights / "last.pth",
                     output / "history.csv", output / "diagnostics.json"):
            if not path.is_file():
                raise FileNotFoundError(f"已完成组缺少产物：{path}")
        checkpoint(weights / "last.pth", signature)
        print(f"{group} 已完成，跳过。", flush=True)
        return

    weights.mkdir(parents=True, exist_ok=True)
    status = {"stage": "setup", "epochs_completed": 0}
    metadata = {"temperature": TEMPERATURE, "data_loss": "temperature_scaled_soft_cross_entropy"}
    try:
        outcome = train_group(group, output, signature, context, status)
    except (Exception, KeyboardInterrupt) as error:
        interrupted = isinstance(error, (BudgetExhausted, KeyboardInterrupt))
        exp03.base.save_json(summary, {"status": "interrupted" if interrupted else "failed", **status, **metadata,
                                       "error": f"{type(error).__name__}: {error}", "elapsed_seconds": time.monotonic() - started})
        if isinstance(error, FloatingPointError) or str(error) in NUMERICAL_ERRORS:
            print(f"{group} 在 {status['stage']} 失败：{error}", flush=True)
            return
        raise
    exp03.base.save_json(summary, {"status": "complete", "epochs_completed": status["epochs_completed"],
                                   **outcome, **metadata, "elapsed_seconds": time.monotonic() - started})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS, help="按指定顺序执行分组")
    parser.add_argument("--b-seed", type=int, default=42, help="已有同种子 E0002 SGD 对照的 B 种子")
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
        with (CACHE / "E0001.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            config = load_config(seed=args.b_seed, b_ratio="0.01")
            settings = exp03.read_settings(ROOT / "exp/03_topk/config.toml")
            training = exp03.read_training(ROOT / settings["training_config"])
            fixed = (settings["cpu_threads"], training["epochs"], training["batch_size"], training["lr"],
                     training["momentum"], training["weight_decay"], training["step_size"], training["gamma"])
            if fixed != (2, 100, 64, 0.1, 0.5, 5e-4, 60, 0.1):
                raise ValueError("当前 Exp03 设置与 E0002 的固定 SGD 对照不一致。")
            torch.set_num_threads(settings["cpu_threads"])
            template = build_model(MODEL, DATASET, config)
            bundle = AUTOPAPER / "inputs" / f"top{TOP_K}_b_seed_{args.b_seed}.pth"
            inputs = load_inputs(bundle, template, b_seed=args.b_seed)
            context = {"config": config, "template": template, "training": training,
                       "inputs_sha256": exp03.base.digest(bundle), "check_time": check_time}
            sources = {"H": inputs, "P": inputs.with_public_sources()}
            references = {source: reference_for(source, context | {"inputs": sources[source]})
                          for source in dict.fromkeys(group.split("/")[0] for group in args.groups)}
            check_time()
            seed_training(config)
            device = torch.device("cuda")
            context.update(device=device, evaluation=exp03.load_evaluation(settings, device))
            for group in args.groups:
                check_time()
                source = group.split("/")[0]
                run_group(group, args, context | {"inputs": sources[source], "reference": references[source]})
    except (BudgetExhausted, KeyboardInterrupt) as error:
        print(f"运行中断。{error}", file=sys.stderr, flush=True)
        return 2
    finally:
        print(f"run_elapsed_seconds={time.monotonic() - started:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
