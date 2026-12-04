"""验证组合初值，按统一 SGD 规则训练并保存整轮检查点。"""

from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import importlib
import inspect
import json
import math
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset

from autopaper.experiments.E0001.run import (
    AUTOPAPER,
    CACHE,
    ROOT,
    BudgetExhausted,
    capture_rng,
    checkpoint,
    make_optimizer,
    restore_rng,
    save_best,
    seed_training,
    train_tempered_epoch,
)
from autopaper.src.inputs import HEAD, TOP_K, CandidateInputs, load_inputs
from config import load_config
from randomness import seed_worker, torch_generator

exp03 = importlib.import_module("exp.03_topk.train")
HISTORY_FIELDS = ("epoch", "lr", "train_loss", "test_accuracy", "seconds")
Constructor = Callable[[CandidateInputs], tuple[dict[str, Tensor], dict]]


def state_digest(state: dict[str, Tensor]) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(json.dumps((name, str(tensor.dtype), list(tensor.shape))).encode())
        digest.update(memoryview(tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy()))
    return digest.hexdigest()


def validate_state(state: dict, reference: dict[str, Tensor]) -> None:
    if not isinstance(state, dict) or state.keys() != reference.keys():
        raise ValueError("状态的张量键集合与协议不符。")
    for name, expected in reference.items():
        value = state[name]
        if (not isinstance(value, Tensor) or value.device.type != "cpu"
                or value.layout != torch.strided or value.shape != expected.shape
                or value.dtype != expected.dtype or not torch.isfinite(value).all()):
            raise ValueError(f"状态含设备、形状、精度或数值不符的张量：{name}")


def validate_initial(state: dict, inputs: CandidateInputs, public: dict[str, Tensor]) -> None:
    validate_state(state, public)
    for name in public.keys() - inputs.task_parameters.keys():
        if not torch.equal(state[name], public[name]):
            raise ValueError(f"不可组合位置偏离同种子公共状态：{name}")


def prepare_initial(
    output: Path, signature: dict, constructor: Constructor, inputs: CandidateInputs,
    public: dict[str, Tensor], config,
) -> dict:
    path = output / "weights/initial.pth"
    result = output / "summary.json"
    if path.is_file():
        initial = checkpoint(path, signature)
        state = initial["state_dict"]
        validate_initial(state, inputs, public)
        if initial["state_sha256"] != state_digest(state):
            raise ValueError(f"已有组合初值的张量摘要不符：{path}")
    else:
        if any((path.parent / f"{name}.pth").exists() for name in ("progress", "last", "best")):
            raise FileNotFoundError(f"已有训练权重缺少对应初值：{path}")
        started = time.monotonic()
        seed_training(config)
        # 各组使用独立副本，候选内的原位计算不会污染公共参照或其他组。
        updates, diagnostics = constructor(copy.deepcopy(inputs))
        validate_state(updates, inputs.task_parameters)
        if not isinstance(diagnostics, dict):
            raise ValueError("构造诊断必须是 JSON 对象。")
        diagnostics = json.loads(json.dumps(diagnostics, allow_nan=False))
        state = public | {name: value.detach().clone() for name, value in updates.items()}
        validate_initial(state, inputs, public)
        initial = {
            "signature": signature, "state_dict": state, "state_sha256": state_digest(state),
            "construction_seconds": time.monotonic() - started, "diagnostics": diagnostics,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        exp03.base.save_checkpoint(path, initial)
    metadata = {
        "initial_sha256": initial["state_sha256"], "temperature": signature["temperature"],
        "construction_seconds": initial["construction_seconds"], "diagnostics": initial["diagnostics"],
    }
    if not result.is_file():
        exp03.base.save_json(result, {"status": "constructed", "epochs_completed": 0, **metadata})
    return metadata


def validate_progress(progress: dict, reference: dict[str, Tensor], epochs: int) -> None:
    epoch, history = progress["epoch"], progress["history"]
    if (type(epoch) is not int or not 0 <= epoch <= epochs
            or [row["epoch"] for row in history] != list(range(1, epoch + 1))):
        raise ValueError("恢复检查点的轮次与学习曲线不一致。")
    if history:
        best = max(history, key=lambda row: (row["test_accuracy"], row["epoch"]))
        if (progress["best_epoch"], progress["best_accuracy"]) != (best["epoch"], best["test_accuracy"]):
            raise ValueError("恢复检查点的最佳轮次与学习曲线不一致。")
    validate_state(progress["state_dict"], reference)


def validate_best(path: Path, signature: dict, progress: dict, reference: dict[str, Tensor]) -> None:
    best = checkpoint(path, signature)
    if (best["epoch"], best["test_accuracy"]) != (progress["best_epoch"], progress["best_accuracy"]):
        raise ValueError(f"最佳检查点与恢复状态不一致：{path}")
    validate_state(best["state_dict"], reference)


def train_group(
    group: str, output: Path, signature: dict, context: dict, status: dict,
) -> dict:
    training, temperature = signature["training"], signature["temperature"]
    inputs, config, device = context["inputs"], context["config"], context["device"]
    weights = output / "weights"
    rolling, last, best = (weights / f"{name}.pth" for name in ("progress", "last", "best"))
    recovery = rolling if rolling.is_file() else last if last.is_file() else None
    model = copy.deepcopy(context["template"])
    seed_training(config)
    generator = torch_generator(config)
    progress = None
    if recovery is not None:
        progress = checkpoint(recovery, signature)
        validate_progress(progress, inputs.public_state, training["epochs"])
        state = progress["state_dict"]
        status["epochs_completed"] = progress["epoch"]
        if progress["epoch"]:
            # 最新整轮可能已落盘而最佳权重尚未来得及落盘。
            if progress["best_epoch"] == progress["epoch"]:
                save_best(best, progress)
            else:
                validate_best(best, signature, progress, inputs.public_state)
        print(f"{group} 从第 {progress['epoch']} 轮恢复。", flush=True)
    else:
        state = torch.load(weights / "initial.pth", map_location="cpu", weights_only=True)["state_dict"]
    model.load_state_dict(state, strict=True)
    model.to(device)
    loader = DataLoader(
        TensorDataset(inputs.images, inputs.probabilities), batch_size=training["batch_size"],
        shuffle=True, num_workers=0, worker_init_fn=seed_worker, generator=generator,
        pin_memory=device.type == "cuda", drop_last=False,
    )
    optimizer = make_optimizer(model, "sgd_reference", training)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=training["step_size"], gamma=training["gamma"])
    if progress is not None:
        optimizer.load_state_dict(progress["optimizer"])
        scheduler.load_state_dict(progress["scheduler"])
        restore_rng(progress["rng"], generator)
    else:
        context["check_time"]()
        initial = exp03.evaluate(model, *context["evaluation"], training["batch_size"])
        progress = {
            "signature": signature, "epoch": 0, "initial_accuracy": initial, "history": [],
            "best_accuracy": -1.0, "best_epoch": 0, "state_dict": state,
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "rng": capture_rng(generator),
        }
        exp03.base.save_checkpoint(rolling, progress)
        print(f"{group} 初始准确率 {initial:.2f}%。", flush=True)

    history = progress["history"]
    epochs, batch_size = training["epochs"], training["batch_size"]
    for epoch in range(progress["epoch"] + 1, epochs + 1):
        context["check_time"]()
        started = time.monotonic()
        lr = optimizer.param_groups[0]["lr"]
        if temperature == 1.0:
            loss = exp03.train_epoch(model, loader, optimizer, device)
        else:
            loss = train_tempered_epoch(model, loader, optimizer, device, temperature)
        accuracy = exp03.evaluate(model, *context["evaluation"], batch_size)
        improved = accuracy >= progress["best_accuracy"]
        if improved:
            progress.update(best_accuracy=accuracy, best_epoch=epoch)
        scheduler.step()
        history.append({"epoch": epoch, "lr": lr, "train_loss": loss, "test_accuracy": accuracy,
                        "seconds": time.monotonic() - started})
        progress.update(
            epoch=epoch, state_dict={name: value.detach().cpu() for name, value in model.state_dict().items()},
            optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), rng=capture_rng(generator),
        )
        exp03.base.save_checkpoint(rolling, progress)
        status["epochs_completed"] = epoch
        if improved:
            save_best(best, progress)
        exp03.write_table(output / "history.csv", history, HISTORY_FIELDS)
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"{group} {epoch:03d}/{epochs} 损失 {loss:.6f}，准确率 {accuracy:.2f}%。", flush=True)

    if rolling.is_file():
        rolling.replace(last)
    exp03.write_table(output / "history.csv", history, HISTORY_FIELDS)
    return {
        "initial_accuracy": progress["initial_accuracy"], "best_accuracy": progress["best_accuracy"],
        "best_epoch": progress["best_epoch"], "final_accuracy": history[-1]["test_accuracy"],
        "steps_completed": epochs * len(loader), "selection": "official_test_accuracy_later_tie",
    }


def run_groups(args, experiment_dir: Path, constructors: dict[str, Constructor], check_time: Callable) -> None:
    config = load_config(seed=args.b_seed, b_ratio="0.01")
    settings = exp03.read_settings(ROOT / "exp/03_topk/config.toml")
    training = exp03.read_training(ROOT / settings["training_config"])
    keys = ("epochs", "batch_size", "lr", "momentum", "weight_decay", "step_size", "gamma")
    if tuple(training[key] for key in keys) != (100, 64, 0.1, 0.5, 5e-4, 60, 0.1):
        raise ValueError("当前 Exp03 设置偏离固定 SGD 比较配方。")
    torch.set_num_threads(settings["cpu_threads"])
    template = exp03.build_public(settings, config)
    bundle = AUTOPAPER / "inputs" / f"top{TOP_K}_b_seed_{args.b_seed}.pth"
    inputs = load_inputs(bundle, template, b_seed=args.b_seed)
    public = template.state_dict()
    validate_state(inputs.public_state, public)
    if any(not torch.equal(value, public[name]) for name, value in inputs.public_state.items()):
        raise ValueError("发布包的公共状态与重建的同种子公共状态不一致。")
    if not HEAD <= set(inputs.protected):
        raise ValueError("组合初始化必须保留完整的 B 公共分类头。")

    shared = {
        "b_seed": args.b_seed, "inputs_sha256": exp03.base.digest(bundle), "training": training,
        "temperature": args.temperature, "deterministic": config.deterministic,
        "cpu_threads": settings["cpu_threads"], "query_augmentation": False,
        "initial_buffers": "public", "training_parameters": "all", "training_buffers": "update",
        "runner_sha256": exp03.base.digest(Path(__file__)),
    }
    root = experiment_dir / "results"
    if args.temperature != 1.0:
        root /= "t4"
    pending = []
    for group in args.groups:
        check_time()
        constructor = constructors[group]
        output = root / f"b_seed_{args.b_seed}" / group
        if output.exists() and not args.resume:
            raise FileExistsError(f"已有分组目录，请使用 --resume：{output}")
        source = Path(inspect.getfile(inspect.unwrap(constructor)))
        signature = {**shared, "group": group, "constructor": constructor.__qualname__,
                     "constructor_sha256": exp03.base.digest(source)}
        metadata = prepare_initial(output, signature, constructor, inputs, public, config)
        signature = {**signature, "initial_sha256": metadata["initial_sha256"]}
        summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        if summary["status"] == "complete":
            progress = checkpoint(output / "weights/last.pth", signature)
            validate_progress(progress, public, training["epochs"])
            validate_best(output / "weights/best.pth", signature, progress, public)
            if progress["epoch"] != training["epochs"] or not (output / "history.csv").is_file():
                raise ValueError(f"已完成组缺少末轮记录：{output}")
            print(f"{group} 已完成，跳过。", flush=True)
        else:
            print(f"{group} 组合初值已验证并保存。", flush=True)
            pending.append((group, output, signature, metadata))

    if args.construct_only or not pending:
        return
    check_time()
    seed_training(config)
    device = torch.device("cuda")
    context = {
        "template": template, "inputs": inputs, "config": config, "device": device,
        "evaluation": exp03.load_evaluation(settings, device), "check_time": check_time,
    }
    for group, output, signature, metadata in pending:
        check_time()
        started = time.monotonic()
        status = {"epochs_completed": 0}
        result = output / "summary.json"
        try:
            outcome = train_group(group, output, signature, context, status)
        except (Exception, KeyboardInterrupt) as error:
            interrupted = isinstance(error, (BudgetExhausted, KeyboardInterrupt))
            exp03.base.save_json(result, {
                "status": "interrupted" if interrupted else "failed", **status, **metadata,
                "error": f"{type(error).__name__}: {error}", "elapsed_seconds": time.monotonic() - started,
            })
            raise
        exp03.base.save_json(result, {
            "status": "complete", **status, **metadata, **outcome,
            "elapsed_seconds": time.monotonic() - started,
        })


def main(experiment_dir: Path, constructors: dict[str, Constructor]) -> int:
    """运行指定组的合法初值构造及统一训练，支持从最近整轮恢复。"""
    experiment_dir = experiment_dir.resolve()
    if AUTOPAPER not in experiment_dir.parents:
        raise ValueError("实验目录必须在 autopaper 内。")
    if not constructors or any(not re.fullmatch(r"[A-Za-z0-9_-]+", group) for group in constructors):
        raise ValueError("组名只能使用字母、数字、下划线和连字符。")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", nargs="+", choices=tuple(constructors), default=tuple(constructors))
    parser.add_argument("--b-seed", type=int, default=42)
    parser.add_argument("--max-seconds", type=float, default=3600)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--temperature", type=float, choices=(1.0, 4.0), default=1.0)
    parser.add_argument("--construct-only", action="store_true", help="只用 CPU 生成并验证组合初值")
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
            run_groups(args, experiment_dir, constructors, check_time)
    except (BudgetExhausted, KeyboardInterrupt) as error:
        print(f"运行中断。{error}", file=sys.stderr, flush=True)
        return 2
    finally:
        print(f"run_elapsed_seconds={time.monotonic() - started:.3f}", flush=True)
    return 0
