"""扫描原图 Joint 蒸馏温度及中心化对数概率均方误差。"""

import argparse
import copy
import fcntl
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from autopaper.src.combination_training import (
    AUTOPAPER,
    CACHE,
    HISTORY_FIELDS,
    ROOT,
    BudgetExhausted,
    capture_rng,
    checkpoint,
    exp03,
    make_optimizer,
    restore_rng,
    save_best,
    seed_training,
    state_digest,
    train_tempered_epoch,
    validate_best,
    validate_progress,
    validate_state,
)
from autopaper.src.inputs import load_inputs
from config import load_config
from randomness import seed_worker, torch_generator

GROUPS = {"t6": 6.0, "t8": 8.0, "t12": 12.0, "t16": 16.0, "centered_logp_mse": None}
B_SEED = 42
REFERENCE = AUTOPAPER / "experiments/E0048/results/t4/b_seed_42/H/weights/initial.pth"
BUNDLE = AUTOPAPER / "inputs/top12_b_seed_42.pth"


def centered_logp_mse(logits, probabilities):
    """在每个样本内移除类别均值，按全部元素计算均方误差。"""
    target = probabilities.log()
    target = target - target.mean(dim=-1, keepdim=True)
    predictions = logits - logits.mean(dim=-1, keepdim=True)
    return F.mse_loss(predictions, target)


def train_centered_mse_epoch(model, batches, optimizer, device):
    model.train()
    total, count = 0.0, 0
    for images, probabilities in batches:
        images = images.to(device, non_blocking=True)
        probabilities = probabilities.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        loss = centered_logp_mse(model(images), probabilities)
        if not torch.isfinite(loss):
            raise FloatingPointError("中心化均方误差出现非有限损失。")
        loss.backward()
        optimizer.step()
        total += loss.item() * len(images)
        count += len(images)
    return total / count


def checked_batches(loader, check_time):
    for batch in loader:
        check_time()
        yield batch


def verified_initial(inputs, template):
    """以合法发布包组装状态，并与历史 Joint 初值逐张量核对。"""
    public = template.state_dict()
    validate_state(inputs.public_state, public)
    if any(not torch.equal(value, public[name]) for name, value in inputs.public_state.items()):
        raise ValueError("公共发布状态与同种子公共模型不一致。")
    initial = inputs.public_state | inputs.task_parameters
    validate_state(initial, public)
    reference = torch.load(REFERENCE, map_location="cpu", weights_only=True)
    validate_state(reference["state_dict"], initial)
    for name, value in reference["state_dict"].items():
        if not torch.equal(value, initial[name]):
            raise ValueError(f"Joint 历史初值与合法发布包不一致：{name}")
    digest = state_digest(initial)
    if reference["state_sha256"] != digest:
        raise ValueError("Joint 历史初值的张量摘要不符。")
    return initial, digest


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
        state = context["initial"]
    model.load_state_dict(state, strict=True)
    model.to(device)
    loader = DataLoader(
        TensorDataset(inputs.images, inputs.probabilities), batch_size=training["batch_size"],
        shuffle=True, num_workers=0, worker_init_fn=seed_worker, generator=generator,
        pin_memory=device.type == "cuda", drop_last=False,
    )
    weights.mkdir(parents=True, exist_ok=True)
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
        batches = checked_batches(loader, context["check_time"])
        if temperature is None:
            loss = train_centered_mse_epoch(model, batches, optimizer, device)
        else:
            loss = train_tempered_epoch(model, batches, optimizer, device, temperature)
        context["check_time"]()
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


def run(args, check_time):
    check_time()
    config = load_config(seed=B_SEED, b_ratio="0.01")
    settings = exp03.read_settings(ROOT / "exp/03_topk/config.toml")
    training = exp03.read_training(ROOT / settings["training_config"])
    keys = ("epochs", "batch_size", "lr", "momentum", "weight_decay", "step_size", "gamma")
    if tuple(training[key] for key in keys) != (100, 64, 0.1, 0.5, 5e-4, 60, 0.1):
        raise ValueError("当前 Exp03 设置偏离固定 SGD 比较配方。")
    torch.set_num_threads(settings["cpu_threads"])
    template = exp03.build_public(settings, config)
    inputs = load_inputs(BUNDLE, template, b_seed=B_SEED)
    initial, initial_sha256 = verified_initial(inputs, template)
    if "centered_logp_mse" in args.groups and (inputs.probabilities <= 0).any():
        raise ValueError("中心化对数概率要求每个已发布的概率严格大于零。")
    print(f"Joint 初值已核验，状态摘要 {initial_sha256}，共 {len(initial)} 个张量。", flush=True)
    if args.verify_only:
        check_time()
        return

    shared = {
        "b_seed": B_SEED, "inputs_sha256": exp03.base.digest(BUNDLE), "training": training,
        "initial_sha256": initial_sha256, "deterministic": config.deterministic,
        "cpu_threads": settings["cpu_threads"], "query_augmentation": False,
        "initial_buffers": "public", "training_parameters": "all", "training_buffers": "update",
        "runner_sha256": exp03.base.digest(Path(__file__)),
        "tempered_runner_sha256": exp03.base.digest(
            AUTOPAPER / "experiments/E0001/run.py"
        ),
        "tempered_loss_sha256": exp03.base.digest(
            AUTOPAPER / "experiments/E0001/method.py"
        ),
    }
    outputs = HERE / "results" / f"b_seed_{B_SEED}"
    pending = []
    for group in args.groups:
        check_time()
        output = outputs / group
        if output.exists() and not args.resume:
            raise FileExistsError(f"已有分组目录，请使用 --resume：{output}")
        temperature = GROUPS[group]
        loss = "centered_logp_mse" if temperature is None else "scaled_soft_ce"
        signature = {**shared, "group": group, "temperature": temperature, "loss": loss}
        result = output / "summary.json"
        if result.is_file() and json.loads(result.read_text(encoding="utf-8"))["status"] == "complete":
            progress = checkpoint(output / "weights/last.pth", signature)
            validate_progress(progress, initial, training["epochs"])
            validate_best(output / "weights/best.pth", signature, progress, initial)
            if progress["epoch"] != training["epochs"] or not (output / "history.csv").is_file():
                raise ValueError(f"已完成组缺少末轮记录：{output}")
            print(f"{group} 已完成，跳过。", flush=True)
            continue
        metadata = {"initial_sha256": initial_sha256, "temperature": temperature, "loss": loss}
        pending.append((group, output, signature, metadata))

    if not pending:
        return
    check_time()
    seed_training(config)
    device = torch.device("cuda")
    context = {
        "template": template, "inputs": inputs, "initial": initial, "config": config, "device": device,
        "evaluation": exp03.load_evaluation(settings, device), "check_time": check_time,
    }
    for group, output, signature, metadata in pending:
        check_time()
        started = time.monotonic()
        status = {"epochs_completed": 0}
        try:
            outcome = train_group(group, output, signature, context, status)
        except (Exception, KeyboardInterrupt) as error:
            interrupted = isinstance(error, (BudgetExhausted, KeyboardInterrupt))
            exp03.base.save_json(output / "summary.json", {
                "status": "interrupted" if interrupted else "failed", **status, **metadata,
                "error": f"{type(error).__name__}: {error}", "elapsed_seconds": time.monotonic() - started,
            })
            raise
        exp03.base.save_json(output / "summary.json", {
            "status": "complete", **status, **metadata, **outcome,
            "elapsed_seconds": time.monotonic() - started,
        })


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", nargs="+", choices=tuple(GROUPS), default=tuple(GROUPS))
    parser.add_argument("--max-seconds", type=float, default=3600)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verify-only", action="store_true", help="只在 CPU 核验共同初值")
    args = parser.parse_args()
    if len(args.groups) != len(set(args.groups)):
        parser.error("分组不能重复。")
    if not math.isfinite(args.max_seconds) or not 0 < args.max_seconds <= 28800:
        parser.error("本次墙钟预算必须在 0 到 28800 秒之间。")

    def check_time():
        if time.monotonic() - started >= args.max_seconds:
            raise BudgetExhausted("达到本次墙钟预算，可从最近整轮恢复。")

    try:
        if args.verify_only:
            run(args, check_time)
        else:
            CACHE.mkdir(parents=True, exist_ok=True)
            with (CACHE / "E0001.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    print("已有训练任务持有 GPU 锁。", file=sys.stderr, flush=True)
                    return 2
                run(args, check_time)
    except (BudgetExhausted, KeyboardInterrupt) as error:
        print(f"运行中断。{error}", file=sys.stderr, flush=True)
        return 2
    finally:
        print(f"run_elapsed_seconds={time.monotonic() - started:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
