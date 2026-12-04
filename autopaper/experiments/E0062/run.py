"""比较普通 Joint 蒸馏的损失尺度与概率下限。"""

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

from autopaper.experiments.E0001.method import scaled_soft_ce, soften_probabilities
from autopaper.src.combination_training import (
    AUTOPAPER,
    CACHE,
    ROOT,
    BudgetExhausted,
    capture_rng,
    checkpoint,
    exp03,
    make_optimizer,
    restore_rng,
    seed_training,
    state_digest,
    validate_state,
)
from autopaper.src.inputs import QUERY_COUNT, load_inputs
from autopaper.src.query_metrics import centered_logp_mse
from config import load_config
from randomness import preserve_rng_state, torch_generator

SPLIT_SEED = 42
FIT_COUNT = 400
STEPS = 800
DECAY_AFTER = 480
SCORE_EVERY = 8
SAVE_EVERY = 56
GROUPS = {
    f"scale_{scale_name}__{floor_name}": (scale, eps)
    for scale_name, scale in (("0p5", 0.5), ("1", 1.0))
    for floor_name, eps in (("raw", None), ("floor_1e-8", 1e-8), ("floor_1e-7", 1e-7))
}
HISTORY_FIELDS = ("step", "lr", "train_loss", "holdout_centered_logp_mse", "holdout_teacher_top1_agreement")
OUTPUT = HERE / "results"
GROUPS["t6"] = (None, None)
SEEDS = (42, 1, 2)
EXTRA_SEED_GROUPS = ("scale_0p5__raw", "scale_1__raw", "t6")


def groups_for(b_seed):
    return GROUPS if b_seed == 42 else EXTRA_SEED_GROUPS


def group_output(b_seed, group):
    return OUTPUT / f"b_seed_{b_seed}" / group


def verified_initial(inputs, template, reference):
    """逐张量核对历史 H 初值与发布参数、公共权重及 BN 缓冲区。"""
    public = template.state_dict()
    validate_state(inputs.public_state, public)
    if any(not torch.equal(value, public[name]) for name, value in inputs.public_state.items()):
        raise ValueError("公共发布状态与同种子公共模型不一致。")
    initial = inputs.public_state | inputs.task_parameters
    validate_state(initial, public)
    saved = torch.load(reference, map_location="cpu", weights_only=True)
    validate_state(saved["state_dict"], initial)
    if any(not torch.equal(value, initial[name]) for name, value in saved["state_dict"].items()):
        raise ValueError("历史 H 与合法发布初值不一致。")
    digest = state_digest(initial)
    if saved["state_sha256"] != digest:
        raise ValueError("历史 H 的张量摘要不符。")
    return initial, digest


def prepare(b_seed):
    """核对发布缓存与历史共同初值，预先生成六组共享的划分与批次顺序。"""
    config = load_config(seed=b_seed, b_ratio="0.01")
    settings = exp03.read_settings(ROOT / "exp/03_topk/config.toml")
    recipe = exp03.read_training(ROOT / settings["training_config"])
    keys = ("batch_size", "lr", "momentum", "weight_decay", "gamma")
    training = {key: recipe[key] for key in keys}
    if tuple(training.values()) != (64, 0.1, 0.5, 5e-4, 0.1):
        raise ValueError("当前训练设置偏离固定 SGD 配方。")

    torch.set_num_threads(settings["cpu_threads"])
    template = exp03.build_public(settings, config)
    bundle = AUTOPAPER / f"inputs/top12_b_seed_{b_seed}.pth"
    reference = AUTOPAPER / f"experiments/E0048/results/t4/b_seed_{b_seed}/H/weights/initial.pth"
    inputs = load_inputs(bundle, template, b_seed=b_seed)
    initial, digest = verified_initial(inputs, template, reference)
    if (inputs.probabilities <= 0).any():
        raise ValueError("统一留出指标要求所有发布概率严格大于零。")

    split = torch.randperm(QUERY_COUNT, generator=torch_generator(load_config(seed=SPLIT_SEED)))
    fit, holdout = split[:FIT_COUNT], split[FIT_COUNT:]
    order = torch_generator(config)
    batches = []
    while len(batches) < STEPS:
        indices = fit[torch.randperm(len(fit), generator=order)]
        batches.extend(indices.split(training["batch_size"]))
    batches = batches[:STEPS]
    shared = {
        "b_seed": b_seed, "split_seed": SPLIT_SEED, "fit_indices": fit.tolist(),
        "holdout_indices": holdout.tolist(),
        "batch_order_sha256": state_digest({str(step): batch for step, batch in enumerate(batches, 1)}),
        "initial_sha256": digest, "inputs_sha256": exp03.base.digest(bundle),
        "query_sha256": state_digest({"images": inputs.images, "probabilities": inputs.probabilities}),
        "training": training, "steps": STEPS, "decay_after_step": DECAY_AFTER,
        "deterministic": config.deterministic, "cpu_threads": settings["cpu_threads"],
        "query_augmentation": False, "initial_buffers": "public", "training_buffers": "update",
        "runner_sha256": exp03.base.digest(Path(__file__)),
        "metric_sha256": exp03.base.digest(HERE.parents[1] / "src/query_metrics.py"),
    }
    return settings, config, template, inputs, initial, batches, holdout, shared


def signature_for(shared, group):
    scale, eps = GROUPS[group]
    return {
        **shared, "group": group, "scale": scale, "eps": eps,
        "loss": "scaled_soft_ce" if group == "t6" else "centered_logp_mse",
        "temperature": 6.0 if group == "t6" else None,
    }


def read_progress(path, signature, initial):
    saved = checkpoint(path, signature)
    step = saved["step"]
    if (type(step) is not int or not 0 <= step <= STEPS
            or [row["step"] for row in saved["history"]] != list(range(0, step + 1, SCORE_EVERY))):
        raise ValueError(f"检查点步数与留出曲线不一致：{path}")
    if path.name == "last.pth" and step != STEPS:
        raise ValueError(f"末步文件未达到固定训练步数：{path}")
    validate_state(saved["state_dict"], initial)
    return saved


def score_holdout(model, images, probabilities, batch_size):
    """以原始 log 概率计算留出均方误差和教师 top-1 一致率。"""
    was_training = model.training
    model.eval()
    try:
        with preserve_rng_state(), torch.inference_mode():
            logits = torch.cat([model(batch) for batch in images.split(batch_size)])
            mse = centered_logp_mse(logits, probabilities, eps=None).item()
            agreement = (logits.argmax(dim=1) == probabilities.argmax(dim=1)).sum().item()
    finally:
        model.train(was_training)
    if not math.isfinite(mse):
        raise FloatingPointError("留出均方误差出现非有限值。")
    return {"holdout_centered_logp_mse": mse, "holdout_teacher_top1_agreement": agreement / len(images)}


def write_complete(output, progress):
    history = progress["history"]
    signature = progress["signature"]
    exp03.write_table(output / "history.csv", history, HISTORY_FIELDS)
    exp03.base.save_json(output / "summary.json", {
        "status": "complete", "steps_completed": progress["step"], "scale": signature["scale"],
        "loss": signature["loss"], "temperature": signature["temperature"],
        "eps": signature["eps"], "initial": history[0], "final": history[-1],
    })


def train_group(group, prepared, device, check_time, output):
    _, config, template, inputs, initial, batches, holdout, shared = prepared
    signature = signature_for(shared, group)
    weights = output / "weights"
    rolling, last = weights / "progress.pth", weights / "last.pth"
    summary = output / "summary.json"
    if last.is_file():
        progress = read_progress(last, signature, initial)
        if not summary.is_file() or json.loads(summary.read_text(encoding="utf-8"))["status"] != "complete":
            write_complete(output, progress)
        elif not (output / "history.csv").is_file():
            raise FileNotFoundError(f"已完成组缺少留出曲线：{output}")
        print(f"{group} 已完成，跳过。", flush=True)
        return
    if summary.is_file() and json.loads(summary.read_text(encoding="utf-8"))["status"] == "complete":
        raise FileNotFoundError(f"已完成组缺少末步文件：{output}")

    check_time()
    seed_training(config)
    model = copy.deepcopy(template)
    progress = read_progress(rolling, signature, initial) if rolling.is_file() else None
    model.load_state_dict(initial if progress is None else progress["state_dict"])
    model.to(device).train()
    training = shared["training"]
    batch_size = training["batch_size"]
    optimizer = make_optimizer(model, "sgd_reference", training)
    rng = torch_generator(config)
    images = inputs.images.to(device)
    probabilities = inputs.probabilities.to(device)
    holdout = holdout.to(device)
    holdout_data = images[holdout], probabilities[holdout], batch_size
    temperature = signature["temperature"]
    softened = None if temperature is None else soften_probabilities(probabilities, temperature)

    if progress is None:
        history = [{"step": 0, "lr": training["lr"], "train_loss": None, **score_holdout(model, *holdout_data)}]
        step_completed = 0
    else:
        optimizer.load_state_dict(progress["optimizer"])
        restore_rng(progress["rng"], rng)
        history = progress["history"]
        step_completed = progress["step"]
        print(f"{group} 从第 {step_completed} 步恢复。", flush=True)

    def save_progress():
        weights.mkdir(parents=True, exist_ok=True)
        exp03.base.save_checkpoint(rolling, {
            "signature": signature, "step": step_completed, "history": history,
            "state_dict": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": capture_rng(rng),
        })

    try:
        for step in range(step_completed + 1, STEPS + 1):
            check_time()
            lr = training["lr"] * (training["gamma"] if step > DECAY_AFTER else 1.0)
            optimizer.param_groups[0]["lr"] = lr
            batch = batches[step - 1].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images[batch])
            if softened is None:
                loss = signature["scale"] * centered_logp_mse(logits, probabilities[batch], eps=signature["eps"])
            else:
                loss = scaled_soft_ce(logits, softened[batch], temperature)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"第 {step} 步的训练损失为非有限值。")
            loss.backward()
            optimizer.step()
            if step % SCORE_EVERY == 0:
                metrics = score_holdout(model, *holdout_data)
                history.append({"step": step, "lr": lr, "train_loss": loss.item(), **metrics})
            step_completed = step
            if step % SAVE_EVERY == 0 or step == STEPS:
                save_progress()
            if step % 80 == 0:
                print(f"{group} {step}/{STEPS}，留出 MSE {metrics['holdout_centered_logp_mse']:.6f}。", flush=True)
    except BudgetExhausted:
        save_progress()
        raise

    rolling.replace(last)
    write_complete(output, {"signature": signature, "step": step_completed, "history": history})


def report(device, check_time):
    """全部固定末步权重通过核对后才读取官方测试集。"""
    path = OUTPUT / "official_report.json"
    if path.is_file():
        print(f"已存在官方测试汇总：{path}", flush=True)
        return
    groups = [(seed, group) for seed in SEEDS for group in groups_for(seed)]
    missing = [(seed, group) for seed, group in groups
               if not (group_output(seed, group) / "weights/last.pth").is_file()]
    if missing:
        raise FileNotFoundError(f"官方评估要求全部 {len(groups)} 份固定末步权重齐备，缺少：{missing}")
    states = {}
    query_digest = None
    for seed in SEEDS:
        check_time()
        settings, config, template, _, initial, _, _, shared = prepare(seed)
        if query_digest is not None and shared["query_sha256"] != query_digest:
            raise ValueError("不同种子的发布查询配对不一致。")
        query_digest = shared["query_sha256"]
        for group in groups_for(seed):
            check_time()
            last = group_output(seed, group) / "weights/last.pth"
            states[seed, group] = read_progress(last, signature_for(shared, group), initial)["state_dict"]

    check_time()
    seed_training(config)
    evaluation = exp03.load_evaluation(settings, device)
    model = template.to(device)
    count = len(evaluation[1])
    results = []
    for (seed, group), state in states.items():
        check_time()
        model.load_state_dict(state)
        accuracy = exp03.evaluate(model, *evaluation, shared["training"]["batch_size"])
        results.append({"b_seed": seed, "group": group, "correct": round(accuracy * count / 100),
                        "official_test_accuracy_percent": accuracy})
    exp03.base.save_json(path, {"step": STEPS, "test_count": count, "results": results})
    print(f"官方测试汇总已保存：{path}", flush=True)


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify", "train", "report"))
    parser.add_argument("--b-seed", type=int, choices=SEEDS)
    parser.add_argument("--max-seconds", type=float, default=3600)
    args = parser.parse_args()
    if args.command == "report" and args.b_seed is not None:
        parser.error("官方评估必须汇总所有种子。")
    b_seed = 42 if args.b_seed is None else args.b_seed
    if not math.isfinite(args.max_seconds) or not 0 < args.max_seconds <= 28800:
        parser.error("本次墙钟预算必须在 0 到 28800 秒之间。")

    def check_time():
        if time.monotonic() - started >= args.max_seconds:
            raise BudgetExhausted("达到本次墙钟预算。")

    try:
        if args.command == "verify":
            *_, shared = prepare(b_seed)
            check_time()
            print(f"共同初值 {shared['initial_sha256']}，批次顺序 {shared['batch_order_sha256']}。", flush=True)
            return 0
        CACHE.mkdir(parents=True, exist_ok=True)
        with (CACHE / "E0001.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print("已有运行任务持有 GPU 锁。", file=sys.stderr, flush=True)
                return 2
            device = torch.device("cuda")
            if args.command == "train":
                prepared = prepare(b_seed)
                check_time()
                for group in groups_for(b_seed):
                    train_group(group, prepared, device, check_time, group_output(b_seed, group))
            else:
                report(device, check_time)
    except (BudgetExhausted, KeyboardInterrupt) as error:
        print(f"运行中断。{error}", file=sys.stderr, flush=True)
        return 2
    finally:
        print(f"run_elapsed_seconds={time.monotonic() - started:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
