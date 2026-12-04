"""在同一三段构造上配对比较随机头、岭回归头及 Joint 损失。"""

import argparse
import copy
import fcntl
import hashlib
import inspect
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

import torch

from autopaper.experiments.E0001.method import scaled_soft_ce, soften_probabilities
from autopaper.experiments.E0062.run import DECAY_AFTER, SAVE_EVERY, SCORE_EVERY, SPLIT_SEED
from autopaper.experiments.E0063.method import Displacements, RadialPath, fit_path, paired_bridge
from autopaper.experiments.E0063.views import apply_views, schedule
from autopaper.src.combination_training import (
    AUTOPAPER, CACHE, ROOT, BudgetExhausted, capture_rng, checkpoint, exp03, make_optimizer,
    restore_rng, seed_training, state_digest, validate_state,
)
from autopaper.src.inputs import HEAD
from autopaper.src.query_metrics import centered_logp_mse
from autopaper.src.query_study import EPS, SEEDS, STEPS, _metrics, measure, prepare_inputs, select_ridge, split_indices
from randomness import preserve_rng_state, torch_generator

GROUPS = {"legacy_t4": None, "ridge_t4": None, "ridge_mse_half": 0.5, "ridge_mse_one": 1.0}
HISTORY_FIELDS = ("step", "lr", "train_loss", "holdout_mse", "holdout_agreement_pct")
OUTPUT = HERE / "results"
TEMPERATURE = 4.0


def cpu_state(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def prepare(b_seed):
    settings = exp03.read_settings(ROOT / "exp/03_topk/config.toml")
    recipe = exp03.read_training(ROOT / settings["training_config"])
    training = {name: recipe[name] for name in ("batch_size", "lr", "momentum", "weight_decay", "gamma")}
    if tuple(training.values()) != (64, 0.1, 0.5, 5e-4, 0.1):
        raise ValueError("训练配置偏离固定的 SGD 配方。")

    bundle = AUTOPAPER / f"inputs/top12_b_seed_{b_seed}.pth"
    config, template, inputs = prepare_inputs(b_seed, bundle)
    fit, holdout = split_indices()
    batches, views = schedule(fit, config, training["batch_size"], STEPS)
    for start in range(0, STEPS, 7):
        cycle = batches[start:start + 7]
        combined = torch.cat(cycle)
        if ([len(batch) for batch in cycle] != [64] * min(6, len(cycle)) + ([16] if len(cycle) == 7 else [])
                or not torch.isin(combined, fit).all() or len(combined.unique()) != len(combined)):
            raise ValueError("训练批次不符合拟合集的无放回循环。")

    shared = {
        "b_seed": b_seed, "split_seed": SPLIT_SEED, "fit_indices": fit.tolist(), "holdout_indices": holdout.tolist(),
        "inputs_sha256": exp03.base.digest(bundle),
        "query_sha256": state_digest({"images": inputs.images, "probabilities": inputs.probabilities}),
        "starting_state_sha256": state_digest(inputs.initial_state()),
        "batch_order_sha256": state_digest({str(step): batch for step, batch in enumerate(batches, 1)}),
        "augmentation_sha256": state_digest({str(step): torch.stack(view) for step, view in enumerate(views, 1)}),
        "augmentation_seed": b_seed + 1, "training": training, "steps": STEPS, "decay_after_step": DECAY_AFTER,
        "deterministic": config.deterministic, "cpu_threads": settings["cpu_threads"],
        "initial_buffers": "released_task", "training_buffers": "update",
        "readout_sha256": hashlib.sha256("".join(
            inspect.getsource(fn) for fn in (_metrics, measure, select_ridge)
        ).encode()).hexdigest(),
        "source_sha256": {
            str(path.relative_to(AUTOPAPER)): exp03.base.digest(path)
            for path in (Path(__file__), HERE / "method.py", HERE / "views.py", AUTOPAPER / "src/query_metrics.py")
        },
    }
    return config, template, inputs, fit, holdout, batches, views, shared


def construct(template, inputs, fit, device, check_time):
    """仅将 400 个拟合行传给历史构造算子。"""
    subset = replace(inputs, images=inputs.images[fit], probabilities=inputs.probabilities[fit])
    local_rows = torch.arange(len(fit))
    model = copy.deepcopy(template)
    model.load_state_dict(inputs.initial_state(), strict=True)
    model.to(device)
    stages = {}
    for name, action, count, key in (
        ("paired_bridge", lambda: paired_bridge(model, template, subset, local_rows, check_time),
         11, "relative_solver_step"),
        ("predictive", lambda: fit_path(model, subset, local_rows, Displacements, check_time),
         29, "coefficients"),
        ("affine_path", lambda: fit_path(model, subset, local_rows, RadialPath, check_time),
         20, "coefficients"),
    ):
        check_time()
        started = time.monotonic()
        diagnostic = action()
        if len(diagnostic[key]) != count or diagnostic["construction_images"] != len(fit):
            raise ValueError(f"{name} 的构造模块数或拟合行数不符。")
        stages[name] = {
            **diagnostic, "state_sha256": state_digest(cpu_state(model)),
            "elapsed_seconds": time.monotonic() - started,
        }
        print(f"构造 {name} 完成，耗时 {stages[name]['elapsed_seconds']:.3f} 秒。", flush=True)

    state = cpu_state(model)
    validate_state(state, template.state_dict())
    if any(not torch.equal(state[name], inputs.public_state[name]) for name in HEAD):
        raise ValueError("三段构造改变了种子分类头。")
    if any(not torch.equal(state[name], value) for name, value in inputs.task_buffers.items()):
        raise ValueError("三段构造改变了发布 BN 缓冲区。")
    if any(module._forward_hooks or module._forward_pre_hooks for module in model.modules()):
        raise ValueError("三段构造结束后仍有临时前向钩子。")
    if not all(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError("构造导出的原生参数必须全部可训练。")
    return model, stages


def group_signature(shared, group):
    scale = GROUPS[group]
    return {
        **shared, "group": group, "head": "random" if group == "legacy_t4" else "ridge",
        "temperature": TEMPERATURE if scale is None else None,
        "loss": "scaled_soft_ce" if scale is None else "centered_logp_mse",
        "scale": scale, "eps": EPS,
    }


def write_initial(path, signature, state, stages, ridge):
    path.parent.mkdir(parents=True, exist_ok=True)
    exp03.base.save_checkpoint(path, {
        "signature": signature, "state_dict": state, "state_sha256": state_digest(state),
        "stages": stages, "ridge": ridge,
    })


def initial_states(root, prepared, device, check_time):
    config, template, inputs, fit, holdout, _, _, shared = prepared
    seed_training(config)
    legacy_path = root / "legacy_t4/weights/initial.pth"
    legacy_sig = group_signature(shared, "legacy_t4")
    if not legacy_path.is_file():
        if any(root.glob("*/weights/*.pth")):
            raise FileNotFoundError("已有训练产物缺少三段构造初值。")
        model, stages = construct(template, inputs, fit, device, check_time)
        write_initial(legacy_path, legacy_sig, cpu_state(model), stages, None)

    legacy = checkpoint(legacy_path, legacy_sig)
    check_initial(legacy, template)
    ridge_path = root / "ridge_t4/weights/initial.pth"
    ridge_sig = group_signature(shared, "ridge_t4")
    if not ridge_path.is_file():
        check_time()
        model = copy.deepcopy(template).to(device)
        model.load_state_dict(legacy["state_dict"], strict=True)
        ridge = select_ridge(
            model, inputs.images[fit].to(device), inputs.probabilities[fit].to(device),
            inputs.images[holdout].to(device), inputs.probabilities[holdout].to(device),
        )
        write_initial(ridge_path, ridge_sig, cpu_state(model), legacy["stages"], ridge)
        print(f"岭系数 {ridge['lambda']}，留出 MSE {ridge['mse']:.6f}。", flush=True)

    reference = checkpoint(ridge_path, ridge_sig)
    check_initial(reference, template)
    if any(not torch.equal(reference["state_dict"][name], legacy["state_dict"][name])
           for name in legacy["state_dict"].keys() - HEAD):
        raise ValueError("岭回归改动了分类头以外的构造状态。")
    initials = {"legacy_t4": legacy, "ridge_t4": reference}
    for group in ("ridge_mse_half", "ridge_mse_one"):
        path = (root / group) / "weights/initial.pth"
        signature = group_signature(shared, group)
        if not path.is_file():
            write_initial(path, signature, reference["state_dict"], legacy["stages"], reference["ridge"])
        initial = checkpoint(path, signature)
        check_initial(initial, template)
        if initial["state_sha256"] != reference["state_sha256"] or initial["ridge"] != reference["ridge"]:
            raise ValueError("各岭回归组须共享同一份完整初态和 λ 选择。")
        initials[group] = initial
    return initials


def check_initial(saved, template):
    validate_state(saved["state_dict"], template.state_dict())
    if state_digest(saved["state_dict"]) != saved["state_sha256"]:
        raise ValueError("初态校验摘要不符。")


def score(model, images, probabilities):
    with preserve_rng_state():
        metrics = measure(model, images, probabilities)
    if not all(math.isfinite(value) for value in (metrics["mse"], metrics["agreement_pct"])):
        raise FloatingPointError("留出指标出现非有限值。")
    return {"holdout_mse": metrics["mse"], "holdout_agreement_pct": metrics["agreement_pct"]}


def write_complete(output, progress, initial):
    history = progress["history"]
    signature = initial["signature"]
    exp03.write_table(output / "history.csv", history, HISTORY_FIELDS)
    exp03.base.save_json(output / "summary.json", {
        "status": "complete", "steps_completed": progress["step"], "loss": signature["loss"],
        "scale": signature["scale"], "temperature": signature["temperature"], "eps": EPS,
        "fit_count": len(signature["fit_indices"]), "holdout_count": len(signature["holdout_indices"]),
        "split_seed": signature["split_seed"], "initial_sha256": initial["state_sha256"],
        "final_sha256": progress["state_sha256"], "construction": initial["stages"], "ridge": initial["ridge"],
        "query_sha256": signature["query_sha256"], "batch_order_sha256": signature["batch_order_sha256"],
        "augmentation_sha256": signature["augmentation_sha256"], "initial": history[0], "final": history[-1],
    })


def train_group(output, initial, prepared, device, check_time):
    config, template, inputs, _, holdout, batches, views, shared = prepared
    signature = initial["signature"]
    group = signature["group"]
    training = shared["training"]
    weights = output / "weights"
    rolling, last = weights / "progress.pth", weights / "last.pth"
    recovery = last if last.is_file() else rolling
    saved = checkpoint(recovery, signature) if recovery.is_file() else None
    if saved is not None:
        step = saved["step"]
        validate_state(saved["state_dict"], initial["state_dict"])
        if (saved["initial_sha256"] != initial["state_sha256"] or type(step) is not int or not 0 <= step <= STEPS
                or state_digest(saved["state_dict"]) != saved["state_sha256"]
                or [row["step"] for row in saved["history"]] != list(range(0, step + 1, SCORE_EVERY))
                or (recovery == last and step != STEPS)):
            raise ValueError(f"恢复文件的状态、初值或进度不符：{recovery}")
        if recovery == last:
            write_complete(output, saved, initial)
            print(f"{group} 已完成，末步核验通过。", flush=True)
            return
    check_time()
    seed_training(config)
    generator = torch_generator(config)
    model = copy.deepcopy(template).to(device)
    model.load_state_dict(initial["state_dict"] if saved is None else saved["state_dict"], strict=True)
    model.train()
    optimizer = make_optimizer(model, "sgd_reference", training)
    images, probabilities = inputs.images.to(device), inputs.probabilities.to(device)
    holdout_data = images[holdout], probabilities[holdout]
    scale = signature["scale"]
    targets = soften_probabilities(probabilities, TEMPERATURE) if scale is None else probabilities
    if saved is None:
        history = [{"step": 0, "lr": training["lr"], "train_loss": None, **score(model, *holdout_data)}]
        completed = 0
    else:
        optimizer.load_state_dict(saved["optimizer"])
        restore_rng(saved["rng"], generator)
        history, completed = saved["history"], saved["step"]
        print(f"{group} 从第 {completed} 步恢复。", flush=True)

    def save_progress():
        state = cpu_state(model)
        progress = {
            "signature": signature, "step": completed, "history": history, "state_dict": state,
            "state_sha256": state_digest(state), "initial_sha256": initial["state_sha256"],
            "optimizer": optimizer.state_dict(), "rng": capture_rng(generator),
        }
        exp03.base.save_checkpoint(rolling, progress)
        return progress

    try:
        for step in range(completed + 1, STEPS + 1):
            check_time()
            lr = training["lr"] * (training["gamma"] if step > DECAY_AFTER else 1.0)
            optimizer.param_groups[0]["lr"] = lr
            batch = batches[step - 1]
            optimizer.zero_grad(set_to_none=True)
            logits = model(apply_views(images[batch], *views[step - 1]))
            if scale is None:
                loss = scaled_soft_ce(logits, targets[batch], TEMPERATURE)
            else:
                loss = scale * centered_logp_mse(logits, targets[batch], eps=EPS)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{group} 第 {step} 步出现非有限损失。")
            loss.backward()
            optimizer.step()
            if step % SCORE_EVERY == 0:
                history.append({"step": step, "lr": lr, "train_loss": loss.item(), **score(model, *holdout_data)})
            completed = step
            if step % SAVE_EVERY == 0:
                save_progress()
            if step % 80 == 0:
                print(f"{group} {step}/{STEPS}，留出 MSE {history[-1]['holdout_mse']:.6f}。", flush=True)
    except BudgetExhausted:
        save_progress()
        raise

    progress = save_progress()
    rolling.replace(last)
    write_complete(output, progress, initial)


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b-seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--max-seconds", type=float, default=1440)
    args = parser.parse_args()
    if not math.isfinite(args.max_seconds) or args.max_seconds <= 0:
        parser.error("墙钟额度必须是有限正数。")

    def check_time():
        if time.monotonic() - started >= args.max_seconds:
            raise BudgetExhausted("达到本次墙钟额度。")

    try:
        CACHE.mkdir(parents=True, exist_ok=True)
        with (CACHE / "E0001.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            prepared = prepare(args.b_seed)
            device = torch.device("cuda")
            root = OUTPUT / f"b_seed_{args.b_seed}"
            states = initial_states(root, prepared, device, check_time)
            for group, initial in states.items():
                train_group((root / group), initial, prepared, device, check_time)
    except (BlockingIOError, BudgetExhausted, KeyboardInterrupt) as error:
        print(f"运行中断。{error}", file=sys.stderr, flush=True)
        return 2
    finally:
        print(f"run_elapsed_seconds={time.monotonic() - started:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
