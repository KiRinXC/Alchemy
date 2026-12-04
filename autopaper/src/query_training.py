"""训练固定查询集上的原生模型，支持按步恢复。"""

import argparse
import fcntl
import math
import sys
import time
from pathlib import Path

import torch
from torch import nn

from autopaper.src.combination_training import (
    CACHE,
    BudgetExhausted,
    checkpoint,
    exp03,
    seed_training,
    state_digest,
    validate_state,
)
from autopaper.src.query_metrics import centered_logp_mse
from autopaper.src.query_study import EPS, SEEDS, STEPS, convolution_names, measure

SCORE_EVERY = 8
SAVE_EVERY = 56
WEIGHT_DECAY = 0.0005
L2SP = 0.01
VISIBLE_LR = 0.00025
UNFREEZE_AFTER = 600
MAX_GRAD_NORM = 1.0


class BatchNormMoments:
    """收集每个冻结 BN 之前的可微批均值和方差损失。"""

    def __init__(self, layers):
        self.losses = []
        self.enabled = True
        self.hooks = [layer.register_forward_pre_hook(self.record) for layer in layers]

    def record(self, layer, args):
        if not self.enabled:
            return
        variance, mean = torch.var_mean(args[0], dim=(0, 2, 3), correction=0)
        self.losses.append(
            (mean - layer.running_mean).square().mean()
            + (variance - layer.running_var).square().mean()
        )

    def loss(self):
        if len(self.losses) != len(self.hooks):
            raise ValueError("每个 BN 层每步必须执行一次。")
        result = torch.stack(self.losses).mean()
        self.losses.clear()
        return result

    def close(self):
        for hook in self.hooks:
            hook.remove()
        self.losses.clear()


def _parameter_setup(model, inputs, recipe):
    visible, unknown = convolution_names(model, inputs)
    parameters = dict(model.named_parameters())
    layers = [module for module in model.modules() if isinstance(module, nn.BatchNorm2d)]
    if len(layers) != 20:
        raise ValueError("预期恰好 20 个 BN 层。")
    model.train()
    joint = recipe == "joint_sgd"
    if not joint:
        for layer in layers:
            layer.eval().requires_grad_(False)
        for name in visible:
            parameters[name].requires_grad_(False)

    if recipe == "unfreeze_l2sp":
        groups = [{"params": [value for value in parameters.values() if value.requires_grad]},
                  {"params": [parameters[name] for name in sorted(visible)], "lr": 0.0}]
    else:
        groups = [value for value in parameters.values() if value.requires_grad]
    if recipe == "adamw":
        optimizer = torch.optim.AdamW(groups, lr=1e-3, weight_decay=WEIGHT_DECAY)
    else:
        optimizer = torch.optim.SGD(groups, lr=0.1, momentum=0.5, weight_decay=WEIGHT_DECAY)

    head = 2
    freeze = {"initial_trainable_tensors": len(unknown) + head if not joint else len(parameters),
              "initial_frozen_visible_convolutions": len(visible) if not joint else 0,
              "frozen_bn_layers": len(layers) if not joint else 0,
              "frozen_bn_affine_tensors": len(layers) * 2 if not joint else 0,
              "frozen_bn_buffer_tensors": len(inputs.task_buffers) if not joint else 0}
    freeze["final_trainable_tensors"] = freeze["initial_trainable_tensors"]
    freeze["final_frozen_visible_convolutions"] = freeze["initial_frozen_visible_convolutions"]
    if recipe == "unfreeze_l2sp":
        freeze["final_trainable_tensors"] += len(visible)
        freeze["final_frozen_visible_convolutions"] = 0
    return optimizer, visible, layers, freeze


def _learning_rate(recipe, step):
    if recipe == "adamw":
        return 1e-5 + (1e-3 - 1e-5) * 0.5 * (1 + math.cos(math.pi * (step - 1) / (STEPS - 1)))
    return 0.1 if step <= 480 else 0.01


def _differences(state, reference, names):
    return {
        name: float((state[name].double() - reference[name].double()).norm())
        for name in sorted(names)
    }


def _unfreeze_checkpoint(state, initial, inputs, visible):
    """核对解冻前可见卷积和 BN 与各自参考状态逐张量一致。"""
    published = inputs.task_parameters | inputs.task_buffers
    bn_names = published.keys() - visible
    frozen = {name: state[name].detach().cpu() for name in published}
    to_initial = _differences(frozen, initial, visible)
    to_a = _differences(frozen, published, visible)
    if any(to_initial.values()) or any(to_a.values()):
        raise ValueError("解冻前的可见卷积偏离初值或发布值。")
    if any(not torch.equal(frozen[name], initial[name])
           or not torch.equal(frozen[name], published[name]) for name in bn_names):
        raise ValueError("解冻前的 BN 张量偏离初值或发布值。")
    return {"step": UNFREEZE_AFTER, "visible_l2_to_initial": to_initial,
            "visible_l2_to_a": to_a, "bn_tensors_verified": len(bn_names)}


def _validate_unfreeze_record(record, inputs, visible):
    zero = dict.fromkeys(sorted(visible), 0.0)
    bn_count = len(inputs.task_parameters) - len(visible) + len(inputs.task_buffers)
    if record != {"step": UNFREEZE_AFTER, "visible_l2_to_initial": zero,
                  "visible_l2_to_a": zero, "bn_tensors_verified": bn_count}:
        raise ValueError("缺少有效的解冻前可见卷积与 BN 校验记录。")


def _write_complete(output, progress, initial, inputs, visible):
    history = progress["history"]
    state = progress["state_dict"]
    validate_state(state, initial)
    phase = progress["signature"]["recipe"]
    fixed_bn = (inputs.task_parameters.keys() - visible) | inputs.task_buffers.keys()
    if phase != "joint_sgd" and any(not torch.equal(state[name], initial[name]) for name in fixed_bn):
        raise ValueError("末步保存的 BN 张量发生了变化。")
    if phase in ("sgd", "sgd_clipped", "adamw") and any(
            not torch.equal(state[name], initial[name]) for name in visible):
        raise ValueError("末步保存的冻结可见卷积发生了变化。")

    exp03.write_table(output / "history.csv", history, history[0].keys())
    summary = {
        "status": "complete",
        "steps_completed": progress["step"],
        "initial": history[0],
        "final": history[-1],
        "initialization": progress["signature"]["initialization"],
        "freeze": progress["freeze"],
        "visible_l2_to_initial": _differences(state, initial, visible),
        "visible_l2_to_a": _differences(state, inputs.task_parameters, visible),
        "recovered_from_steps": progress["recovered_from_steps"],
    }
    if phase == "unfreeze_l2sp":
        record = progress["unfreeze_checkpoint"]
        _validate_unfreeze_record(record, inputs, visible)
        summary["unfreeze_checkpoint"] = record
    exp03.base.save_json(output / "summary.json", summary)


def train_group(output, model, config, inputs, initial, initialization, batches, holdout,
                recipe, device, check_time, augment=None, view_signature=None):
    """执行一组训练，断点含优化器与固定批次/视图的标识。"""
    check_time()
    visible, _ = convolution_names(model, inputs)
    clip_norm = MAX_GRAD_NORM if recipe in ("sgd_clipped", "unfreeze_l2sp") else None
    signature = {
        "recipe": recipe, "b_seed": config.seed, "deterministic": config.deterministic,
        "steps": STEPS, "eps": EPS, "weight_decay": WEIGHT_DECAY, "device": str(device),
        "initialization": initialization, "initial_sha256": state_digest(initial),
        "query_sha256": state_digest({"images": inputs.images, "probabilities": inputs.probabilities}),
        "holdout_sha256": state_digest({"holdout": holdout}),
        "batch_sha256": state_digest({str(step): batch for step, batch in enumerate(batches)}),
        "view_sha256": view_signature, "trainer_sha256": exp03.base.digest(Path(__file__)),
        "l2sp": L2SP if recipe == "unfreeze_l2sp" else None,
        "max_grad_norm": clip_norm,
        "visible_lr": VISIBLE_LR if recipe == "unfreeze_l2sp" else None,
        "unfreeze_after": UNFREEZE_AFTER if recipe == "unfreeze_l2sp" else None,
    }
    weights = output / "weights"
    initial_path, rolling, last = (weights / f"{name}.pth" for name in ("initial", "progress", "last"))
    failure_path = weights / "failed.pth"
    weights.mkdir(parents=True, exist_ok=True)
    if initial_path.is_file():
        previous = checkpoint(initial_path, signature)
        validate_state(previous["state_dict"], initial)
        if state_digest(previous["state_dict"]) != signature["initial_sha256"]:
            raise ValueError("训练初值的张量摘要不符。")
    else:
        if rolling.exists() or last.exists():
            raise FileNotFoundError(f"已有训练权重缺少对应初值：{output}")
        exp03.base.save_checkpoint(initial_path, {"signature": signature, "state_dict": initial})
    if last.is_file():
        progress = checkpoint(last, signature)
        if progress["step"] != STEPS:
            raise ValueError("末步权重的训练步数不符。")
        _write_complete(output, progress, initial, inputs, visible)
        rolling.unlink(missing_ok=True)
        print(f"{recipe} 已完成。", flush=True)
        return
    if failure_path.is_file():
        failure = checkpoint(failure_path, signature)
        exp03.write_table(output / "history.csv", failure["history"], failure["history"][0].keys())
        exp03.base.save_json(output / "summary.json", failure["summary"])
        rolling.unlink(missing_ok=True)
        print(f"{recipe} 已记录数值失败，失败步 {failure['summary']['failed_step']}。", flush=True)
        return

    seed_training(config)
    progress = checkpoint(rolling, signature) if rolling.is_file() else None
    if progress is not None:
        validate_state(progress["state_dict"], initial)
    model.load_state_dict(initial if progress is None else progress["state_dict"])
    model.requires_grad_(True).to(device)
    optimizer, visible, layers, freeze = _parameter_setup(model, inputs, recipe)
    parameters = dict(model.named_parameters())
    visible_parameters = [parameters[name] for name in sorted(visible)]
    reference = [inputs.task_parameters[name].to(device) for name in sorted(visible)]
    images, probabilities = inputs.images.to(device), inputs.probabilities.to(device)
    held = images[holdout], probabilities[holdout]
    step_completed = 0
    recovered = []
    unfreeze_record = None
    if progress is None:
        history = [{"step": 0, "lr": _learning_rate(recipe, 1), "visible_lr": 0.1 if augment else 0.0,
                    "train_loss": None, "distillation_loss": None, "bn_loss": None, "l2sp_loss": None,
                    "global_grad_norm_before_clip": None,
                    **measure(model, *held)}]
    else:
        step_completed = progress["step"]
        if (type(step_completed) is not int or not 0 <= step_completed <= STEPS
                or [row["step"] for row in progress["history"]] != list(range(0, step_completed + 1, SCORE_EVERY))):
            raise ValueError("断点步数与留出曲线不一致。")
        optimizer.load_state_dict(progress["optimizer"])
        history = progress["history"]
        recovered = [*progress["recovered_from_steps"], step_completed]
        unfreeze_record = progress.get("unfreeze_checkpoint")
        if recipe == "unfreeze_l2sp":
            if step_completed == UNFREEZE_AFTER:
                boundary = _unfreeze_checkpoint(progress["state_dict"], initial, inputs, visible)
                if unfreeze_record is not None and unfreeze_record != boundary:
                    raise ValueError("已有解冻校验记录与断点张量不一致。")
                unfreeze_record = boundary
            if step_completed >= UNFREEZE_AFTER or unfreeze_record is not None:
                _validate_unfreeze_record(unfreeze_record, inputs, visible)
        print(f"{recipe} 从第 {step_completed} 步恢复。", flush=True)

    joint = recipe == "joint_sgd"
    moments = None if joint else BatchNormMoments(layers)

    def save(path):
        payload = {"signature": signature, "step": step_completed, "history": history,
                   "freeze": freeze, "recovered_from_steps": recovered, "state_dict": model.state_dict()}
        if unfreeze_record is not None:
            payload["unfreeze_checkpoint"] = unfreeze_record
        if path == rolling:
            payload["optimizer"] = optimizer.state_dict()
        exp03.base.save_checkpoint(path, payload)

    try:
        for step in range(step_completed + 1, STEPS + 1):
            check_time()
            lr = _learning_rate(recipe, step)
            visible_lr = lr if joint else 0.0
            optimizer.param_groups[0]["lr"] = lr
            unfrozen = recipe == "unfreeze_l2sp" and step > UNFREEZE_AFTER
            if unfrozen:
                if not visible_parameters[0].requires_grad:
                    for parameter in visible_parameters:
                        parameter.requires_grad_(True)
                visible_lr = VISIBLE_LR
                optimizer.param_groups[1]["lr"] = visible_lr

            ids = batches[step - 1]
            x = images[ids]
            if augment is not None:
                x = augment(x, step - 1)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            distillation = centered_logp_mse(logits, probabilities[ids], eps=EPS)
            stat_loss = logits.new_zeros(()) if moments is None else moments.loss()
            penalty = logits.new_zeros(())
            if unfrozen:
                penalty = L2SP * sum((value - start).square().sum()
                                     for value, start in zip(visible_parameters, reference))
            loss = distillation + stat_loss + penalty
            if not torch.isfinite(loss):
                raise FloatingPointError(f"第 {step} 步的训练损失为非有限值。")
            loss.backward()
            grad_norm = None
            if clip_norm is not None:
                trainable = [parameter for parameter in parameters.values() if parameter.requires_grad]
                grad_norm = nn.utils.clip_grad_norm_(trainable, clip_norm).item()
                if not math.isfinite(grad_norm):
                    raise FloatingPointError(f"第 {step} 步的剪裁前梯度范数为非有限值。")
            optimizer.step()
            step_completed = step

            boundary_reached = recipe == "unfreeze_l2sp" and step == UNFREEZE_AFTER
            if boundary_reached:
                unfreeze_record = _unfreeze_checkpoint(model.state_dict(), initial, inputs, visible)
            if step % SCORE_EVERY == 0:
                if moments is not None:
                    moments.enabled = False
                metrics = measure(model, *held)
                if moments is not None:
                    moments.enabled = True
                history.append({"step": step, "lr": lr, "visible_lr": visible_lr,
                                "train_loss": loss.item(), "distillation_loss": distillation.item(),
                                "bn_loss": stat_loss.item(), "l2sp_loss": penalty.item(),
                                "global_grad_norm_before_clip": grad_norm, **metrics})
            if boundary_reached or step % SAVE_EVERY == 0:
                save(rolling)
            if step % 80 == 0:
                print(f"{recipe} {step}/{STEPS}，留出 MSE {metrics['mse']:.6f}。", flush=True)
    except BudgetExhausted:
        save(rolling)
        raise
    except FloatingPointError as error:
        state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
        finite = all(torch.isfinite(value).all() for value in state.values())
        diagnosis = {
            "status": "failed_nonfinite",
            "steps_completed": step_completed,
            "failed_step": step,
            "error": str(error),
            "has_finite_diagnostic_state": finite,
            "initialization": initialization,
            "initial": history[0],
            "last_holdout_score": history[-1],
            "freeze": freeze,
            "recovered_from_steps": recovered,
        }
        if finite:
            diagnosis["visible_l2_to_initial"] = _differences(state, initial, visible)
            diagnosis["visible_l2_to_a"] = _differences(state, inputs.task_parameters, visible)
        if unfreeze_record is not None:
            diagnosis["unfreeze_checkpoint"] = unfreeze_record
        exp03.base.save_checkpoint(failure_path, {
            "signature": signature, "summary": diagnosis, "history": history,
            "state_dict": state if finite else None,
        })
        exp03.write_table(output / "history.csv", history, history[0].keys())
        exp03.base.save_json(output / "summary.json", diagnosis)
        rolling.unlink(missing_ok=True)
        print(f"{recipe} 数值失败。{error}", file=sys.stderr, flush=True)
        return
    finally:
        if moments is not None:
            moments.close()

    save(last)
    _write_complete(output, checkpoint(last, signature), initial, inputs, visible)
    rolling.unlink(missing_ok=True)


def run_training(description, run, groups):
    """在共享本地 GPU 锁保护下运行指定种子的训练。"""
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--b-seed", type=int, choices=SEEDS, default=42)
    parser.add_argument("--group", choices=groups)
    parser.add_argument("--max-seconds", type=float, default=3600)
    args = parser.parse_args()
    if not math.isfinite(args.max_seconds) or not 0 < args.max_seconds <= 28800:
        parser.error("本次墙钟预算必须在 0 到 28800 秒之间。")

    def check_time():
        if time.monotonic() - started >= args.max_seconds:
            raise BudgetExhausted("达到本次墙钟预算。")

    try:
        CACHE.mkdir(parents=True, exist_ok=True)
        with (CACHE / "E0001.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print("已有运行任务持有 GPU 锁。", file=sys.stderr, flush=True)
                return 2
            run(args.b_seed, (args.group,) if args.group else groups, torch.device("cuda"), check_time)
    except (BudgetExhausted, KeyboardInterrupt) as error:
        print(f"运行中断。{error}", file=sys.stderr, flush=True)
        return 2
    finally:
        print(f"run_elapsed_seconds={time.monotonic() - started:.3f}", flush=True)
    return 0
