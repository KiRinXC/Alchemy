"""在 E0072 的指定可见条件下训练学生。"""

import argparse
import fcntl
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

import torch

from autopaper.experiments.E0071.b import (
    FROZEN_STEPS, JOINT_STEPS, SAVE_EVERY, SCORE_EVERY, STRONG_STEPS, batches_for,
    convolution_displacement, history_row, make_optimizer, measure, read_saved,
    split_indices, update_optimizer, warm_start, write_results,
)
from autopaper.experiments.E0071.b_model import convolution_weights, set_activation
from autopaper.experiments.E0072.b_model import (
    GROUPS, SEEDS, TEACHERS, VISIBILITIES, build_student, conv_snapshot, reused_endpoint, signature_for,
)
from autopaper.experiments.E0072.inputs import load_bundle
from autopaper.src.combination_training import CACHE, BudgetExhausted, exp03, seed_training, state_digest
from autopaper.src.query_metrics import centered_logp_mse
from config import load_config


def training_loss(group, logits, probabilities):
    """用同一份完整发布分布计算原始 MSE 或温度 1 交叉熵。"""
    if group == "joint_ce":
        return -(probabilities * logits.log_softmax(dim=1)).sum(dim=1).mean()
    return centered_logp_mse(logits, probabilities, eps=None)


def train(teacher, visibility, group, config, bundle, fit, holdout, batches, device, check_time):
    strong = group == "strong"
    total = STRONG_STEPS if strong else JOINT_STEPS
    output = HERE / "results" / teacher / visibility / f"b_seed_{config.seed}" / group
    weights = output / "weights"
    weights.mkdir(parents=True, exist_ok=True)
    rolling, last, frozen = (weights / f"{name}.pth" for name in ("progress", "last", "frozen"))
    visible = bundle["visible_state"]
    images, probabilities, metadata = (bundle[key] for key in ("images", "probabilities", "metadata"))
    model = build_student(group, config.seed, visible)
    initial = conv_snapshot(model)
    signature = signature_for(teacher, visibility, group, config, images,
                              probabilities, metadata, batches[:total], model)
    if last.is_file():
        saved = read_saved(last, signature, model)
        if saved["step"] != total or strong and not frozen.is_file():
            raise ValueError("末步检查点缺少固定步数的端点。")
        write_results(output, saved)
        rolling.unlink(missing_ok=True)
        print(f"B {group} 已完成 {total} 步。", flush=True)
        return

    recovery = rolling if rolling.is_file() else frozen if strong and frozen.is_file() else None
    saved = read_saved(recovery, signature, model) if recovery else None
    if strong and frozen.is_file() and (saved is None or saved["step"] < FROZEN_STEPS):
        saved = read_saved(frozen, signature, model)
    completed = 0 if saved is None else saved["step"]
    if not 0 <= completed <= total:
        raise ValueError("恢复步数超出训练范围。")
    if strong and completed >= FROZEN_STEPS and not frozen.is_file():
        raise ValueError("继续训练需要冻结端点检查点。")

    check_time()
    seed_training(config)
    model.to(device)
    images = images.to(device)
    probabilities = probabilities.to(device)
    batches = [batch.to(device) for batch in batches[:total]]
    fit, holdout = fit.to(device), holdout.to(device)
    held = images[holdout], probabilities[holdout]
    optimizer = make_optimizer("strong" if strong else "joint", model)
    if saved is not None:
        model.load_state_dict(saved["state_dict"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        history = saved["history"]
        del saved
        print(f"B {group} 从第 {completed} 步恢复。", flush=True)
    else:
        if strong:
            warm_start(model, images[fit], probabilities[fit])
        rates = update_optimizer(group, optimizer, 1)
        history = [history_row(0, rates, None, measure(model, *held))]
    model.train()
    conv_parameters = list(convolution_weights(model).values())
    if strong and completed < FROZEN_STEPS:
        for parameter in conv_parameters:
            parameter.requires_grad_(False)

    def save(path, endpoint=False):
        state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
        payload = {"signature": signature, "step": completed, "state_dict": state,
                   "state_sha256": state_digest(state), "history": history}
        if path != last:
            payload["optimizer"] = optimizer.state_dict()
        if endpoint:
            displacement = convolution_displacement(state, initial)
            if strong and completed == FROZEN_STEPS and displacement["bitwise_equal_count"] != 20:
                raise ValueError("冻结阶段修改了初始卷积。")
            summary = {"status": "complete", "steps_completed": completed, "initial": history[0],
                       "final": history[-1], "convolution_displacement_from_initial": displacement}
            if strong and completed == STRONG_STEPS:
                frozen_saved = read_saved(frozen, signature, model)
                summary["frozen"] = frozen_saved["summary"]["final"]
                displacement_from_frozen = convolution_displacement(
                    state, {name: frozen_saved["state_dict"][name] for name in initial}
                )
                if displacement_from_frozen["bitwise_equal_count"]:
                    raise ValueError("解冻阶段存在未更新的卷积。")
                summary["convolution_displacement_from_frozen"] = displacement_from_frozen
            payload["summary"] = summary
        exp03.base.save_checkpoint(path, payload)
        return payload

    try:
        for step in range(completed + 1, total + 1):
            check_time()
            if strong and step == FROZEN_STEPS + 1:
                for parameter in conv_parameters:
                    parameter.requires_grad_(True)
            rates = update_optimizer(group, optimizer, step)
            set_activation(model, step)
            indices = batches[step - 1]
            optimizer.zero_grad(set_to_none=True)
            loss = training_loss(group, model(images[indices]), probabilities[indices])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"B {group} 第 {step} 步损失非有限。")
            loss.backward()
            gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
            if not torch.isfinite(torch.stack(torch._foreach_norm(gradients, float("inf")))).all():
                raise FloatingPointError(f"B {group} 第 {step} 步梯度非有限。")
            optimizer.step()
            completed = step
            if step % SCORE_EVERY == 0:
                history.append(history_row(step, rates, loss.item(), measure(model, *held)))
                if step % 80 == 0 or step == total:
                    metrics = history[-1]
                    print(f"B {group} {step}/{total}，留出 MSE "
                          f"{metrics['holdout_centered_logp_mse']:.6g}，一致率 "
                          f"{metrics['holdout_teacher_top1_agreement']:.2%}。", flush=True)
            if strong and step == FROZEN_STEPS:
                save(frozen, endpoint=True)
            if step % SAVE_EVERY == 0:
                save(rolling)
    except BudgetExhausted:
        save(rolling)
        raise

    saved = save(last, endpoint=True)
    write_results(output, saved)
    rolling.unlink(missing_ok=True)


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", choices=TEACHERS, required=True)
    parser.add_argument("--visibility", choices=VISIBILITIES, required=True)
    parser.add_argument("--b-seed", type=int, choices=SEEDS, default=42)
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
            check_time()
            torch.set_num_threads(4)
            config = load_config(seed=args.b_seed, b_ratio="0.01")
            bundle = load_bundle(args.teacher, args.visibility)
            if not (bundle["probabilities"] > 0).all():
                raise ValueError("原始 log 概率 MSE 要求本条件发布概率严格为正。")
            fit, holdout = split_indices()
            batches = batches_for(config, fit)
            for group in GROUPS:
                if not reused_endpoint(args.teacher, args.visibility, group):
                    train(args.teacher, args.visibility, group, config, bundle,
                          fit, holdout, batches, torch.device("cuda"), check_time)
    except (BudgetExhausted, KeyboardInterrupt) as error:
        print(f"B 运行中断。{error}", file=sys.stderr, flush=True)
        return 2
    finally:
        print(f"run_elapsed_seconds={time.monotonic() - started:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
