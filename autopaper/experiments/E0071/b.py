"""用 E0071 的公开卷积和查询训练原生 Joint 及双符号 B。"""

import argparse
import fcntl
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

import torch

from autopaper.experiments.E0071.b_model import (
    ARCHITECTURES, SignedBN, build_student, convolution_weights, set_activation,
)
from autopaper.experiments.E0071.release import RELEASE as RELEASE_PATH, load_release, split_indices
from autopaper.src.combination_training import (
    CACHE, BudgetExhausted, checkpoint, exp03, seed_training, state_digest, validate_state,
)
from autopaper.src.query_metrics import centered_logp_mse, solve_fc_ridge
from config import load_config
from randomness import torch_generator

BATCH_SIZE = 64
JOINT_STEPS = 800
FROZEN_STEPS = 800
STRONG_STEPS = 1000
WEIGHT_DECAY = 5e-4
SCORE_EVERY = 8
SAVE_EVERY = 56


def batches_for(config, fit):
    order = torch_generator(config)
    batches = []
    while len(batches) < STRONG_STEPS:
        indices = fit[torch.randperm(len(fit), generator=order)]
        batches.extend(indices.split(BATCH_SIZE))
    return batches[:STRONG_STEPS]


def signature_for(group, config, bundle, batches, initial):
    return {
        "format_version": 1,
        "group": group,
        "architecture": ARCHITECTURES[group],
        "b_seed": config.seed,
        "deterministic": config.deterministic,
        "split_seed": 42,
        "fit_count": 400,
        "holdout_count": 100,
        "batch_size": BATCH_SIZE,
        "raw_centered_logp_mse": True,
        "release_sha256": exp03.base.digest(RELEASE_PATH),
        "initial_state_sha256": state_digest(initial),
        "release_conv_sha256": state_digest(bundle["conv_weights"]),
        "query_sha256": state_digest({key: bundle[key] for key in ("images", "probabilities")}),
        "batch_order_sha256": state_digest({str(step): batch for step, batch in enumerate(batches, 1)}),
        "runner_sha256": exp03.base.digest(Path(__file__)),
        "architecture_sha256": exp03.base.digest(HERE / "b_model.py"),
    }


@torch.no_grad()
def warm_start(model, fit_images, fit_probabilities):
    """以无标签训练图校准 BN，再用相同图的发布概率拟合分类头。"""
    norms = [layer for layer in model.modules() if isinstance(layer, SignedBN)]
    if len(norms) != 20:
        raise ValueError("预期 20 层双符号 BN。")
    model.train()
    for norm in norms:
        norm.reset_running_stats()
        norm.momentum = None
    for batch in fit_images.split(50):
        model.features(batch)
    for norm in norms:
        norm.momentum = 0.1
    model.eval()
    features = torch.cat([model.avgpool(model.features(batch)).flatten(1)
                          for batch in fit_images.split(50)]).cpu()
    # 概率已严格为正，双精度中最小的正数保留所有 float32 概率原值。
    weight, bias = solve_fc_ridge(features, fit_probabilities.cpu(), lam=10, eps=math.ulp(0.0))
    model.last_linear.weight.copy_(weight)
    model.last_linear.bias.copy_(bias)


def make_optimizer(group, model):
    if group == "joint":
        return torch.optim.SGD([{"params": model.parameters(), "name": "all"}],
                               lr=0.1, momentum=0.5, weight_decay=WEIGHT_DECAY)
    groups = {"conv": [], "bn_fc": [], "gate": []}
    conv_names = convolution_weights(model)
    for name, parameter in model.named_parameters():
        kind = "conv" if name in conv_names else "gate" if name.endswith(".gate") else "bn_fc"
        groups[kind].append(parameter)
    return torch.optim.AdamW(
        [{"params": params, "name": name} for name, params in groups.items()], weight_decay=WEIGHT_DECAY
    )


def update_optimizer(group, optimizer, step):
    rates = {"all": 0.1 if step <= 480 else 0.01}
    if group == "strong":
        if step <= FROZEN_STEPS:
            phase = (step - 1) / (FROZEN_STEPS - 1)
            start = {"conv": 0.0, "bn_fc": 0.003, "gate": 0.01}
        else:
            phase = (step - FROZEN_STEPS - 1) / (STRONG_STEPS - FROZEN_STEPS - 1)
            start = {"conv": 1e-4, "bn_fc": 0.0003, "gate": 0.001}
        factor = 0.1 + 0.9 * (1 + math.cos(math.pi * phase)) / 2
        rates = {name: rate * factor for name, rate in start.items()}
    for params in optimizer.param_groups:
        params["lr"] = rates[params["name"]]
    return rates


@torch.no_grad()
def measure(model, images, probabilities):
    was_training = model.training
    model.eval()
    try:
        logits = torch.cat([model(batch) for batch in images.split(BATCH_SIZE)])
        mse = centered_logp_mse(logits, probabilities, eps=None).item()
        agreement = logits.argmax(1).eq(probabilities.argmax(1)).sum().item() / len(images)
    finally:
        model.train(was_training)
    if not math.isfinite(mse):
        raise FloatingPointError("留出均方误差出现非有限值。")
    return {"holdout_centered_logp_mse": mse, "holdout_teacher_top1_agreement": agreement}


def convolution_displacement(state, released):
    distances = {}
    unchanged = 0
    for name, original in released.items():
        trained = state[name]
        before = original.contiguous().reshape(-1).view(torch.uint8)
        after = trained.contiguous().reshape(-1).view(torch.uint8)
        equal = torch.equal(before, after)
        unchanged += equal
        distances[name] = 0.0 if equal else (trained.double() - original.double()).norm().item()
    return {
        "bitwise_equal_count": unchanged,
        "l2": math.sqrt(sum(distance**2 for distance in distances.values())),
        "layer_l2": distances,
    }


def write_results(output, saved):
    history = saved["history"]
    exp03.write_table(output / "history.csv", history, history[0].keys())
    exp03.base.save_json(output / "summary.json", saved["summary"])


def read_saved(path, signature, model):
    saved = checkpoint(path, signature)
    state = saved["state_dict"]
    validate_state(state, model.state_dict())
    if saved["state_sha256"] != state_digest(state):
        raise ValueError(f"B 权重摘要不符：{path}")
    if [row["step"] for row in saved["history"]] != list(range(0, saved["step"] + 1, SCORE_EVERY)):
        raise ValueError(f"B 权重步数与曲线不符：{path}")
    return saved


def train(group, config, bundle, fit, holdout, batches, device, check_time):
    strong = group == "strong"
    total = STRONG_STEPS if strong else JOINT_STEPS
    output = HERE / "results" / f"b_seed_{config.seed}" / group
    weights = output / "weights"
    weights.mkdir(parents=True, exist_ok=True)
    rolling, last, frozen = (weights / f"{name}.pth" for name in ("progress", "last", "frozen"))
    released = bundle["conv_weights"]
    model = build_student(group, config.seed, released)
    signature = signature_for(group, config, bundle, batches[:total], model.state_dict())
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
    images = bundle["images"].to(device)
    probabilities = bundle["probabilities"].to(device)
    batches = [batch.to(device) for batch in batches[:total]]
    fit, holdout = fit.to(device), holdout.to(device)
    held = images[holdout], probabilities[holdout]
    optimizer = make_optimizer(group, model)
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
            displacement = convolution_displacement(state, released)
            if strong and completed == FROZEN_STEPS and displacement["bitwise_equal_count"] != 20:
                raise ValueError("冻结阶段修改了公开卷积。")
            summary = {"status": "complete", "steps_completed": completed, "initial": history[0],
                       "final": history[-1], "convolution_displacement_from_release": displacement}
            if strong and completed == STRONG_STEPS:
                frozen_saved = read_saved(frozen, signature, model)
                summary["frozen"] = frozen_saved["summary"]["final"]
                summary["convolution_displacement_from_frozen"] = convolution_displacement(
                    state, {name: frozen_saved["state_dict"][name] for name in released}
                )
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
            loss = centered_logp_mse(model(images[indices]), probabilities[indices], eps=None)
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


def history_row(step, rates, loss, metrics):
    return {"step": step, "lr_joint": rates.get("all"), "lr_conv": rates.get("conv"),
            "lr_bn_fc": rates.get("bn_fc"), "lr_gate": rates.get("gate"), "train_loss": loss, **metrics}


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b-seed", type=int, choices=(42, 1, 2), default=42)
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
            bundle = load_release()
            fit, holdout = split_indices()
            batches = batches_for(config, fit)
            for group in ("joint", "strong"):
                train(group, config, bundle, fit, holdout, batches, torch.device("cuda"), check_time)
    except (BudgetExhausted, KeyboardInterrupt) as error:
        print(f"B 运行中断。{error}", file=sys.stderr, flush=True)
        return 2
    finally:
        print(f"run_elapsed_seconds={time.monotonic() - started:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
