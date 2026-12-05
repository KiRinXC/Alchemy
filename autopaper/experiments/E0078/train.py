"""从头训练 E0078 的硬标签学生并保存固定步端点。"""

from __future__ import annotations

import argparse
import fcntl
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

import torch
from torch.nn import functional as F

from autopaper.experiments.E0071 import b as recipe
from autopaper.experiments.E0071.b_model import SignedBN, convolution_weights, set_activation
from autopaper.experiments.E0072.b_model import build_student, conv_snapshot
from autopaper.experiments.E0073 import train as schedule
from autopaper.experiments.E0078.inputs import load_bundle
from autopaper.src.combination_training import (
    CACHE, BudgetExhausted, exp03, seed_training, state_digest, validate_state,
)
from config import load_config

CONDITIONS = ("T-BB", "T-PUB", "O-BB", "O-PUB")
SEEDS = (42, 1, 2)
METHODS = ("joint_ce", "strong_ce_1x", "strong_ce_10x")
ENDPOINTS = (1000, 2000, 4000)
TOTAL = ENDPOINTS[-1]
SCORE_EVERY = 200
SAVE_EVERY = 128


def output_path(condition, seed, method):
    if condition not in CONDITIONS or seed not in SEEDS or method not in METHODS:
        raise ValueError("未知训练条件、种子或配方。")
    return HERE / "results" / condition / f"b_seed_{seed}" / method


def endpoint_path(condition, seed, method, step):
    if step not in ENDPOINTS:
        raise ValueError(f"无效的固定端点：{step}")
    return output_path(condition, seed, method) / "weights" / f"step_{step}.pth"


def failed_path(condition, seed, method):
    return output_path(condition, seed, method) / "weights" / "failed.pth"


def group_for(method):
    return "joint_mse" if method == "joint_ce" else "strong"


def rates_for(method, step, optimizer):
    rates = schedule.rates_for(group_for(method), step, optimizer)
    if method == "strong_ce_10x":
        rates = {name: rate * 10 for name, rate in rates.items()}
        for params in optimizer.param_groups:
            params["lr"] = rates[params["name"]]
    return rates


def prepare(condition, seed, method, bundle=None):
    output_path(condition, seed, method)
    if bundle is None:
        bundle = load_bundle(condition)
    images = bundle["images"]
    labels = bundle["teacher_class_ids"]
    fit, holdout = (torch.as_tensor(bundle[key]) for key in ("fit_positions", "holdout_positions"))
    if (images.shape[0] != 500 or labels.shape != (500,) or labels.dtype != torch.long
            or not ((labels >= 0) & (labels < 100)).all()):
        raise ValueError("硬标签发布应包含 500 张图及其 Long 类型类别编号。")
    if (fit.shape != (400,) or holdout.shape != (100,) or fit.dtype != torch.long or holdout.dtype != torch.long
            or not torch.equal(torch.cat((fit, holdout)).sort().values, torch.arange(500))):
        raise ValueError("拟合和留出位置必须无重叠地覆盖 500 张图。")

    config = load_config(seed=seed, b_ratio="0.01")
    batches = schedule.batches_for(config, fit)
    group = "joint_ce" if method == "joint_ce" else "strong"
    model = build_student(group, seed, bundle["visible_state"])
    signature = {
        "format": "E0078_hard_ce_v1",
        "condition": condition, "b_seed": seed, "method": method,
        "deterministic": config.deterministic,
        "teacher_sha256": bundle.get("metadata", {}).get("teacher_sha256"),
        "query_sha256": state_digest({"images": images, "teacher_class_ids": labels}),
        "split_sha256": state_digest({"fit": fit, "holdout": holdout}),
        "visible_sha256": state_digest(bundle["visible_state"]),
        "initial_state_sha256": state_digest(model.state_dict()),
        "batch_order_sha256": schedule.batch_digest(batches),
        "source_sha256": {
            name: exp03.base.digest(path)
            for name, path in {
                "runner": Path(__file__),
                "schedule": Path(schedule.__file__),
                "recipe": Path(recipe.__file__),
                "architecture": HERE.parent / "E0071/b_model.py",
                "visible_initialization": HERE.parent / "E0072/b_model.py",
            }.items()
        },
    }
    return config, images, labels, fit, holdout, batches, model, signature


@torch.no_grad()
def warm_start(model, fit_images, fit_labels):
    """仅用拟合图校准运行矩，再以中心化类别指示量拟合岭头。"""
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
    target = F.one_hot(fit_labels.cpu(), num_classes=model.last_linear.out_features).to(torch.float64)
    target -= target.mean(dim=1, keepdim=True)
    design = torch.cat((features.double(), torch.ones(len(features), 1, dtype=torch.float64)), dim=1)
    system = design.T @ design
    # 沿用残差平方和及原岭头的特征、截距正则项。
    system.diagonal()[:-1].add_(10)
    system.diagonal()[-1].add_(1e-6)
    coefficients = torch.linalg.solve(system, design.T @ target).to(features.dtype)
    if not torch.isfinite(coefficients).all():
        raise FloatingPointError("硬标签岭头包含非有限系数。")
    model.last_linear.weight.copy_(coefficients[:-1].T)
    model.last_linear.bias.copy_(coefficients[-1])


@torch.no_grad()
def measure(model, images, labels):
    was_training = model.training
    model.eval()
    try:
        logits = torch.cat([model(batch) for batch in images.split(recipe.BATCH_SIZE)])
        ce = F.cross_entropy(logits, labels).item()
        if not math.isfinite(ce):
            raise FloatingPointError("硬标签交叉熵非有限。")
        return ce, logits.argmax(1).eq(labels).sum().item(), logits
    finally:
        model.train(was_training)


def history_row(step, model, fit_data, holdout_data, rates, loss):
    fit_ce, fit_count, _ = measure(model, *fit_data)
    holdout_ce, holdout_count, holdout_logits = measure(model, *holdout_data)
    return {
        "step": step, "batch_ce": loss,
        "fit_ce": fit_ce, "fit_agreement_count": fit_count,
        "holdout_ce": holdout_ce, "holdout_agreement_count": holdout_count,
        **{f"lr_{name}": rate for name, rate in rates.items()},
    }, holdout_logits


def read_saved(path, signature, model, expected_step=None):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["signature"] != signature:
        raise ValueError(f"检查点的输入、初值、批序或配方指纹不一致：{path}")
    state = saved["state_dict"]
    validate_state(state, model.state_dict())
    if state_digest(state) != saved["state_sha256"]:
        raise ValueError(f"检查点张量摘要不一致：{path}")
    step = saved["step"]
    if (not 0 <= step <= TOTAL or (expected_step is not None and step != expected_step)
            or [row["step"] for row in saved["history"]] != list(range(0, step + 1, SCORE_EVERY))):
        raise ValueError(f"检查点步数或学习曲线不一致：{path}")
    if step < TOTAL and saved["optimizer_phase"] != schedule.phase_for(group_for(signature["method"]), max(1, step)):
        raise ValueError(f"检查点优化器阶段不一致：{path}")
    if step == TOTAL:
        logits = saved["holdout_logits"]
        if logits.shape != (100, 100) or logits.dtype != torch.float32 or not torch.isfinite(logits).all():
            raise ValueError(f"最终端点缺少有效的留出输出：{path}")
        if state_digest({"holdout_logits": logits}) != saved["holdout_logits_sha256"]:
            raise ValueError(f"最终端点的留出输出摘要不一致：{path}")
    return saved


def load_endpoint(condition, seed, method, step, bundle=None):
    """核验固定端点，返回 CPU 评估模型及带有硬标签计分的检查点。"""
    path = endpoint_path(condition, seed, method, step)
    *_, model, signature = prepare(condition, seed, method, bundle)
    saved = read_saved(path, signature, model, step)
    model.load_state_dict(saved["state_dict"], strict=True)
    set_activation(model, step)
    return model.eval(), saved


def save_results(output, saved, through_step):
    history = saved["history"]
    exp03.base.save_history(output / "history.csv", history)
    exp03.base.save_json(output / "summary.json", {
        "status": "complete" if saved["step"] >= through_step else "paused",
        "target_step": through_step, "steps_completed": saved["step"],
        "final": history[-1], "state_sha256": saved["state_sha256"],
    })


def save_failure(path, signature, history, completed, step, error):
    receipt = {
        "signature": signature, "history": history, "step": completed,
        "failed_step": step, "error": str(error),
    }
    exp03.base.save_checkpoint(path, receipt)
    exp03.base.save_json(path.parent.parent / "summary.json", {
        "status": "numerical_failure", "steps_completed": completed,
        "failed_step": step, "error": str(error), "final": history[-1] if history else None,
    })


def train(condition, seed, method, through_step, device, check_time):
    output = output_path(condition, seed, method)
    config, images, labels, fit, holdout, batches, model, signature = prepare(condition, seed, method)
    weights = output / "weights"
    weights.mkdir(parents=True, exist_ok=True)
    rolling = weights / "progress.pth"
    group = group_for(method)
    strong = group == "strong"
    initial = conv_snapshot(model) if strong else None
    saved = None
    # 固定端点全部校验，滚动断点只在更晚时接续。
    for step in reversed(ENDPOINTS):
        path = endpoint_path(condition, seed, method, step)
        if path.is_file():
            candidate = read_saved(path, signature, model, step)
            if saved is None:
                saved = candidate
            del candidate
        elif saved is not None:
            raise FileNotFoundError(path)
    if rolling.is_file():
        candidate = read_saved(rolling, signature, model)
        if saved is None or candidate["step"] > saved["step"]:
            saved = candidate
        del candidate
    completed = saved["step"] if saved is not None else 0
    if completed >= through_step:
        save_results(output, saved, through_step)
        if completed == TOTAL:
            rolling.unlink(missing_ok=True)
        print(f"已有第 {completed} 步。", flush=True)
        return

    failed = failed_path(condition, seed, method)
    if failed.is_file():
        receipt = torch.load(failed, map_location="cpu", weights_only=True)
        if receipt["signature"] != signature:
            raise ValueError(f"失败凭据与当前训练签名不一致：{failed}")
        save_failure(failed, signature, receipt["history"], receipt["step"], receipt["failed_step"], receipt["error"])
        raise FloatingPointError(f"本轨迹已有数值失败凭据：{failed}")

    check_time()
    seed_training(config)
    model.to(device)
    images, labels = images.to(device), labels.to(device)
    fit, holdout = fit.to(device), holdout.to(device)
    fit_data, holdout_data = (images[fit], labels[fit]), (images[holdout], labels[holdout])
    batches = [indices.to(device) for indices in batches[:through_step]]
    optimizer = recipe.make_optimizer("strong" if strong else "joint", model)
    active_phase = schedule.phase_for(group, max(1, completed))
    if saved is None:
        try:
            if strong:
                warm_start(model, *fit_data)
            row, _ = history_row(0, model, fit_data, holdout_data, rates_for(method, 1, optimizer), None)
            history = [row]
        except FloatingPointError as error:
            save_failure(failed, signature, [], 0, 0, error)
            raise
    else:
        model.load_state_dict(saved["state_dict"], strict=True)
        history = saved["history"]
        optimizer.load_state_dict(saved["optimizer"])
        del saved
        print(f"从第 {completed} 步继续。", flush=True)
    # 批序预先固定，此后的模型、损失和优化器不采样随机量。
    conv = list(convolution_weights(model).values()) if strong else ()
    for weight in conv:
        weight.requires_grad_(completed >= recipe.FROZEN_STEPS)
    model.train()

    def persist(path, holdout_logits=None):
        state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        payload = {
            "signature": signature, "step": completed, "state_dict": state,
            "state_sha256": state_digest(state), "history": history, "optimizer_phase": active_phase,
            "optimizer": optimizer.state_dict() if completed < TOTAL else None,
        }
        if holdout_logits is not None:
            logits = holdout_logits.detach().cpu()
            payload["holdout_logits"] = logits
            payload["holdout_logits_sha256"] = state_digest({"holdout_logits": logits})
        exp03.base.save_checkpoint(path, payload)
        return payload

    try:
        for step in range(completed + 1, through_step + 1):
            check_time()
            phase = schedule.phase_for(group, step)
            if phase != active_phase:
                optimizer = recipe.make_optimizer("strong" if strong else "joint", model)
                active_phase = phase
            if strong and step == recipe.FROZEN_STEPS + 1:
                for weight in conv:
                    weight.requires_grad_(True)
            rates = rates_for(method, step, optimizer)
            set_activation(model, step)
            indices = batches[step - 1]
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images[indices]), labels[indices])
            if not torch.isfinite(loss):
                raise FloatingPointError("训练交叉熵非有限。")
            loss.backward()
            gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
            if not torch.isfinite(torch.stack(torch._foreach_norm(gradients, float("inf")))).all():
                raise FloatingPointError("训练梯度非有限。")
            optimizer.step()
            if step % SCORE_EVERY == 0:
                row, holdout_logits = history_row(step, model, fit_data, holdout_data, rates, loss.item())
                history.append(row)
            completed = step
            if strong and step == recipe.FROZEN_STEPS:
                schedule.verify_frozen(conv_snapshot(model), initial)
            if step in ENDPOINTS:
                saved = persist(endpoint_path(condition, seed, method, step), holdout_logits if step == TOTAL else None)
                save_results(output, saved, through_step)
                rolling.unlink(missing_ok=True)
                print(f"{condition} seed {seed} {method} {step}，"
                      f"留出一致 {history[-1]['holdout_agreement_count']}/100。", flush=True)
                del saved
            elif step % SAVE_EVERY == 0:
                persist(rolling)
    except BudgetExhausted:
        save_results(output, persist(rolling), through_step)
        raise
    except FloatingPointError as error:
        save_failure(failed, signature, history, completed, step, error)
        raise
    if completed not in ENDPOINTS:
        save_results(output, persist(rolling), through_step)


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    parser.add_argument("--b-seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--through-step", type=int, default=TOTAL)
    parser.add_argument("--max-seconds", type=float, default=3600)
    args = parser.parse_args()
    if not 1 <= args.through_step <= TOTAL:
        parser.error(f"目标步数须为 1–{TOTAL}。")
    if not math.isfinite(args.max_seconds) or not 0 < args.max_seconds <= 28800:
        parser.error("单次墙钟预算需在 0 到 28800 秒之间。")

    def check_time():
        if time.monotonic() - started >= args.max_seconds:
            raise BudgetExhausted("本次墙钟预算已到。")

    try:
        CACHE.mkdir(parents=True, exist_ok=True)
        with (CACHE / "E0001.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print("已有运行持有 GPU 锁。", file=sys.stderr, flush=True)
                return 2
            torch.set_num_threads(4)
            check_time()
            train(args.condition, args.b_seed, args.method, args.through_step, torch.device("cuda"), check_time)
    except (BudgetExhausted, KeyboardInterrupt) as error:
        print(f"当前轨迹暂停。{error}", file=sys.stderr, flush=True)
        return 2
    finally:
        print(f"run_elapsed_seconds={time.monotonic() - started:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
