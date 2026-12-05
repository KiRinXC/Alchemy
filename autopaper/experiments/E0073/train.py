"""训练、续训和核验 E0073–E0075 的 B 固定步端点。"""

from __future__ import annotations

import argparse
import fcntl
import importlib
import inspect
import hashlib
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

import torch

from autopaper.experiments.E0001.method import scaled_soft_ce, soften_probabilities
from autopaper.experiments.E0071 import b as recipe
from autopaper.experiments.E0071.b_model import convolution_weights, set_activation
from autopaper.experiments.E0072 import b_model as previous
from autopaper.experiments.E0072.inputs import load_bundle as load_e0072_bundle
from autopaper.src.combination_training import CACHE, BudgetExhausted, exp03, seed_training, state_digest, validate_state
from autopaper.src.query_metrics import centered_logp_mse
from config import load_config
from randomness import torch_generator

CONDITIONS = {
    "E0073": {("old", "blackbox"), ("old", "top10"), ("new", "blackbox"), ("new", "bnfc")},
}
METHODS = ("joint_mse", "strong", "kd_t6")
SEEDS = (42, 1, 2)
ENDPOINTS = (1000, 2000, 4000)
TOTAL = 4000
TEMPERATURE = 6.0
SAVE_EVERY = 128
BATCH_SIZE = recipe.BATCH_SIZE
RESTART_AFTER = {"joint_mse": 800, "kd_t6": 800, "strong": 1000}


def experiment_dir(experiment):
    if experiment not in ("E0073", "E0074", "E0075"):
        raise ValueError(f"未知实验：{experiment}")
    return HERE.parent / experiment


def output_path(experiment, teacher, visibility, seed, method):
    return experiment_dir(experiment) / "results" / teacher / visibility / f"b_seed_{seed}" / method


def original_teacher(experiment, teacher):
    if experiment == "E0074":
        return {"E0": "old", "E5": "new"}.get(teacher)
    return teacher


def trajectory_alias(experiment, teacher, visibility):
    """只为训练配方完全一致的已指定条件返回跨实验来源。"""
    original = original_teacher(experiment, teacher)
    if experiment in ("E0074", "E0075") and (original, visibility) in CONDITIONS["E0073"]:
        return "E0073", original, visibility
    if experiment == "E0075" and (teacher, visibility) == ("old", "bnfc"):
        return "E0074", "E0", visibility
    return None


def previous_condition(experiment, teacher, visibility):
    original = original_teacher(experiment, teacher)
    if original in ("old", "new") and visibility in ("blackbox", "top10", "bnfc"):
        return original, visibility
    return None


def bundle_fingerprint(bundle):
    return (
        bundle["metadata"]["teacher_sha256"],
        state_digest(bundle["visible_state"]),
        state_digest({key: bundle[key] for key in ("images", "probabilities")}),
    )


def verify_alias(experiment, teacher, visibility, alias):
    actual = load_condition(experiment, teacher, visibility)
    inherited = load_condition(*alias)
    if bundle_fingerprint(actual) != bundle_fingerprint(inherited):
        raise ValueError(f"{experiment} {teacher}/{visibility} 与来源 {alias} 的发布不一致。")


def endpoint_path(experiment, teacher, visibility, seed, method, step):
    """返回固定端点路径，复用的强 B 1000 步端点仍位于原实验。"""
    if seed not in SEEDS or method not in METHODS or step not in ENDPOINTS:
        raise ValueError("B 端点种子、配方或步数无效。")
    alias = trajectory_alias(experiment, teacher, visibility)
    if alias is not None:
        return endpoint_path(*alias, seed, method, step)
    previous_pair = previous_condition(experiment, teacher, visibility)
    if previous_pair is not None and method == "strong" and step == 1000:
        inherited = previous.endpoint_path(*previous_pair, seed, "strong", 1000)
        if inherited.is_file():
            return inherited
    return output_path(experiment, teacher, visibility, seed, method) / "weights" / f"step_{step}.pth"


def source_endpoint(experiment, teacher, visibility, seed, method, bundle):
    pair = previous_condition(experiment, teacher, visibility)
    if pair is None or method == "kd_t6":
        return None
    step = RESTART_AFTER[method]
    path = previous.endpoint_path(*pair, seed, method, step)
    if not path.is_file():
        return None
    if experiment != "E0073":
        inherited = load_e0072_bundle(*pair)
        if bundle_fingerprint(bundle) != bundle_fingerprint(inherited):
            raise ValueError("当前发布不符合 E0072 前缀的教师、图片、软标签及可见状态。")
    return previous.load_endpoint(*pair, seed, method, step)


def load_condition(experiment, teacher, visibility):
    if experiment == "E0073":
        if (teacher, visibility) not in CONDITIONS[experiment]:
            raise ValueError(f"未知 E0073 条件：{teacher}/{visibility}")
        return load_e0072_bundle(teacher, visibility)
    inputs = importlib.import_module(f"autopaper.experiments.{experiment}.inputs")
    return inputs.load_bundle(teacher, visibility)


def batches_for(config, fit):
    """延长同一个生成器产生的序列，并逐步核对 E0072 的 1000 步前缀。"""
    generator = torch_generator(config)
    batches = []
    while len(batches) < TOTAL:
        order = fit[torch.randperm(len(fit), generator=generator)]
        batches.extend(order.split(BATCH_SIZE))
    reference = recipe.batches_for(config, fit)
    if len(reference) != 1000 or any(not torch.equal(a, b) for a, b in zip(batches[:1000], reference)):
        raise ValueError("扩展批序不符合 E0072 的完整前缀。")
    return batches[:TOTAL]


def batch_digest(batches):
    return state_digest({str(step): batch for step, batch in enumerate(batches, 1)})


def student_for(method, seed, visible):
    return previous.build_student("strong" if method == "strong" else "joint_mse", seed, visible)


def prepare(experiment, teacher, visibility, seed, method):
    bundle = load_condition(experiment, teacher, visibility)
    probabilities = bundle["probabilities"]
    if not (probabilities > 0).all():
        raise ValueError("统一留出指标要求发布概率严格为正。")
    config = load_config(seed=seed, b_ratio="0.01")
    fit, holdout = recipe.split_indices()
    batches = batches_for(config, fit)
    model = student_for(method, seed, bundle["visible_state"])
    metadata = bundle["metadata"]
    signature = {
        "format": "E007x_b_4000_v1", "experiment": experiment, "teacher": teacher, "visibility": visibility,
        "b_seed": seed, "method": method, "deterministic": config.deterministic, "max_step": TOTAL,
        "teacher_sha256": metadata["teacher_sha256"],
        "visible_sha256": state_digest(bundle["visible_state"]),
        "query_sha256": state_digest({key: bundle[key] for key in ("images", "probabilities")}),
        "split_sha256": state_digest({"fit": fit, "holdout": holdout}),
        "initial_state_sha256": state_digest(model.state_dict()),
        "batch_order_sha256": batch_digest(batches),
        "prefix_batch_order_sha256": batch_digest(batches[:1000]),
        "source_state_sha256": None,
        "recipe_sha256": hashlib.sha256("".join(inspect.getsource(function) for function in
            (batches_for, phase_for, rates_for, loss_for, scaled_soft_ce, soften_probabilities)
        ).encode()).hexdigest(),
        "reference_runner_sha256": exp03.base.digest(recipe.HERE / "b.py"),
        "reference_architecture_sha256": exp03.base.digest(recipe.HERE / "b_model.py"),
        "visibility_model_sha256": exp03.base.digest(previous.HERE / "b_model.py"),
    }
    source = source_endpoint(experiment, teacher, visibility, seed, method, bundle)
    if source is not None:
        _, source_saved = source
        old = source_saved["signature"]
        if (old["query_sha256"] != signature["query_sha256"]
                or old["initial_state_sha256"] != signature["initial_state_sha256"]
                or old["batch_order_sha256"] != batch_digest(batches[:source_saved["step"]])):
            raise ValueError("复用端点的发布、初值或批序不满足本轮协议。")
        signature["source_state_sha256"] = source_saved["state_sha256"]
    return config, bundle, fit, holdout, batches, model, signature, source


def read_saved(path, signature, model):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["signature"] != signature:
        raise ValueError(f"断点发布、初值、批序或配方指纹不符：{path}")
    state = saved["state_dict"]
    validate_state(state, model.state_dict())
    if state_digest(state) != saved["state_sha256"]:
        raise ValueError(f"断点张量摘要不符：{path}")
    step = saved["step"]
    if not 0 <= step <= TOTAL or [row["step"] for row in saved["history"]] != list(range(0, step + 1, recipe.SCORE_EVERY)):
        raise ValueError(f"断点曲线与步数不符：{path}")
    return saved


def load_endpoint(experiment, teacher, visibility, seed, method, step):
    """核验输入、初值、批序和权重摘要，返回 CPU eval 模型及端点。"""
    path = endpoint_path(experiment, teacher, visibility, seed, method, step)
    alias = trajectory_alias(experiment, teacher, visibility)
    if alias is not None:
        verify_alias(experiment, teacher, visibility, alias)
        return load_endpoint(*alias, seed, method, step)
    _, _, _, _, _, model, signature, source = prepare(experiment, teacher, visibility, seed, method)
    if source is not None and method == "strong" and step == 1000:
        return source
    saved = read_saved(path, signature, model)
    if saved["step"] != step or saved["history"][-1]["step"] != step:
        raise ValueError(f"B 固定端点步数不符：{path}")
    model.load_state_dict(saved["state_dict"], strict=True)
    set_activation(model, step)
    return model.eval(), saved


def phase_for(method, step):
    return "prefix" if step <= RESTART_AFTER[method] else "continuation"


def rates_for(method, step, optimizer):
    group = "strong" if method == "strong" else "joint"
    if phase_for(method, step) == "prefix":
        return recipe.update_optimizer(group, optimizer, step)
    restart = RESTART_AFTER[method]
    fraction = (step - restart - 1) / (TOTAL - restart - 1)
    factor = 0.1 + 0.9 * (1 + math.cos(math.pi * fraction)) / 2
    initial = {"conv": 1e-4, "bn_fc": 3e-4, "gate": 1e-3} if group == "strong" else {"all": 0.02}
    rates = {name: value * factor for name, value in initial.items()}
    for params in optimizer.param_groups:
        params["lr"] = rates[params["name"]]
    return rates


def loss_for(logits, probabilities, softened, indices):
    if softened is not None:
        return scaled_soft_ce(logits, softened[indices], TEMPERATURE)
    return centered_logp_mse(logits, probabilities[indices], eps=None)


def failed_path(experiment, teacher, visibility, seed, method):
    alias = trajectory_alias(experiment, teacher, visibility)
    if alias is not None:
        return failed_path(*alias, seed, method)
    return output_path(experiment, teacher, visibility, seed, method) / "weights" / "failed.pth"


def verify_frozen(state, initial):
    for name, value in initial.items():
        if not torch.equal(state[name].contiguous().view(torch.uint8), value.contiguous().view(torch.uint8)):
            raise ValueError(f"强 B 的冻结卷积发生变化：{name}")


def save_results(output, method, saved, through_step):
    history = saved["history"]
    exp03.write_table(output / "history.csv", history, history[0].keys())
    exp03.base.save_json(output / "summary.json", {
        "status": "complete" if saved["step"] >= through_step else "paused",
        "method": method, "target_step": through_step, "steps_completed": saved["step"], "final": history[-1],
        "state_sha256": saved["state_sha256"],
    })


def reuse_result(experiment, teacher, visibility, seed, method, through_step, output):
    args = (experiment, teacher, visibility, seed, method, through_step)
    path = endpoint_path(*args)
    if not path.is_file():
        failure_path = failed_path(*args[:-1])
        if not failure_path.is_file():
            raise FileNotFoundError(path)

        from autopaper.experiments.E0073.report import checked_failure

        source = args[:-1]
        while alias := trajectory_alias(*source[:3]):
            verify_alias(*source[:3], alias)
            source = (*alias, *source[3:])
        _, _, _, _, _, _, expected_signature, _ = prepare(*source)
        receipt = torch.load(failure_path, map_location="cpu", weights_only=True)
        if receipt["signature"] != expected_signature:
            raise ValueError(f"来源失败凭据的输入或训练签名不一致：{failure_path}")
        failure = checked_failure(args, path)
        output.mkdir(parents=True, exist_ok=True)
        exp03.base.save_json(output / "summary.json", {
            **failure, "method": method, "target_step": through_step,
            "failure_source": str(failure_path.relative_to(HERE.parents[2])),
        })
        print(f"第 {through_step} 步复用来源数值失败凭据：{failure_path}", flush=True)
        return

    _, saved = load_endpoint(*args)
    save_results(output, method, saved, through_step)
    print(f"复用第 {saved['step']} 步：{path}", flush=True)


def train(experiment, teacher, visibility, seed, method, through_step, device, check_time):
    output = output_path(experiment, teacher, visibility, seed, method)
    if trajectory_alias(experiment, teacher, visibility) is not None:
        reuse_result(experiment, teacher, visibility, seed, method, through_step, output)
        return
    config, bundle, fit, holdout, batches, model, signature, source = prepare(
        experiment, teacher, visibility, seed, method
    )
    strong = method == "strong"
    weights = output / "weights"
    weights.mkdir(parents=True, exist_ok=True)
    rolling = weights / "progress.pth"
    failed = failed_path(experiment, teacher, visibility, seed, method)
    if failed.is_file():
        raise FloatingPointError(f"本轨迹已有数值失败证据：{failed}")
    initial = previous.conv_snapshot(model) if strong else None
    candidates = [endpoint_path(experiment, teacher, visibility, seed, method, step) for step in ENDPOINTS
                  if not (source is not None and strong and step == 1000)]
    saved = source[1] if source is not None else None
    source = None
    for path in (*candidates, rolling):
        if path.is_file():
            candidate = read_saved(path, signature, model)
            if saved is None or candidate["step"] >= saved["step"]:
                saved = candidate
    completed = saved["step"] if saved is not None else 0
    if completed >= through_step:
        save_results(output, method, saved, through_step)
        if completed == TOTAL:
            rolling.unlink(missing_ok=True)
        print(f"已有第 {completed} 步。", flush=True)
        return
    check_time()
    seed_training(config)
    model.to(device)
    images = bundle["images"].to(device)
    probabilities = bundle["probabilities"].to(device)
    fit, holdout = fit.to(device), holdout.to(device)
    batches = [indices.to(device) for indices in batches[:through_step]]
    held = images[holdout], probabilities[holdout]
    softened = soften_probabilities(probabilities, TEMPERATURE) if method == "kd_t6" else None
    group = "strong" if strong else "joint"
    optimizer = recipe.make_optimizer(group, model)
    active_phase = phase_for(method, completed + 1)
    if saved is not None:
        model.load_state_dict(saved["state_dict"], strict=True)
        history = saved["history"]
        if saved.get("optimizer_phase") == active_phase:
            optimizer.load_state_dict(saved["optimizer"])
        print(f"从第 {completed} 步继续，本段配方 {active_phase}。", flush=True)
        del saved
    else:
        if strong:
            recipe.warm_start(model, images[fit], probabilities[fit])
        history = [recipe.history_row(0, rates_for(method, 1, optimizer), None, recipe.measure(model, *held))]
    conv = list(convolution_weights(model).values()) if strong else ()
    for weight in conv:
        weight.requires_grad_(completed >= recipe.FROZEN_STEPS)
    model.train()

    def persist(path):
        state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        payload = {"signature": signature, "step": completed, "state_dict": state,
                   "state_sha256": state_digest(state), "history": history,
                   "optimizer_phase": active_phase, "optimizer": optimizer.state_dict()}
        exp03.base.save_checkpoint(path, payload)
        return payload

    try:
        for step in range(completed + 1, through_step + 1):
            check_time()
            phase = phase_for(method, step)
            if phase != active_phase:
                optimizer = recipe.make_optimizer(group, model)
                active_phase = phase
            if strong and step == recipe.FROZEN_STEPS + 1:
                for weight in conv:
                    weight.requires_grad_(True)
            rates = rates_for(method, step, optimizer)
            set_activation(model, step)
            indices = batches[step - 1]
            optimizer.zero_grad(set_to_none=True)
            logits = model(images[indices])
            loss = loss_for(logits, probabilities, softened, indices)
            if not torch.isfinite(loss):
                raise FloatingPointError("训练损失非有限。")
            loss.backward()
            gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
            if not torch.isfinite(torch.stack(torch._foreach_norm(gradients, float("inf")))).all():
                raise FloatingPointError("训练梯度非有限。")
            optimizer.step()
            if step % recipe.SCORE_EVERY == 0:
                history.append(recipe.history_row(step, rates, loss.item(), recipe.measure(model, *held)))
            completed = step
            if strong and step == recipe.FROZEN_STEPS:
                verify_frozen({name: value.detach().cpu() for name, value in convolution_weights(model).items()}, initial)
            if step in ENDPOINTS:
                saved = persist(endpoint_path(experiment, teacher, visibility, seed, method, step))
                save_results(output, method, saved, through_step)
                print(f"{experiment} {teacher}/{visibility} seed {seed} {method} {step}，"
                      f"留出一致率 {history[-1]['holdout_teacher_top1_agreement']:.2%}。", flush=True)
                del saved
            elif step % SAVE_EVERY == 0:
                persist(rolling)
    except BudgetExhausted:
        save_results(output, method, persist(rolling), through_step)
        raise
    except FloatingPointError as error:
        state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        exp03.base.save_checkpoint(failed, {
            "signature": signature, "step": completed, "failed_step": step,
            "batch_indices": batches[step - 1].cpu(), "error": str(error),
            "history": history, "state_dict": state, "state_sha256": state_digest(state),
            "optimizer": optimizer.state_dict(), "optimizer_phase": active_phase,
        })
        raise
    if completed not in ENDPOINTS:
        save_results(output, method, persist(rolling), through_step)
    elif completed == TOTAL:
        rolling.unlink(missing_ok=True)


def main(experiment="E0073"):
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--visibility", required=True)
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
            train(experiment, args.teacher, args.visibility, args.b_seed, args.method, args.through_step,
                  torch.device("cuda"), check_time)
    except (BudgetExhausted, KeyboardInterrupt) as error:
        print(f"当前轨迹暂停。{error}", file=sys.stderr, flush=True)
        return 2
    finally:
        print(f"run_elapsed_seconds={time.monotonic() - started:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
