"""以 Top-10 发布包重建混合初值，锁定可见卷积并训练 BN。"""

import argparse
import fcntl
import math
import sys
import time
from importlib import import_module
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parents[2]))

import torch
from torch import nn

from autopaper.src.combination_training import (
    AUTOPAPER, CACHE, ROOT, BudgetExhausted, checkpoint, exp03, seed_training, state_digest, validate_state,
)
from autopaper.src.inputs import HEAD, load_inputs
from autopaper.src.query_metrics import centered_logp_mse, solve_fc_ridge
from autopaper.src.query_study import BATCH_SIZE, EPS, STEPS, batches_for, measure, split_indices
from autopaper.src.query_training import SAVE_EVERY, WEIGHT_DECAY, _learning_rate
from config import load_config

reference_run = import_module("autopaper.experiments.E0068.run")
PublishedMoments = reference_run.PublishedMoments
scored = reference_run.scored
state_diagnostics = reference_run.state_diagnostics
save_results = reference_run.save_results
LOSS_FIELDS = reference_run.LOSS_FIELDS
REFERENCE = HERE.parent / "E0068/results/b_seed_42/bn_train/weights/initial.pth"
REFERENCE_INITIAL_SHA256 = reference_run.INITIAL_SHA256
ADDED = {"layer3.0.conv2.weight", "layer4.0.conv1.weight"}
RIDGE = 10.0


def prepare_top10(b_seed):
    """只加载独立公共模型与 Top-10 发布数据。"""
    config = load_config(seed=b_seed, b_ratio="0.01")
    seed_training(config)
    settings = exp03.read_settings(ROOT / "exp/03_topk/config.toml")
    torch.set_num_threads(settings["cpu_threads"])
    model = exp03.build_public(settings, config)
    inputs = load_inputs(AUTOPAPER / f"inputs/top10_b_seed_{b_seed}.pth", model, b_seed=b_seed, top_k=10)
    if any(not torch.equal(inputs.public_state[name], value) for name, value in model.state_dict().items()):
        raise ValueError("发布包公共张量与同种子公共模型不一致。")
    return config, model, inputs


def partition(model, inputs):
    """核对 20 层 BN 和卷积分区，明确训练参数集合。"""
    conv = {f"{name}.weight" for name, layer in model.named_modules() if isinstance(layer, nn.Conv2d)}
    visible = conv & inputs.task_parameters.keys()
    unknown = conv & set(inputs.protected)
    if (len(visible), len(unknown)) != (11, 9) or visible | unknown != conv or not ADDED <= visible:
        raise ValueError("Top-10 卷积分区须覆盖 11 个可见卷积与 9 个未知卷积。")
    layers = {name: layer for name, layer in model.named_modules() if isinstance(layer, nn.BatchNorm2d)}
    if len(layers) != 20 or any(not layer.affine or not layer.track_running_stats for layer in layers.values()):
        raise ValueError("20 层 BN 均须包含仿射参数及运行统计量。")
    affine = {f"{name}.{field}" for name in layers for field in ("weight", "bias")}
    trainable = unknown | affine | HEAD
    if dict(model.named_parameters()).keys() != visible | trainable:
        raise ValueError("模型参数集合与 Top-10 训练分区不符。")
    return visible, unknown, layers, trainable


def confirm_reference(model, config, inputs, batches, holdout):
    """核对 E0068 的查询、逐步批序、留出及共享初态张量。"""
    source = torch.load(REFERENCE, map_location="cpu", weights_only=True)
    initial = source["state_dict"]
    validate_state(initial, model.state_dict())
    expected = {
        "b_seed": config.seed, "deterministic": config.deterministic,
        "steps": STEPS, "eps": EPS, "momentum": 0.5, "weight_decay": WEIGHT_DECAY,
        "max_grad_norm": None, "view_sha256": None,
        "query_sha256": state_digest({"images": inputs.images, "probabilities": inputs.probabilities}),
        "holdout_sha256": state_digest({"holdout": holdout}),
        "batch_sha256": state_digest({str(step): batch for step, batch in enumerate(batches)}),
    }
    original = source["signature"]
    hybrid = inputs.initial_state()
    changed = {name for name, value in initial.items() if name not in HEAD and not torch.equal(value, hybrid[name])}
    if (state_digest(initial) != REFERENCE_INITIAL_SHA256
            or original["initial_sha256"] != REFERENCE_INITIAL_SHA256
            or original["initialization"]["ridge"]["lambda"] != RIDGE
            or any(original[key] != value for key, value in expected.items())
            or changed != ADDED):
        raise ValueError("E0068 对照的共享设置或 Top-10 新增卷积与预期不符。")
    print(f"已核对 E0068 的查询、留出及 {len(batches)} 步批序；混合初值的主干仅替换新增的 2 个可见卷积。",
          flush=True)
    return {**expected, "path": str(REFERENCE.relative_to(ROOT)), "top12_initial_sha256": REFERENCE_INITIAL_SHA256}


def validate_initial(initial, model, inputs):
    """验证混合初值的所有非分类头张量均维持发布来源。"""
    validate_state(initial, model.state_dict())
    hybrid = inputs.initial_state()
    if any(not torch.equal(initial[name], hybrid[name]) for name in hybrid.keys() - HEAD):
        raise ValueError("混合初值的非分类头张量偏离发布来源。")


@torch.no_grad()
def make_initial(model, inputs, fit, holdout, device):
    """用 400 张拟合图的原生池化特征拟合固定岭读出。"""
    model.load_state_dict(inputs.initial_state())
    model.to(device).eval()
    features = torch.cat([
        model.avgpool(model.features(batch.to(device))).flatten(1)
        for batch in inputs.images[fit].split(BATCH_SIZE)
    ])
    if features.shape != (len(fit), 512):
        raise ValueError("拟合集的原生池化特征须为 512 维。")
    weight, bias = solve_fc_ridge(features, inputs.probabilities[fit].to(device), lam=RIDGE, eps=EPS)
    model.last_linear.weight.copy_(weight)
    model.last_linear.bias.copy_(bias)
    metrics = measure(model, inputs.images[holdout], inputs.probabilities[holdout])
    initial = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    validate_initial(initial, model, inputs)
    return initial, {"source": "visible_a_bn_a_unknown_public_ridge_fc", "ridge": {"lambda": RIDGE, **metrics}}


def train(output, config, model, inputs, fit, batches, holdout, device, check_time):
    visible, unknown, layers, trainable_names = partition(model, inputs)
    reference = confirm_reference(model, config, inputs, batches, holdout)
    signature = {
        **reference, "recipe": "bn_train", "top_k": 10, "device": str(device),
        "momentum": 0.5, "ridge_lambda": RIDGE, "fit_count": len(fit),
        "fit_sha256": state_digest({"fit": fit}), "holdout_count": len(holdout),
        "published_initial_sha256": state_digest(inputs.initial_state()),
        "visible_convolutions": sorted(visible), "unknown_convolutions": sorted(unknown),
        "trainable_tensor_count": len(trainable_names), "bn_layers": len(layers),
        "trainer_sha256": exp03.base.digest(Path(__file__)),
    }
    weights = output / "weights"
    weights.mkdir(parents=True, exist_ok=True)
    start, rolling, last, failed = (weights / f"{name}.pth" for name in ("initial", "progress", "last", "failed"))
    if start.is_file():
        stored = torch.load(start, map_location="cpu", weights_only=True)
        initial = stored["state_dict"]
        signature.update(initial_sha256=state_digest(initial), initialization=stored["signature"]["initialization"])
        if stored["signature"] != signature:
            raise ValueError("已有初值的签名与当前配置不符。")
        validate_initial(initial, model, inputs)
    else:
        if any(path.exists() for path in (rolling, last, failed)):
            raise FileNotFoundError("已有训练权重缺少对应初值。")
        check_time()
        initial, initialization = make_initial(model, inputs, fit, holdout, device)
        signature.update(initial_sha256=state_digest(initial), initialization=initialization)
        exp03.base.save_checkpoint(start, {"signature": signature, "state_dict": initial})
    if signature["initial_sha256"] == REFERENCE_INITIAL_SHA256:
        raise ValueError("Top-10 初值不得等于 Top-12 初值。")

    if last.is_file() or failed.is_file():
        terminal = checkpoint(last if last.is_file() else failed, signature)
        summary = terminal["summary"]
        if last.is_file():
            if terminal["step"] != STEPS or terminal["history"][-1]["step"] != STEPS:
                raise ValueError("末步权重缺少第 800 步记录。")
            validate_state(terminal["state_dict"], initial)
            state_diagnostics(terminal["state_dict"], initial, visible, layers, STEPS)
        save_results(output, terminal["history"], summary)
        rolling.unlink(missing_ok=True)
        print(f"已有终态：{summary['status']}，已完成 {terminal['step']} 步。", flush=True)
        return

    progress = checkpoint(rolling, signature) if rolling.is_file() else None
    completed = 0 if progress is None else progress["step"]
    history = [] if progress is None else progress["history"]
    recovered = [] if progress is None else [*progress["recovered_from_steps"], completed]
    if progress is not None:
        if (type(completed) is not int or not 0 <= completed < STEPS
                or [row["step"] for row in history] != [step for step in range(completed + 1) if scored(step)]):
            raise ValueError("断点步数与留出曲线不一致。")
        validate_state(progress["state_dict"], initial)
        state_diagnostics(progress["state_dict"], initial, visible, layers, completed)
        print(f"从第 {completed} 步恢复。", flush=True)

    check_time()
    model.load_state_dict(initial if progress is None else progress["state_dict"])
    model.to(device).train()
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name not in visible)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if {name for name, parameter in model.named_parameters() if parameter.requires_grad} != trainable_names:
        raise ValueError("可训练张量必须恰为 9 个未知卷积、40 个 BN 仿射参数和分类头。")
    optimizer = torch.optim.SGD(trainable, lr=0.1, momentum=0.5, weight_decay=WEIGHT_DECAY)
    if progress is not None:
        optimizer.load_state_dict(progress["optimizer"])
        del progress
    images, probabilities = inputs.images.to(device), inputs.probabilities.to(device)
    held = images[holdout], probabilities[holdout]
    if not history:
        history.append({"step": 0, "lr": 0.1, **dict.fromkeys(LOSS_FIELDS), **measure(model, *held)})

    def payload(state):
        return {"signature": signature, "step": completed, "state_dict": state,
                "history": history, "recovered_from_steps": recovered}

    def save_progress():
        exp03.base.save_checkpoint(rolling, {
            **payload(model.state_dict()), "optimizer": optimizer.state_dict(),
        })

    def finish(path, status, state, **details):
        summary = {"status": status, "steps_completed": completed,
                   "initial": history[0], "final": history[-1],
                   "initialization": signature["initialization"], "initial_sha256": signature["initial_sha256"],
                   "top_k": 10, "visible_convolutions": sorted(visible),
                   "unknown_convolutions": sorted(unknown), "trainable_tensor_count": len(trainable_names),
                   "bn_layers": len(layers), "reference": reference,
                   "recovered_from_steps": recovered, **details}
        exp03.base.save_checkpoint(path, {**payload(state), "summary": summary})
        save_results(output, history, summary)
        rolling.unlink(missing_ok=True)

    moments = PublishedMoments(layers, inputs.task_buffers, device)
    forwards = completed
    try:
        for step in range(completed + 1, STEPS + 1):
            check_time()
            lr = _learning_rate("sgd", step)
            optimizer.param_groups[0]["lr"] = lr
            ids = batches[step - 1]
            optimizer.zero_grad(set_to_none=True)
            logits = model(images[ids])
            forwards += 1
            distillation = centered_logp_mse(logits, probabilities[ids], eps=EPS)
            bn_loss = moments.loss()
            loss = distillation + bn_loss
            if not torch.isfinite(loss):
                raise FloatingPointError("训练损失为非有限值。")
            loss.backward()
            gradients = [parameter.grad for parameter in trainable]
            if not torch.isfinite(torch.stack(torch._foreach_norm(gradients, float("inf")))).all():
                raise FloatingPointError("梯度为非有限值。")
            optimizer.step()
            completed = step
            if scored(step):
                diag_norm = torch.stack([torch.linalg.vector_norm(g, dtype=torch.float64)
                                         for g in gradients]).norm().item()
                metrics = measure(model, *held)
                history.append({"step": step, "lr": lr, "train_loss": loss.item(),
                                "distillation_loss": distillation.item(), "bn_loss": bn_loss.item(),
                                "global_grad_norm": diag_norm, **metrics})
                if step <= 4 or step == 481 or step % 80 == 0:
                    print(f"bn_train {step}/{STEPS}，损失 {loss.item():.6g}，"
                          f"梯度范数 {diag_norm:.6g}，留出 MSE {metrics['mse']:.6g}。", flush=True)
            if step % SAVE_EVERY == 0:
                save_progress()
    except BudgetExhausted:
        save_progress()
        raise
    except FloatingPointError as error:
        state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
        diagnostics = state_diagnostics(state, initial, visible, layers, forwards)
        finite = all(torch.isfinite(value).all() for value in state.values())
        finish(failed, "failed_nonfinite", state if finite else None, failed_step=step, error=str(error),
               has_finite_diagnostic_state=finite, **diagnostics)
        print(f"bn_train 第 {step} 步失败。{error}", file=sys.stderr, flush=True)
        return
    finally:
        moments.close()

    state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    validate_state(state, initial)
    finish(last, "complete", state, **state_diagnostics(state, initial, visible, layers, STEPS))


def main():
    """使用共享 GPU 排他锁，按墙钟预算运行单一种子。"""
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b-seed", type=int, choices=(42,), default=42)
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
            config, model, inputs = prepare_top10(args.b_seed)
            fit, holdout = split_indices()
            output = HERE / "results" / f"b_seed_{args.b_seed}" / "bn_train"
            train(output, config, model, inputs, fit, batches_for(config, fit), holdout,
                  torch.device("cuda"), check_time)
    except (BudgetExhausted, KeyboardInterrupt) as error:
        print(f"运行中断。{error}", file=sys.stderr, flush=True)
        return 2
    finally:
        print(f"run_elapsed_seconds={time.monotonic() - started:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
