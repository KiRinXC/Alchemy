"""在 Exp-1C 原始 SGD 配方中训练 BN，仅锁定可见卷积。"""

import argparse
import fcntl
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

import torch
from torch import nn

from autopaper.src.combination_training import (
    CACHE, BudgetExhausted, checkpoint, exp03, seed_training, state_digest, validate_state,
)
from autopaper.src.inputs import HEAD
from autopaper.src.query_metrics import centered_logp_mse
from autopaper.src.query_study import EPS, STEPS, batches_for, convolution_names, measure, prepare_inputs, split_indices
from autopaper.src.query_training import SAVE_EVERY, SCORE_EVERY, WEIGHT_DECAY, _learning_rate

SOURCE = HERE.parent / "E0064/results/b_seed_42/sgd/weights/initial.pth"
INITIAL_SHA256 = "bca354438400daa179baf06f0e9a02203145dc40be482a7045832af0ac9a682e"
BN_FIELDS = ("running_mean", "running_var", "weight", "bias", "num_batches_tracked")
LOSS_FIELDS = ("train_loss", "distillation_loss", "bn_loss", "global_grad_norm")


class PublishedMoments:
    """用独立的发布统计副本计算可微 Pre-BN 统计损失。"""

    def __init__(self, layers, buffers, device):
        self.targets = {
            layer: tuple(buffers[f"{name}.{field}"].detach().to(device).clone()
                         for field in BN_FIELDS[:2])
            for name, layer in layers.items()
        }
        self.losses = []
        self.hooks = [layer.register_forward_pre_hook(self.record) for layer in layers.values()]

    def record(self, layer, args):
        if layer.training:
            target_mean, target_var = self.targets[layer]
            variance, mean = torch.var_mean(args[0], dim=(0, 2, 3), correction=0)
            self.losses.append((mean - target_mean).square().mean()
                               + (variance - target_var).square().mean())

    def loss(self):
        if len(self.losses) != len(self.hooks):
            raise ValueError("每步须用全部 20 层 BN 的统计量。")
        result = torch.stack(self.losses).mean()
        self.losses.clear()
        return result

    def close(self):
        for hook in self.hooks:
            hook.remove()
        self.losses.clear()


def scored(step):
    return step <= 4 or step == 481 or step % SCORE_EVERY == 0


def confirm_reference(model, config, inputs, batches, holdout, visible, layers, device):
    """校验 E0064 原始训练输入与当前对照逐项一致。"""
    source = torch.load(SOURCE, map_location="cpu", weights_only=True)
    initial = source["state_dict"]
    validate_state(initial, model.state_dict())
    original = source["signature"]
    expected = {
        "recipe": "sgd", "b_seed": config.seed, "deterministic": config.deterministic,
        "steps": STEPS, "eps": EPS, "weight_decay": WEIGHT_DECAY, "max_grad_norm": None, "view_sha256": None,
        "initial_sha256": state_digest(initial),
        "query_sha256": state_digest({"images": inputs.images, "probabilities": inputs.probabilities}),
        "holdout_sha256": state_digest({"holdout": holdout}),
        "batch_sha256": state_digest({str(step): batch for step, batch in enumerate(batches)}),
    }
    expected_initial = inputs.initial_state()
    if (expected["initial_sha256"] != INITIAL_SHA256
            or any(original[key] != value for key, value in expected.items())
            or any(not torch.equal(initial[name], expected_initial[name]) for name in initial.keys() - HEAD)):
        raise ValueError("E0064 初值、查询、划分或逐步批序与本次协议不符。")
    if len(layers) != 20 or any(not layer.affine or not layer.track_running_stats for layer in layers.values()):
        raise ValueError("预期 20 层 BN 均有仿射参数及运行统计量。")
    print(f"E0064 初值一致：{len(initial)} 个张量，SHA-256 {INITIAL_SHA256}。"
          f"查询、留出及 {len(batches)} 步批序一致；锁定 {len(visible)} 个卷积。", flush=True)
    signature = {
        **expected, "recipe": "bn_train", "device": str(device), "initialization": original["initialization"],
        "reference": str(SOURCE.relative_to(HERE.parents[2])), "momentum": 0.5,
        "trainer_sha256": exp03.base.digest(Path(__file__)),
    }
    return initial, signature


def state_diagnostics(state, initial, visible, layers, forwards):
    """核对冻结卷积及 BN 计数，并记录每层运行矩和仿射的位移。"""
    for name in sorted(visible):
        before = initial[name].reshape(-1).view(torch.uint8)
        after = state[name].reshape(-1).view(torch.uint8)
        if not torch.equal(before, after):
            raise ValueError(f"冻结卷积没有保持逐位一致：{name}")
    updates = {}
    for name in layers:
        row = {}
        for field in BN_FIELDS:
            key = f"{name}.{field}"
            if field == "num_batches_tracked":
                row["counter_delta"] = int(state[key] - initial[key])
                if row["counter_delta"] != forwards:
                    raise ValueError(f"{name} 的训练批计数增量与实际前向次数不一致。")
            else:
                value = float((state[key].double() - initial[key].double()).norm())
                row[f"{field}_l2_to_initial"] = value if math.isfinite(value) else None
        updates[name] = row
    return {"visible_bitwise_equal": len(visible), "bn_train_forwards": forwards, "bn_updates": updates}


def save_results(output, history, summary):
    exp03.write_table(output / "history.csv", history, history[0].keys())
    exp03.base.save_json(output / "summary.json", summary)


def train(output, config, model, inputs, batches, holdout, device, check_time):
    visible, _ = convolution_names(model, inputs)
    layers = {name: layer for name, layer in model.named_modules() if isinstance(layer, nn.BatchNorm2d)}
    initial, signature = confirm_reference(model, config, inputs, batches, holdout, visible, layers, device)
    weights = output / "weights"
    weights.mkdir(parents=True, exist_ok=True)
    start, rolling, last, failed = (weights / f"{name}.pth" for name in ("initial", "progress", "last", "failed"))
    if start.is_file():
        stored = checkpoint(start, signature)["state_dict"]
        validate_state(stored, initial)
        if state_digest(stored) != INITIAL_SHA256:
            raise ValueError("本实验已保存的初值与 E0064 不一致。")
    else:
        if any(path.exists() for path in (rolling, last, failed)):
            raise FileNotFoundError("已有训练权重缺少对应初值。")
        exp03.base.save_checkpoint(start, {"signature": signature, "state_dict": initial})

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
    seed_training(config)
    model.load_state_dict(initial if progress is None else progress["state_dict"])
    model.to(device).train()
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name not in visible)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if len(trainable) != 53 or not all(layer.training and layer.weight.requires_grad
                                        and layer.bias.requires_grad for layer in layers.values()):
        raise ValueError("可训练参数须覆盖 11 个卷积、分类头和全部 20 层 BN 的仿射。")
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
                   "initialization": signature["initialization"], "initial_sha256": INITIAL_SHA256,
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
            config, model, inputs = prepare_inputs(args.b_seed)
            fit, holdout = split_indices()
            output = HERE / "results" / f"b_seed_{args.b_seed}" / "bn_train"
            train(output, config, model, inputs, batches_for(config, fit), holdout,
                  torch.device("cuda"), check_time)
    except (BudgetExhausted, KeyboardInterrupt) as error:
        print(f"运行中断。{error}", file=sys.stderr, flush=True)
        return 2
    finally:
        print(f"run_elapsed_seconds={time.monotonic() - started:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
