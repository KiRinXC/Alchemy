"""可信分析者诊断，比较固定 A/H/P 特征上的原生线性读出。"""

from __future__ import annotations

import argparse
import copy
import fcntl
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
AUTOPAPER = HERE.parents[1]
ROOT = AUTOPAPER.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))

import torch
from torch import Tensor

from autopaper.experiments.E0001.run import CACHE, BudgetExhausted, exp03, seed_training
from autopaper.src.inputs import TOP_K, load_inputs
from autopaper.src.prepare_inputs import A_SEED, QUERY_RATIO, prepare
from config import load_config

B_SEED = 42
BATCH_SIZE = 64
RIDGE_LAMBDA = 1e-3


def fit_ridge(features: Tensor, probabilities: Tensor) -> tuple[Tensor, Tensor, dict]:
    """仅使用查询特征与概率，以 CPU 双精度求解带自由截距的岭回归。"""
    z = features.to(device="cpu", dtype=torch.float64)
    q = probabilities.to(device="cpu", dtype=torch.float64)
    if z.ndim != 2 or q.ndim != 2 or len(z) != len(q) or not len(z):
        raise ValueError("查询特征与概率的行数必须相同且非空。")
    if not torch.isfinite(z).all() or not torch.isfinite(q).all() or (q <= 0).any():
        raise ValueError("查询特征必须有限，概率必须有限且为正。")

    log_q = q.log()
    y = log_q - log_q.mean(dim=1, keepdim=True)
    z_mean, y_mean = z.mean(dim=0), y.mean(dim=0)
    z_centered, y_centered = z - z_mean, y - y_mean
    gram = z_centered @ z_centered.T
    gram.diagonal().add_(len(z) * RIDGE_LAMBDA)
    coefficient = z_centered.T @ torch.linalg.solve(gram, y_centered)
    bias = y_mean - z_mean @ coefficient

    logits = z @ coefficient + bias
    error = logits - y
    slope_residual = z.T @ error / len(z) + RIDGE_LAMBDA * coefficient
    bias_residual = error.mean(dim=0)
    metrics = {
        "query_logit_mse": error.square().mean().item(),
        "query_soft_ce": -(q * logits.log_softmax(dim=1)).sum(dim=1).mean().item(),
        "query_teacher_argmax_agreement_pct": 100 * logits.argmax(dim=1).eq(q.argmax(dim=1)).double().mean().item(),
        "head_weight_norm": coefficient.norm().item(),
        "head_bias_norm": bias.norm().item(),
        "normal_equation_residual": (slope_residual.square().sum() + bias_residual.square().sum()).sqrt().item(),
    }
    if not all(math.isfinite(value) for value in metrics.values()):
        raise FloatingPointError("读出求解得到非有限指标。")
    return coefficient, bias, metrics


def load_sources(settings: dict, b_config):
    """核对缓存来源和发布包的全部张量，再构造可信侧三种原生状态。"""
    rebuilt = prepare(b_config.seed)
    template = exp03.build_public(settings, b_config)
    bundle = AUTOPAPER / "inputs" / f"top{TOP_K}_b_seed_{b_config.seed}.pth"
    inputs = load_inputs(bundle, template, b_seed=b_config.seed)
    if inputs.protected != rebuilt["protected"] or any(
        not torch.equal(getattr(inputs, name), rebuilt[name]) for name in ("images", "probabilities")
    ):
        raise ValueError("发布包的保护集合或查询与本机来源不一致。")
    for section in ("public_state", "task_parameters", "task_buffers"):
        saved, expected = getattr(inputs, section), rebuilt[section]
        if saved.keys() != expected.keys() or any(not torch.equal(value, expected[name]) for name, value in saved.items()):
            raise ValueError(f"发布包的状态与本机来源不一致：{section}")

    victim, _ = exp03.load_victim(settings, load_config(seed=A_SEED))
    mixed = copy.deepcopy(template)
    mixed.load_state_dict(inputs.initial_state(), strict=True)
    template.load_state_dict(inputs.with_public_sources().initial_state(), strict=True)
    sources = {"A": victim, "H": mixed, "P": template}
    for model in sources.values():
        model.eval().requires_grad_(False)
    return sources, inputs


def pooled_features(model, images: Tensor) -> Tensor:
    return torch.flatten(model.avgpool(model.features(images)), 1)


@torch.inference_mode()
def query_features(model, images: Tensor, device, check_time) -> Tensor:
    """按原生评估模式提取查询特征，始终绕过原分类头。"""
    model.eval()
    parts = []
    for batch in images.split(BATCH_SIZE):
        check_time()
        parts.append(pooled_features(model, batch.to(device)).cpu())
    features = torch.cat(parts)
    if features.shape != (len(images), 512) or features.dtype != torch.float32:
        raise ValueError("原生查询特征的维度或精度不符。")
    return features


@torch.inference_mode()
def evaluate_readout(model, coefficient: Tensor, bias: Tensor, evaluation: tuple, check_time) -> float:
    """只汇总测试正确数，每批以 CPU 双精度执行线性读出。"""
    model.eval()
    images, labels = evaluation
    correct = 0
    for start in range(0, len(labels), BATCH_SIZE):
        check_time()
        batch = slice(start, start + BATCH_SIZE)
        features = pooled_features(model, images[batch]).to(device="cpu", dtype=torch.float64)
        logits = features @ coefficient + bias
        if not torch.isfinite(logits).all():
            raise FloatingPointError("测试读出包含非有限值。")
        correct += logits.argmax(dim=1).eq(labels[batch].cpu()).sum().item()
    return 100 * correct / len(labels)


def diagnose(settings: dict, b_config, device, check_time, status: dict) -> dict:
    status["stage"] = "source_verification"
    sources, inputs = load_sources(settings, b_config)
    check_time()
    seed_training(b_config)
    fitted, metrics = {}, {}
    for name, model in sources.items():
        status["stage"] = f"query_fit_{name}"
        started = time.monotonic()
        model.to(device)
        features = query_features(model, inputs.images, device, check_time)
        coefficient, bias, group = fit_ridge(features, inputs.probabilities)
        fitted[name] = coefficient, bias
        metrics[name] = {**group, "fit_seconds": time.monotonic() - started}
        check_time()

    status["stage"] = "test_load"
    evaluation = exp03.load_evaluation(settings, device)
    status["stage"] = "full_a_reference"
    check_time()
    full_a = exp03.evaluate(sources["A"], *evaluation, BATCH_SIZE)
    for name, model in sources.items():
        status["stage"] = f"test_readout_{name}"
        started = time.monotonic()
        accuracy = evaluate_readout(model, *fitted[name], evaluation, check_time)
        metrics[name].update(test_accuracy=accuracy, evaluation_seconds=time.monotonic() - started)
    return {"ridge_lambda": RIDGE_LAMBDA, "full_a_reference_accuracy": full_a,
            "full_a_reference_expected": settings["victim"]["test_accuracy"], "sources": metrics}


def summary_destination(experiment_dir: Path = HERE) -> Path:
    destination = experiment_dir / "results/analyst_only/summary.json"
    if destination.resolve() != destination:
        raise ValueError("分析者摘要路径必须位于实验目录内的指定位置。")
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-seconds", type=float, default=600, help="本次诊断的最大墙钟秒数")
    args = parser.parse_args()
    if not math.isfinite(args.max_seconds) or not 0 < args.max_seconds <= 600:
        parser.error("本次墙钟预算必须在 0 到 600 秒之间。")
    started = time.monotonic()

    def check_time() -> None:
        if time.monotonic() - started >= args.max_seconds:
            raise BudgetExhausted("达到本次墙钟预算。")

    try:
        CACHE.mkdir(parents=True, exist_ok=True)
        with (CACHE / "E0001.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            summary = summary_destination()
            if summary.is_file() and json.loads(summary.read_text(encoding="utf-8"))["status"] == "complete":
                raise FileExistsError(f"已有完整诊断摘要：{summary}")
            summary.parent.mkdir(parents=True, exist_ok=True)
            status = {"scope": "analyst_only", "stage": "setup"}
            try:
                settings = exp03.read_settings(ROOT / "exp/03_topk/config.toml")
                b_config = load_config(seed=B_SEED, b_ratio=QUERY_RATIO)
                outcome = diagnose(settings, b_config, torch.device("cuda"), check_time, status)
            except (Exception, KeyboardInterrupt) as error:
                interrupted = isinstance(error, (BudgetExhausted, KeyboardInterrupt))
                exp03.base.save_json(summary, {**status, "status": "interrupted" if interrupted else "failed",
                                               "error_type": type(error).__name__, "elapsed_seconds": time.monotonic() - started})
                raise
            exp03.base.save_json(summary, {"scope": "analyst_only", "status": "complete", **outcome,
                                           "elapsed_seconds": time.monotonic() - started})
            print(summary.relative_to(AUTOPAPER), flush=True)
    except (BudgetExhausted, KeyboardInterrupt) as error:
        print(f"诊断中断。{error}", file=sys.stderr, flush=True)
        return 2
    finally:
        print(f"run_elapsed_seconds={time.monotonic() - started:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
