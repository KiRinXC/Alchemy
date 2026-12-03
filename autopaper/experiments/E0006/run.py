#!/usr/bin/env python3
"""按固定查询概率质量分档，汇总已训练模型的配对评估。"""

from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
AUTOPAPER = HERE.parents[1]
ROOT = AUTOPAPER.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from autopaper.experiments.E0005 import run as paired

OUTPUT = HERE / "results" / "summary.json"
CACHE = ROOT / "dataset/queries/resnet18/c100/a_seed_42/query_seed_42/ratio_0.01/probabilities.pth"
SEEDS = (42, 1, 2)
SIZES = {"low": 25, "middle": 50, "high": 25}


def read_probabilities(path, seed=None):
    """按需映射归档，只消费概率及发布种子。"""
    payload = torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)
    values = payload["probabilities"]
    if seed is not None and payload["b_seed"] != seed:
        raise ValueError(f"发布包 B 种子不符：{path}")
    if (
        values.shape != (500, 100)
        or values.dtype != torch.float32
        or not torch.isfinite(values).all()
        or (values < 0).any()
        or not torch.allclose(values.sum(dim=1), values.new_ones(500), atol=1e-6, rtol=0)
    ):
        raise ValueError(f"概率形状、精度或逐行归一化不符：{path}")
    return values


def probability_groups(references):
    """核对历史发布包，从原缓存的同一概率矩阵得到固定分档。"""
    original = read_probabilities(CACHE)
    for seed in SEEDS:
        path = AUTOPAPER / "inputs" / f"top12_b_seed_{seed}.pth"
        if paired.BASE.digest(path) != references[seed]["inputs_sha256"]:
            raise ValueError(f"发布包标识与历史训练不符：{path}")
        if not torch.equal(read_probabilities(path, seed), original):
            raise ValueError(f"发布概率与固定原缓存不符：{path}")
    mass = original.to(torch.float64).sum(dim=0).numpy()
    order = np.argsort(mass, kind="stable")
    groups = dict(zip(SIZES, np.split(order, [25, 75])))
    description = {
        name: {
            "class_count": len(group),
            "mass_min": float(mass[group].min()),
            "mass_max": float(mass[group].max()),
            "mass_total": float(mass[group].sum()),
        }
        for name, group in groups.items()
    }
    return groups, description


def group_metrics(cells, expected_count, p_all):
    """从四格推导净差、条件率与共同机会构成下的净差。"""
    if any(type(count) is not int or count < 0 for count in cells.values()) or sum(cells.values()) != expected_count:
        raise ValueError("档内四格数量不符。")
    gains, losses = cells["h_only"], cells["p_only"]
    p_correct = cells["both_correct"] + losses
    p_wrong = cells["both_wrong"] + gains
    p = p_correct / expected_count
    correction = gains / p_wrong if p_wrong else None
    loss = losses / p_correct if p_correct else None
    net_pp = 100 * (gains - losses) / expected_count
    standardized = None
    if correction is not None and loss is not None:
        if not math.isclose(net_pp, 100 * ((1 - p) * correction - p * loss), abs_tol=1e-12):
            raise ValueError("条件率与四格净差不符。")
        standardized = 100 * ((1 - p_all) * correction - p_all * loss)
    return {
        "four_cells": cells, "p_accuracy": p, "net_pp": net_pp,
        "correction_given_p_wrong": correction, "loss_given_p_correct": loss,
        "standardized_net_pp": standardized,
    }


def seed_metrics(reference, cells):
    """核对三档加总，计算一个种子的低组减高组对比。"""
    totals = reference["four_cells"]
    if set(cells) != SIZES.keys() or any(group.keys() != totals.keys() for group in cells.values()):
        raise ValueError("档名或四格名称不符。")
    if any(sum(group[key] for group in cells.values()) != value for key, value in totals.items()):
        raise ValueError(f'B seed {reference["b_seed"]} 的三档四格加总与 E0005 不符。')
    p_all = reference["models"]["P"]["historical_correct"] / paired.N
    groups = {name: group_metrics(cells[name], 100 * size, p_all) for name, size in SIZES.items()}
    low, high = (groups[name] for name in ("low", "high"))
    standardized = (low["standardized_net_pp"], high["standardized_net_pp"])
    return {
        "b_seed": reference["b_seed"], "p_accuracy_all": p_all, "groups": groups,
        "low_minus_high_pp": low["net_pp"] - high["net_pp"],
        "standardized_low_minus_high_pp": None if None in standardized else standardized[0] - standardized[1],
    }


def contrasts(results, class_sample_variance):
    """汇总种子对比，并计算随机分档参照的精确标准差。"""
    values = [result["low_minus_high_pp"] for result in results]
    standardized = [result["standardized_low_minus_high_pp"] for result in results]
    if not math.isfinite(class_sample_variance) or class_sample_variance < 0:
        raise ValueError("随机分档参照的类差样本方差不符。")
    variance = (1 / SIZES["low"] + 1 / SIZES["high"]) * class_sample_variance
    return {
        "mean_low_minus_high_pp": math.fsum(values) / len(SEEDS),
        "mean_standardized_low_minus_high_pp": None if None in standardized else math.fsum(standardized) / len(SEEDS),
        "random_assignment": {
            "mean_pp": 0.0, "class_sample_variance_pp2": class_sample_variance,
            "variance_pp2": variance, "sd_pp": math.sqrt(variance),
        },
    }


def run(device_name, started):
    baseline = json.loads(paired.OUTPUT.read_text(encoding="utf-8"))
    if baseline["status"] != "complete" or baseline["test_count"] != paired.N:
        raise ValueError("E0005 尚无完整且对应同一测试集的摘要。")
    references = {pair["b_seed"]: pair for pair in baseline["pairs"] if pair["temperature"] == 1}
    groups, description = probability_groups(references)
    sources = {
        "paired_summary_sha256": paired.BASE.digest(paired.OUTPUT),
        "query_cache_sha256": paired.BASE.digest(CACHE),
        "publication_sha256": {str(seed): references[seed]["inputs_sha256"] for seed in SEEDS},
    }
    existing = json.loads(OUTPUT.read_text(encoding="utf-8")) if OUTPUT.exists() else None
    if existing is None:
        model = paired.evaluation_model(device_name)
        images, labels, classes = paired.load_test(torch.device(device_name))
        selected = {name: np.isin(classes, group) for name, group in groups.items()}
    else:
        if (
            existing["status"] != "complete" or existing["test_count"] != paired.N
            or existing["sources"] != sources or existing["probability_groups"] != description
            or [result["b_seed"] for result in existing["seeds"]] != list(SEEDS)
        ):
            raise ValueError("已有摘要的来源、分档或种子不符。")

    results, class_effects = [], []
    for index, seed in enumerate(SEEDS):
        reference = references[seed]
        states, pair = paired.read_pair("E0001", 1, seed)
        if pair != {key: reference[key] for key in pair}:
            raise ValueError(f"B seed {seed} 的历史末态与 E0005 不符。")
        if existing is None:
            h, p = paired.evaluate_pair(model, images, labels, states, pair)
            cells = {name: paired.four_cells(h[mask], p[mask]) for name, mask in selected.items()}
            class_difference = np.bincount(classes[h & ~p], minlength=100) - np.bincount(classes[~h & p], minlength=100)
            class_effects.append(class_difference)
        else:
            cells = {name: value["four_cells"] for name, value in existing["seeds"][index]["groups"].items()}
        results.append(seed_metrics(reference, cells))
        print(f"B seed {seed} 通过来源与四格核对。", flush=True)

    if existing is not None:
        variance = existing["contrasts"]["random_assignment"]["class_sample_variance_pp2"]
        if results != existing["seeds"] or contrasts(results, variance) != existing["contrasts"]:
            raise ValueError("已有摘要的档内指标或低高差不符。")
        print(f"已核验 {OUTPUT.relative_to(HERE)}。")
        return

    effects = np.mean(class_effects, axis=0, dtype=np.float64)
    actual = contrasts(results, float(effects.var(ddof=1)))
    difference = effects[groups["low"]].mean() - effects[groups["high"]].mean()
    if not math.isclose(difference, actual["mean_low_minus_high_pp"], abs_tol=1e-12):
        raise ValueError("类差和种子档差计算的实际低高差不符。")
    paired.write_summary({
        "status": "complete", "device": device_name, "test_count": paired.N,
        "sources": sources, "probability_groups": description, "seeds": results,
        "contrasts": actual, "elapsed_seconds": time.monotonic() - started,
    }, OUTPUT)
    print(f"已写入 {OUTPUT.relative_to(HERE)}。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    signal.signal(signal.SIGALRM, paired.budget_expired)
    signal.alarm(900)
    try:
        run(args.device, time.monotonic())
    finally:
        signal.alarm(0)
