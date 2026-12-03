#!/usr/bin/env python3
"""用互补半切分衡量查询概率质量分档的稳定性。"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))

import numpy as np

from autopaper.experiments.E0005.run import BASE, write_summary
from autopaper.experiments.E0006.run import CACHE, OUTPUT as E0006_SUMMARY, read_probabilities
from config import load_config
from randomness import numpy_generator

OUTPUT = HERE / "results" / "summary.json"
SPLITS = 1000
TAIL = 25
METRICS = ("low_overlap", "high_overlap", "selected_half_gap", "complementary_half_gap")


def verify_mass_ranges(mass, reference):
    """核对完整查询池与 E0006 的分档范围、档大小及总量。"""
    order = np.argsort(mass, kind="stable")
    for name, classes in zip(("low", "middle", "high"), np.split(order, [TAIL, len(mass) - TAIL])):
        values = mass[classes]
        recorded = reference[name]
        if recorded["class_count"] != len(classes) or any(
            not math.isclose(value, recorded[key], rel_tol=0, abs_tol=1e-12)
            for key, value in (
                ("mass_min", values.min()), ("mass_max", values.max()), ("mass_total", values.sum())
            )
        ):
            raise ValueError(f"完整查询池的概率质量与 E0006 的 {name} 档不符。")


def split_metrics(left, right):
    """对称计算两个档的交集和同半、跨半的平均质量差。"""
    left_order = np.argsort(left, kind="stable")
    right_order = np.argsort(right, kind="stable")
    left_low, left_high = left_order[:TAIL], left_order[-TAIL:]
    right_low, right_high = right_order[:TAIL], right_order[-TAIL:]

    selected_gap = (
        (left[left_high].mean() - left[left_low].mean())
        + (right[right_high].mean() - right[right_low].mean())
    ) / 2
    complementary_gap = (
        (right[left_high].mean() - right[left_low].mean())
        + (left[right_high].mean() - left[right_low].mean())
    ) / 2
    return (
        np.intersect1d(left_low, right_low, assume_unique=True).size,
        np.intersect1d(left_high, right_high, assume_unique=True).size,
        selected_gap,
        complementary_gap,
    )


def repeated_splits(probabilities, total, generator):
    """按固定随机流做 1,000 次互补半切分。"""
    sample_count = len(probabilities)
    half = sample_count // 2
    metrics = np.empty((SPLITS, len(METRICS)), dtype=np.float64)
    for index in range(SPLITS):
        order = generator.permutation(sample_count)
        left = probabilities[order[:half]].sum(axis=0)
        right = probabilities[order[half:]].sum(axis=0)
        if not np.allclose(left + right, total, atol=1e-12, rtol=0):
            raise ValueError("互补两半与全部查询的列和不一致。")
        metrics[index] = split_metrics(left, right)
    return metrics


def summarize(metrics):
    """按最近秩取三个百分位，保留质量差的符号。"""
    ordered = np.sort(metrics, axis=0)
    ranks = {f"p{percent}": (percent * len(ordered) + 99) // 100 for percent in (5, 50, 95)}
    return {
        name: {
            "mean": float(metrics[:, column].mean()),
            **{key: float(ordered[rank - 1, column]) for key, rank in ranks.items()},
        }
        for column, name in enumerate(METRICS)
    }


def main():
    config = load_config(seed=42)
    cache_digest = BASE.digest(CACHE)
    reference = json.loads(E0006_SUMMARY.read_text(encoding="utf-8"))
    if reference["status"] != "complete" or reference["sources"]["query_cache_sha256"] != cache_digest:
        raise ValueError("固定查询缓存与 E0006 的来源标识不符。")
    probabilities = read_probabilities(CACHE).numpy().astype(np.float64)
    total = probabilities.sum(axis=0)
    verify_mass_ranges(total, reference["probability_groups"])
    metrics = repeated_splits(probabilities, total, numpy_generator(config))
    summary = {
        "status": "complete",
        "seed": config.seed,
        "split_count": SPLITS,
        "queries_per_half": len(probabilities) // 2,
        "classes_per_tail": TAIL,
        "sources": {
            "query_cache_sha256": cache_digest,
            "e0006_summary_sha256": BASE.digest(E0006_SUMMARY),
        },
        "random_class_overlap_mean": TAIL * TAIL / probabilities.shape[1],
        "metrics": summarize(metrics),
    }
    if OUTPUT.exists():
        if summary != json.loads(OUTPUT.read_text(encoding="utf-8")):
            raise ValueError("重算的输入标识或聚合统计与已有摘要不符。")
        print(f"已核验 {OUTPUT.relative_to(HERE)}。")
        return
    write_summary(summary, OUTPUT)
    print(f"已写入 {OUTPUT.relative_to(HERE)}。")


if __name__ == "__main__":
    main()
