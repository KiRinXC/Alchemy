#!/usr/bin/env python3
"""对冻结的 B 末态做配对评估，只保存聚合计数和置换参照。"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import pickle
import signal
import sys
import tempfile
import time
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from PIL import Image
from torchvision.datasets import CIFAR100
from torchvision.datasets.utils import check_integrity

from models.build import MODELS, NUM_CLASSES

BASE = importlib.import_module("exp.01_train_base.train")
OUTPUT = HERE / "results" / "summary.json"
PAIRS = (("E0001", 1, 42), ("E0001", 1, 1), ("E0001", 1, 2), ("E0002", 4, 42))
COMBINATIONS = (*combinations((42, 1, 2), 2), (42, 1, 2))
TRAINING = {
    "epochs": 100, "batch_size": 64, "loss": "soft_cross_entropy",
    "optimizer": "sgd", "lr": 0.1, "momentum": 0.5, "weight_decay": 0.0005,
    "scheduler": "step", "step_size": 60, "gamma": 0.1,
}
N = 10_000


def read_pair(experiment, temperature, seed):
    """核对两个冻结模型的来源、输入签名与历史末轮记录。"""
    signatures, states, models = {}, {}, {}
    for source in ("H", "P"):
        directory = HERE.parent / experiment / "results" / f"b_seed_{seed}" / source / "sgd_reference"
        path = directory / "weights" / "last.pth"
        saved = torch.load(path, map_location="cpu", weights_only=True)
        signature = saved["signature"]
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        if (
            signature["group"] != f"{source}/sgd_reference"
            or signature["b_seed"] != seed
            or signature.get("temperature", 1) != temperature
            or signature["training"] != TRAINING
            or signature["deterministic"] is not True
            or summary["status"] != "complete"
            or summary.get("temperature", 1) != temperature
            or summary["epochs_completed"] != 100
            or saved["epoch"] != 100
            or len(saved["history"]) != 100
            or saved["history"][-1]["epoch"] != 100
            or saved["history"][-1]["test_accuracy"] != summary["final_accuracy"]
        ):
            raise ValueError(f"历史末态与固定评估条件不符：{path}")
        count = round(summary["final_accuracy"] * N / 100)
        if not 0 <= count <= N or summary["final_accuracy"] != 100 * count / N:
            raise ValueError(f"历史准确率无法对应官方测试集正确数：{path}")
        signatures[source] = {key: value for key, value in signature.items() if key != "group"}
        states[source] = saved["state_dict"]
        models[source] = {
            "checkpoint": str(path.relative_to(HERE.parents[1])),
            "checkpoint_sha256": BASE.digest(path),
            "historical_correct": count,
        }

    signature = signatures["H"]
    inputs_id = signature["inputs_sha256"]
    if signature != signatures["P"] or len(inputs_id) != 64 or any(c not in "0123456789abcdef" for c in inputs_id):
        raise ValueError(f"历史配对输入签名不符：{experiment} / B seed {seed}")
    return states, {
        "source_experiment": experiment, "temperature": temperature, "b_seed": seed,
        "inputs_sha256": inputs_id, "models": models,
    }


def load_test(device):
    """只读取官方测试条目，复用历史评估变换与样本顺序。"""
    (filename, digest), = CIFAR100.test_list
    path = ROOT / "dataset/raw/c100" / CIFAR100.base_folder / filename
    if not check_integrity(str(path), digest):
        raise ValueError(f"官方测试文件缺失或校验失败：{path}")
    with path.open("rb") as stream:
        entry = pickle.load(stream, encoding="latin1")
    pixels = entry["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    labels = np.asarray(entry["fine_labels"], dtype=np.int64)
    if len(pixels) != N or not np.array_equal(np.bincount(labels), np.full(100, 100)):
        raise ValueError("官方测试集的样本数或类别计数不符。")
    _, transform = BASE.build_transforms("c100")
    images = torch.stack([transform(Image.fromarray(image)) for image in pixels])
    return images.to(device), torch.as_tensor(labels, device=device), labels


@torch.inference_mode()
def evaluate(model, images, labels):
    """按固定批次评估 FP32 top-1，返回内存中的正确性数组。"""
    correct = torch.empty_like(labels, dtype=torch.bool)
    finite = torch.ones((), dtype=torch.bool, device=images.device)
    for start in range(0, len(labels), TRAINING["batch_size"]):
        batch = slice(start, start + TRAINING["batch_size"])
        logits = model(images[batch])
        finite.logical_and_(torch.isfinite(logits).all())
        correct[batch] = logits.argmax(dim=1).eq(labels[batch])
    if not finite.item():
        raise ValueError("评估输出包含非有限值。")
    return correct.cpu().numpy()


def four_cells(h, p):
    return {
        "both_correct": int((h & p).sum()),
        "h_only": int((h & ~p).sum()),
        "p_only": int((~h & p).sum()),
        "both_wrong": int((~h & ~p).sum()),
    }


def pair_metrics(cells, models):
    h_only, p_only = cells["h_only"], cells["p_only"]
    if (
        set(cells) != {"both_correct", "h_only", "p_only", "both_wrong"}
        or any(type(count) is not int or count < 0 for count in cells.values())
        or sum(cells.values()) != N
        or cells["both_correct"] + h_only != models["H"]["historical_correct"]
        or cells["both_correct"] + p_only != models["P"]["historical_correct"]
    ):
        raise ValueError("配对四格无法复现历史末轮正确数。")
    return {"four_cells": cells, "disagreements": h_only + p_only, "net_pp": 100 * (h_only - p_only) / N}


def conditional_moments(m, pools, counts):
    """计算单类交集的条件均值与方差，双点概率按无放回抽样计算。"""
    if m == 0:
        return 0.0, 0.0
    p = math.prod(int(count) / int(pool) for pool, count in zip(pools, counts))
    q = 0.0
    if m >= 2:
        q = math.prod(
            int(count) * (int(count) - 1) / (int(pool) * (int(pool) - 1))
            for pool, count in zip(pools, counts)
        )
    variance = m * p * (1 - p) + m * (m - 1) * (q - p * p)
    return m * p, max(0.0, variance)


def overlap_metrics(correctness, seeds, classes):
    """汇总种子交集及保留类计数、固定分歧位置的两个机会参照。"""
    h, p = (np.stack(masks) for masks in zip(*(correctness[seed] for seed in seeds)))
    disagreement = h ^ p
    metrics = {}
    for name, masks in (("disagreement", disagreement), ("h_only", h & ~p), ("p_only", p & ~h)):
        value = {"observed": int(masks.all(axis=0).sum())}
        for reference in ("within_class", "fixed_disagreement"):
            if name == "disagreement" and reference == "fixed_disagreement":
                continue
            moments = []
            for indices in classes:
                pools = [len(indices)] * len(seeds)
                eligible = len(indices)
                if reference == "fixed_disagreement":
                    support = disagreement[:, indices]
                    pools = support.sum(axis=1)
                    eligible = int(support.all(axis=0).sum())
                moments.append(conditional_moments(eligible, pools, masks[:, indices].sum(axis=1)))
            mean, variance = (math.fsum(values) for values in zip(*moments))
            value[reference] = {"mean": mean, "variance": variance, "sd": math.sqrt(variance)}
        metrics[name] = value
    return {"b_seeds": list(seeds), **metrics}


def verify_overlap(rows, pairs):
    """核验已有摘要的种子组合、交集边界和参照矩。"""
    if [row["b_seeds"] for row in rows] != [list(seeds) for seeds in COMBINATIONS]:
        raise ValueError("已有摘要的种子组合不符。")
    by_seed = {pair["b_seed"]: pair for pair in pairs if pair["temperature"] == 1}
    for row in rows:
        for name in ("disagreement", "h_only", "p_only"):
            counts = [
                by_seed[seed]["disagreements"] if name == "disagreement" else by_seed[seed]["four_cells"][name]
                for seed in row["b_seeds"]
            ]
            metrics = row[name]
            observed = metrics["observed"]
            if type(observed) is not int or not 0 <= observed <= min(counts):
                raise ValueError("已有摘要的交集计数不符。")
            refs = ("within_class",) if name == "disagreement" else ("within_class", "fixed_disagreement")
            for ref in refs:
                moments = metrics[ref]
                if not 0 <= moments["mean"] <= min(counts) or not math.isclose(
                    moments["variance"], moments["sd"] ** 2, rel_tol=1e-12
                ):
                    raise ValueError("已有摘要的置换参照不符。")
        if row["h_only"]["observed"] + row["p_only"]["observed"] > row["disagreement"]["observed"]:
            raise ValueError("同向交集超过分歧图像交集。")


def write_summary(summary, output=OUTPUT):
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)


def evaluation_model(device_name):
    """构造与历史评估相同的确定性原生模型。"""
    cache = HERE.parents[1] / ".local" / "cache"
    os.environ["CUDA_CACHE_PATH"] = str(cache / "cuda")
    os.environ["TORCH_HOME"] = str(cache / "torch")
    device = torch.device(device_name)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    if device.type == "cuda":
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_num_threads(2)
    factory, wrapper = MODELS["resnet18"]
    with torch.device("cpu"):
        model = wrapper(factory(weights=None, num_classes=NUM_CLASSES["c100"]))
    return model.to(device=device, dtype=torch.float32).eval()


def evaluate_pair(model, images, labels, states, pair):
    """严格复现每个来源的历史末轮边际。"""
    masks = {}
    for source, state in states.items():
        model.load_state_dict(state, strict=True)
        correct = evaluate(model, images, labels)
        count = int(correct.sum())
        expected = pair["models"][source]["historical_correct"]
        if count != expected:
            raise ValueError(
                f'{pair["source_experiment"]} / seed {pair["b_seed"]} / {source} '
                f"实测正确数 {count}，历史为 {expected}。"
            )
        masks[source] = correct
    return masks["H"], masks["P"]


def run(device_name, started):
    existing = json.loads(OUTPUT.read_text(encoding="utf-8")) if OUTPUT.exists() else None
    if existing is not None:
        if existing["status"] != "complete" or existing["test_count"] != N or len(existing["pairs"]) != len(PAIRS):
            raise ValueError("已有摘要的完成状态或实验范围不符。")
    else:
        device = torch.device(device_name)
        model = evaluation_model(device_name)
        images, labels, classes = load_test(device)

    pairs, correctness = [], {}
    for number, (experiment, temperature, seed) in enumerate(PAIRS):
        states, pair = read_pair(experiment, temperature, seed)
        if existing is None:
            masks = evaluate_pair(model, images, labels, states, pair)
            cells = four_cells(*masks)
            if temperature == 1:
                correctness[seed] = masks
        else:
            cells = existing["pairs"][number]["four_cells"]
        pair.update(pair_metrics(cells, pair["models"]))
        pairs.append(pair)
        if existing is None:
            print(f"{experiment} / B seed {seed} 通过 H/P 边际核对。", flush=True)

    if pairs[0]["inputs_sha256"] != pairs[-1]["inputs_sha256"]:
        raise ValueError("B seed 42 的两个温度条件输入签名不符。")
    if existing is not None:
        if pairs != existing["pairs"]:
            raise ValueError("已有摘要与历史末态来源或配对计数不符。")
        verify_overlap(existing["t1_overlaps"], pairs)
        print(f"已核验 {OUTPUT.relative_to(HERE)}。")
        return

    class_indices = [np.flatnonzero(classes == label) for label in range(NUM_CLASSES["c100"])]
    overlaps = [overlap_metrics(correctness, seeds, class_indices) for seeds in COMBINATIONS]
    verify_overlap(overlaps, pairs)
    write_summary({
        "status": "complete", "device": str(device), "test_count": N,
        "pairs": pairs, "t1_overlaps": overlaps, "elapsed_seconds": time.monotonic() - started,
    })
    print(f"已写入 {OUTPUT.relative_to(HERE)}。")


def budget_expired(signum, frame):
    raise TimeoutError("评估达到 900 秒上限。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    signal.signal(signal.SIGALRM, budget_expired)
    signal.alarm(900)
    try:
        run(args.device, time.monotonic())
    finally:
        signal.alarm(0)
