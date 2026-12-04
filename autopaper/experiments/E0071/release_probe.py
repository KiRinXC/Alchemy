"""从冻结 BN 的新 A 制备公开查询，并拟合私有的训练集线性探针。"""

import argparse
import fcntl
import hashlib
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(HERE.parents[2]))

import torch
from torch import nn

from autopaper.experiments.E0001.run import CACHE, seed_training
from autopaper.experiments.E0071.a import TRAINING
from autopaper.experiments.E0071.a_model import ROOT, TRAIN_PATH, StrippedModel, load_train, make_model, normalize
from autopaper.experiments.E0071.release import FORMAT, RELEASE, conv_names, load_release, require, validate_release
from autopaper.src.combination_training import state_digest, validate_state
from config import load_config
from randomness import torch_generator

A_DIR = HERE / "results/a/weights"
PROBE = HERE / "results/probe/weights/last.pth"
INDICES = ROOT / "dataset/splits/c100/seed_42/ratio_0.01/b_indices.txt"
LEGACY = ROOT / "dataset/queries/resnet18/c100/a_seed_42/query_seed_42/ratio_0.01/probabilities.pth"
BATCH_SIZE = 64
RIDGE_GRID = (1e-6, 1e-4, 1e-2, 1.0)


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_save(value, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(value, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def checked_teacher():
    """核验固定 100 轮端点和全部 BN 参数、缓冲区。"""
    model = make_model()
    template = model.state_dict()
    initial = torch.load(A_DIR / "init.pth", map_location="cpu", weights_only=True)
    last = torch.load(A_DIR / "last.pth", map_location="cpu", weights_only=True)
    for saved, epoch in ((initial, 0), (last, 100)):
        state = saved["state_dict"]
        validate_state(state, template)
        require(saved["epoch"] == epoch and saved["sha256"] == state_digest(state)
                and saved["training"] == TRAINING,
                f"A 的第 {epoch} 轮端点或指纹不符。")
    require(last["init_sha256"] == initial["sha256"], "A 末态未对应固定初值。")
    bn = {name: layer for name, layer in model.named_modules() if isinstance(layer, nn.BatchNorm2d)}
    keys = {f"{name}.{key}" for name, layer in bn.items() for key in layer.state_dict()}
    require(len(bn) == 20 and len(keys) == 100, "A 的 BN 参数和缓冲区清单不符。")
    frozen_sha = state_digest({key: initial["state_dict"][key] for key in keys})
    require(initial["frozen_bn_sha256"] == last["frozen_bn_sha256"] == frozen_sha
            and all(torch.equal(initial["state_dict"][key], last["state_dict"][key]) for key in keys),
            "A 的 20 层 BN 未全部保持初始值。")
    model.load_state_dict(last["state_dict"], strict=True)
    return model.eval().requires_grad_(False), last["sha256"]


def checked_inputs(train_images):
    """用官方训练索引重建查询图片，并复核既有缓存的图片和索引。"""
    indices = torch.tensor([int(line) for line in INDICES.read_text().splitlines()], dtype=torch.long)
    require(indices.shape == (500,) and indices.unique().numel() == 500
            and int(indices.min()) >= 0 and int(indices.max()) < len(train_images), "固定查询索引无效。")
    raw = train_images.index_select(0, indices)
    images = normalize(raw)
    legacy = torch.load(LEGACY, map_location="cpu", weights_only=True)
    require(legacy["metadata"]["indices_sha256"] == file_digest(INDICES)
            and legacy["metadata"]["train_sha256"] == file_digest(TRAIN_PATH)
            and torch.equal(indices, legacy["indices"]) and torch.equal(images, legacy["images"]),
            "查询图片或顺序与既有固定缓存不符。")
    return images, state_digest({"raw_images": raw})


def checked_pair(bundle, teacher, teacher_sha, train_images):
    """在 CPU 复核发布包确实对应新 A 和原始训练图。"""
    images, raw_sha = checked_inputs(train_images)
    meta = bundle["metadata"]
    require(meta["teacher_sha256"] == teacher_sha and meta["raw_images_sha256"] == raw_sha
            and torch.equal(bundle["images"], images), "发布包教师或图片与当前固定输入不符。")
    state = teacher.state_dict()
    require(all(torch.equal(value, state[key]) for key, value in bundle["conv_weights"].items()),
            "公开卷积与新 A 端点不符。")


@torch.inference_mode()
def prepare_release(teacher, teacher_sha, train_images, device, check_time):
    """每张固定训练图查询新 A 一次，保留原始完整概率分布。"""
    if RELEASE.is_file():
        checked_pair(load_release(), teacher, teacher_sha, train_images)
        return
    images, raw_sha = checked_inputs(train_images)
    weights = {name: teacher.state_dict()[name].clone() for name in conv_names(teacher)}
    teacher.to(device)
    rows = []
    try:
        for batch in images.split(BATCH_SIZE):
            check_time()
            logits = teacher(batch.to(device)).double()
            require(bool(torch.isfinite(logits).all()), "新 A 查询输出含非有限值。")
            rows.append(logits.softmax(dim=1).float().cpu())
    finally:
        teacher.cpu()
    probabilities = torch.cat(rows)
    zeros = int((probabilities == 0).sum())
    require(zeros == 0, f"新 A 的 float32 查询分布有 {zeros} 项下溢，未发布。")
    require(bool(torch.isfinite(probabilities).all() and (probabilities > 0).all()), "新 A 查询分布异常。")
    metadata = {"format": FORMAT, "teacher_sha256": teacher_sha, "raw_images_sha256": raw_sha,
                "images_sha256": state_digest({"images": images}),
                "probabilities_sha256": state_digest({"probabilities": probabilities})}
    bundle = {"conv_weights": weights, "images": images.clone(), "probabilities": probabilities.clone(),
              "metadata": metadata}
    validate_release(bundle)
    atomic_save(bundle, RELEASE)
    checked_pair(load_release(), teacher, teacher_sha, train_images)


def validation_split(labels):
    """用固定随机流在官方训练集的每个类别内留出 50 图。"""
    generator = torch_generator(load_config(seed=42))
    fit, held = [], []
    for label in range(100):
        indices = torch.where(labels == label)[0]
        require(len(indices) == 500, "官方训练集每类应有 500 图。")
        order = indices[torch.randperm(len(indices), generator=generator)]
        fit.append(order[50:])
        held.append(order[:50])
    return torch.cat(fit).sort().values, torch.cat(held).sort().values


def ridge_statistics(features, labels):
    """拟合标准化统计与双精度充分统计量，截距不受惩罚。"""
    features = features.double()
    mean = features.mean(0)
    variance = features.var(0, unbiased=False)
    scale = variance.sqrt()
    scale[scale == 0] = 1
    design = (features - mean) / scale
    target = nn.functional.one_hot(labels, num_classes=100).double()
    bias = target.mean(0)
    return mean, scale, variance, bias, design.T @ design, design.T @ (target - bias)


def ridge_weight(gram, rhs, rows, penalty):
    regularized = gram.clone()
    regularized.diagonal().add_(rows * penalty)
    return torch.linalg.solve(regularized, rhs)


def extract_features(model, images, indices, device, check_time):
    """每个传入子集独立分批，其 BN 不读取其他子集。"""
    features = torch.empty((len(indices), 512), dtype=torch.float32)
    for start in range(0, len(indices), BATCH_SIZE):
        check_time()
        batch = images[indices[start:start + BATCH_SIZE]].to(device)
        pooled, _ = model(normalize(batch))
        features[start:start + len(batch)].copy_(pooled.cpu())
    require(bool(torch.isfinite(features).all()), "训练特征含非有限值。")
    return features


@torch.inference_mode()
def prepare_probe(teacher, teacher_sha, train_images, labels, device, check_time):
    """固定批分组提取训练特征，在训练集内部选 λ 后重拟合。"""
    if PROBE.is_file():
        load_probe(teacher_sha)
        return
    probe_model = StrippedModel(teacher).train().requires_grad_(False).to(device)
    fit, held = validation_split(labels)
    try:
        fit_features = extract_features(probe_model, train_images, fit, device, check_time)
        mean, scale, _, bias, gram, rhs = ridge_statistics(fit_features, labels[fit])
        del fit_features
        held_features = extract_features(probe_model, train_images, held, device, check_time)
        validation = (held_features.double() - mean) / scale
        scores = []
        for penalty in RIDGE_GRID:
            check_time()
            weight = ridge_weight(gram, rhs, len(fit), penalty)
            correct = int(((validation @ weight + bias).argmax(1) == labels[held]).sum())
            scores.append({"lambda": penalty, "correct": correct})
        choice = max(scores, key=lambda row: (row["correct"], row["lambda"]))["lambda"]
        del held_features, validation
        features = extract_features(probe_model, train_images, torch.arange(len(labels)), device, check_time)
    finally:
        teacher.cpu()
        del probe_model
    check_time()
    mean, scale, variance, bias, gram, rhs = ridge_statistics(features, labels)
    weight = ridge_weight(gram, rhs, len(labels), choice)
    state = {"mean": mean, "scale": scale, "weight": weight, "bias": bias, "variance": variance}
    diagnostic = {
        "source": "official_train_only", "batch_size": BATCH_SIZE, "tail_batch_size": len(labels) % BATCH_SIZE,
        "feature_bn": "stateless_unit_bn_separate_fit_validation_passes_then_full_train", "train_rows": len(labels),
        "feature_dim": 512, "fit_rows": len(fit), "validation_rows": len(held),
        "fit_tail_batch_size": len(fit) % BATCH_SIZE, "validation_tail_batch_size": len(held) % BATCH_SIZE,
        "validation_split_sha256": state_digest({"fit": fit, "held": held}), "scores": scores,
        "lambda": choice, "tie_break": "larger_lambda", "zero_variance_features": int((variance == 0).sum()),
        "mean_feature_variance": float(variance.mean()), "train_sha256": file_digest(TRAIN_PATH),
    }
    atomic_save({"state_dict": state, "sha256": state_digest(state), "teacher_sha256": teacher_sha,
                 "diagnostic": diagnostic}, PROBE)
    load_probe(teacher_sha)


def load_probe(teacher_sha):
    saved = torch.load(PROBE, map_location="cpu", weights_only=True)
    state = saved["state_dict"]
    shapes = {"mean": (512,), "scale": (512,), "weight": (512, 100), "bias": (100,), "variance": (512,)}
    validate_state(state, {key: torch.empty(shape, dtype=torch.float64) for key, shape in shapes.items()})
    expected_scale = torch.where(state["variance"] == 0, 1, state["variance"].sqrt())
    require(saved["teacher_sha256"] == teacher_sha and saved["sha256"] == state_digest(state)
            and torch.equal(state["scale"], expected_scale), "私有探针端点不符。")
    diag = saved["diagnostic"]
    scores = diag["scores"]
    require(diag["source"] == "official_train_only" and diag["train_rows"] == 50_000
            and diag["feature_dim"] == 512 and diag["batch_size"] == BATCH_SIZE and diag["tail_batch_size"] == 16
            and diag["fit_rows"] == 45_000 and diag["validation_rows"] == 5_000
            and diag["fit_tail_batch_size"] == 8 and diag["validation_tail_batch_size"] == 8
            and diag["feature_bn"] == "stateless_unit_bn_separate_fit_validation_passes_then_full_train"
            and diag["train_sha256"] == file_digest(TRAIN_PATH)
            and diag["zero_variance_features"] == int((state["variance"] == 0).sum())
            and diag["mean_feature_variance"] == float(state["variance"].mean())
            and [row["lambda"] for row in scores] == list(RIDGE_GRID)
            and all(type(row["correct"]) is int and 0 <= row["correct"] <= 5_000 for row in scores)
            and diag["tie_break"] == "larger_lambda"
            and diag["lambda"] == max(scores, key=lambda row: (row["correct"], row["lambda"]))["lambda"],
            "私有探针诊断缺少训练集划分或岭回归选择记录。")
    return saved


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-seconds", type=float, default=320)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--release-only", action="store_true")
    mode.add_argument("--probe-only", action="store_true")
    mode.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.max_seconds) or args.max_seconds <= 0:
        parser.error("墙钟额度必须是有限正数。")

    def check_time():
        if time.monotonic() - started >= args.max_seconds:
            raise TimeoutError("达到本次墙钟额度。")

    torch.set_num_threads(4)
    if args.verify_only:
        teacher, digest = checked_teacher()
        checked_pair(load_release(), teacher, digest, load_train()[0])
        print("公开键、查询配对和 400/100 划分已核验。", flush=True)
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE / "E0001.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        teacher, digest = checked_teacher()
        images, labels = load_train()
        check_time()
        seed_training(load_config(seed=42))
        device = torch.device("cuda")
        if not args.probe_only:
            prepare_release(teacher, digest, images, device, check_time)
            print("公开查询包已核验。", flush=True)
        if not args.release_only:
            prepare_probe(teacher, digest, images, labels, device, check_time)
            print("私有训练集探针已核验。", flush=True)


if __name__ == "__main__":
    main()
