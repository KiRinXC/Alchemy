"""用固定公开主干和 400 张软标签图拟合闭式分类头。"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))

import torch
import tomli

from autopaper.experiments.E0001.run import CACHE, seed_training
from autopaper.experiments.E0071.a_model import make_model
from autopaper.experiments.E0071.release import require, split_indices
from autopaper.experiments.E0071.release_probe import atomic_save, file_digest
from autopaper.experiments.E0071.report import json_digest, save_json
from autopaper.experiments.E0072.inputs import HEAD, state_digest
from autopaper.experiments.E0075 import inputs as e75
from autopaper.src.query_metrics import centered_logp_mse
from config import load_config

RESULTS = HERE / "results"
REFERENCE = HERE.parent / "E0075" / "results"
REFERENCE_MANIFEST = REFERENCE / "official_manifest.json"
QUERY_INDICES = ROOT / "dataset/splits/c100/seed_42/ratio_0.01/b_indices.txt"
TEST_COUNT = 10_000
SEED = 42


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def settings():
    """读取已预定的实验配置，防止恢复时切换拟合或选模口径。"""
    expected = {
        "teachers": ["old", "new"], "lambdas": [0.0, 1e-6, 1e-4, 1e-2, 1.0, 100.0],
        "fit_count": 400, "holdout_count": 100, "batch_size": 64, "rcond": 1e-12,
        "inference_dtype": "float32", "solve_dtype": "float64", "seeds": [42, 1, 2],
        "combo_tie_priority": ["joint_mse", "strong", "kd_t6", "ridge"],
    }
    config = tomli.loads((HERE / "config.toml").read_text(encoding="utf-8"))
    require(all(config.get(key) == value for key, value in expected.items()), "E0077 配置偏离已固定条件。")
    return {key: config[key] for key in expected}


def deadline(seconds, started):
    def check_time():
        if time.monotonic() - started >= seconds:
            raise TimeoutError("到达 E0077 墙钟预算。")

    return check_time


@contextmanager
def experiment_lock():
    """沿用本机实验共用的 GPU 互斥锁。"""
    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE / "E0001.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def cuda_runtime():
    """在任何 CUDA 前向之前设置拟合和终评共用的原生推理口径。"""
    config = load_config(seed=SEED)
    require(config.deterministic, "E0077 需要已锁定的确定性全局配置。")
    seed_training(config)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    runtime = {
        "global_seed": SEED, "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark, "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "matmul_tf32": torch.backends.cuda.matmul.allow_tf32, "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"], "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda, "cudnn_version": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(device), "cuda_capability": list(torch.cuda.get_device_capability(device)),
    }
    return device, runtime


def historical_split(config):
    """复用 E0075 的行划分，记录它和原始训练索引的来源。"""
    manifest = read_json(REFERENCE_MANIFEST)
    fit, held = split_indices()
    fit_count, holdout_count = config["fit_count"], config["holdout_count"]
    partition_sha = state_digest({"fit": fit, "held": held})
    require(manifest["experiment"] == "E0075" and manifest["query_partition_sha256"] == partition_sha
            and manifest["query_fit_rows"] == len(fit) == fit_count
            and manifest["query_holdout_rows"] == len(held) == holdout_count
            and manifest["batch_size"] == config["batch_size"] and manifest["test_count"] == TEST_COUNT
            and torch.equal(torch.cat((fit, held)).sort().values, torch.arange(fit_count + holdout_count)),
            "E0075 的原生批量或 400/100 查询划分不符。")
    raw_indices = QUERY_INDICES.read_bytes()
    indices = [int(line) for line in raw_indices.splitlines()]
    require(len(indices) == len(set(indices)) == fit_count + holdout_count
            and all(0 <= index < 50_000 for index in indices), "原始查询索引范围或数量不符。")
    sources = {"e0075_manifest": REFERENCE_MANIFEST.relative_to(ROOT).as_posix(),
               "e0075_manifest_sha256": json_digest(manifest), "partition_sha256": partition_sha,
               "training_indices": QUERY_INDICES.relative_to(ROOT).as_posix(),
               "training_indices_sha256": hashlib.sha256(raw_indices).hexdigest()}
    return manifest, fit, held, sources


def published_bundle(teacher, manifest, split_sources):
    """仅加载一个 E0075 FC-only 包，逐一核对公开状态和查询身份。"""
    path = e75.bundle_path(teacher, "fc_only")
    bundle = e75.load_bundle(teacher, "fc_only")
    metadata = bundle["metadata"]
    expected = manifest["bundles"][f"{teacher}/fc_only"]
    file_sha = file_digest(path)
    query_sha = state_digest({"images": bundle["images"], "probabilities": bundle["probabilities"]})
    require(all(expected[key] == value for key, value in metadata.items())
            and file_sha == expected["file_sha256"] and query_sha == expected["query_sha256"]
            and len(bundle["visible_state"]) == expected["visible_tensor_count"] == 120,
            f"发布主干、图像或概率与 E0075 固定清单不符：{path}")
    sources = split_sources | metadata | {"bundle": path.relative_to(ROOT).as_posix(),
                                         "bundle_file_sha256": file_sha, "query_sha256": query_sha}
    return bundle, sources


def native_model(visible, head=None):
    """只填入发布的 120 个张量和接受评测的独立分类头。"""
    model = make_model()
    if head is None:
        state = model.state_dict()
        head = {key: torch.zeros_like(state[key]) for key in HEAD}
    require(set(head) == HEAD and set(head).isdisjoint(visible)
            and all(tensor.dtype == torch.float32 and bool(torch.isfinite(tensor).all())
                    for tensor in head.values()), "分类头的键、精度或数值不符。")
    model.load_state_dict(visible | head, strict=True)
    return model.eval().requires_grad_(False)


def centered_rows(matrix):
    return matrix - matrix.mean(dim=1, keepdim=True)


def centered_log_probabilities(probabilities):
    """先将发布的 FP32 概率升至 FP64，再计算无裁剪的对数。"""
    return centered_rows(probabilities.double().log())


def solve_weights(features, targets, lambdas, rcond):
    """列中心化后拟合，恢复不受正则惩罚的截距。"""
    features = features.double()
    feature_mean = features.mean(dim=0)
    target_mean = targets.mean(dim=0)
    design = features - feature_mean
    response = targets - target_mean
    gram = design.T @ design
    right = design.T @ response
    for coefficient in lambdas:
        if coefficient == 0:
            u, singular, vh = torch.linalg.svd(design, full_matrices=False)
            keep = singular > rcond * singular[0]
            weights = vh[keep].T @ ((u[:, keep].T @ response) / singular[keep, None])
        else:
            system = gram.clone()
            system.diagonal().add_(len(design) * coefficient)
            weights = torch.linalg.solve(system, right)
        bias = target_mean - feature_mean @ weights
        yield coefficient, {"last_linear.weight": weights.T.float().contiguous(),
                            "last_linear.bias": bias.float().contiguous()}


@torch.inference_mode()
def forward_batches(predict, images, batch_size, check_time):
    outputs = []
    for batch in images.split(batch_size):
        check_time()
        outputs.append(predict(batch))
    result = torch.cat(outputs)
    require(result.dtype == torch.float32 and bool(torch.isfinite(result).all()), "原生 FP32 前向输出无效。")
    return result


def score(logits, targets, teacher_top1):
    error = (centered_rows(logits.double()) - targets).square().mean()
    return {"agreement_count": int(logits.argmax(1).eq(teacher_top1).sum()),
            "centered_logp_mse": float(error)}


def fit_objective(logits, targets, head, coefficient):
    """按写回后的 FP32 头计算未经再中心化的拟合目标及两项分量。"""
    residual = float((logits.double() - targets).square().sum(dim=1).mean())
    penalty = coefficient * float(head["last_linear.weight"].double().square().sum())
    return {"class_sum_squared_residual_per_image": residual, "ridge_penalty": penalty,
            "total": residual + penalty}


def candidate_rank(row):
    held = row["holdout"]
    return -held["agreement_count"], held["centered_logp_mse"], -row["lambda"]


def artifact_paths(teacher):
    return RESULTS / teacher / "candidates.json", RESULTS / teacher / "weights/head.pth"


def artifact_context(sources, config):
    return {"experiment": HERE.name, "sources": sources, "settings": config,
            "config_sha256": file_digest(HERE / "config.toml"), "solver_sha256": file_digest(Path(__file__))}


def checked_solution(teacher, sources, config):
    """核验每个候选的留出记录、选定倍率和真实落盘分类头。"""
    path, head_path = artifact_paths(teacher)
    summary = read_json(path)
    context = artifact_context(sources, config)
    require(all(summary[key] == value for key, value in context.items()), f"{teacher} 岭结果的来源或设置已变更。")
    rows = summary["candidates"]
    require([row["lambda"] for row in rows] == config["lambdas"], f"{teacher} 的岭候选不完整。")
    for row in rows:
        for subset, size in (("fit", config["fit_count"]), ("holdout", config["holdout_count"])):
            metrics = row[subset]
            count = metrics["agreement_count"]
            mse = metrics["centered_logp_mse"]
            require(type(count) is int and 0 <= count <= size and math.isfinite(mse) and mse >= 0,
                    f"{teacher} 的 {subset} 评分无效。")
        historic_mse = row["holdout"]["historical_centered_logp_mse"]
        require(math.isfinite(historic_mse) and historic_mse >= 0, f"{teacher} 的历史口径留出误差无效。")
        objective = row["fit_objective"]
        residual, penalty = objective["class_sum_squared_residual_per_image"], objective["ridge_penalty"]
        require(all(map(math.isfinite, (residual, penalty, objective["total"]))) and residual >= 0
                and penalty >= 0 and objective["total"] == residual + penalty,
                f"{teacher} 的岭拟合目标无效。")
    selected = min(rows, key=candidate_rank)
    require(summary["selected_lambda"] == selected["lambda"] and summary["head_file_sha256"] == file_digest(head_path),
            f"{teacher} 的保留分类头偏离固定留出选择。")
    head = torch.load(head_path, map_location="cpu", weights_only=True)
    shapes = {"last_linear.weight": (100, 512), "last_linear.bias": (100,)}
    require(set(head) == HEAD and all(tensor.shape == shapes[name] and tensor.dtype == torch.float32
                                     and bool(torch.isfinite(tensor).all()) for name, tensor in head.items())
            and state_digest(head) == selected["head_state_sha256"]
            and summary["native_replay_max_abs_logit_diff"] == 0.0, f"{teacher} 的分类头不符。")
    return summary, head


@torch.inference_mode()
def fit_teacher(teacher, bundle, sources, fit, held, config, device, runtime, check_time):
    """共用原尺度特征和原生 FP32 头，并用完整模型重放入选候选。"""
    path, head_path = artifact_paths(teacher)
    if path.is_file():
        summary, _ = checked_solution(teacher, sources, config)
        require(summary["runtime"] == runtime, f"{teacher} 复用的 GPU 推理设置不符。")
        return summary
    model = native_model(bundle["visible_state"]).to(device)
    batch_size = config["batch_size"]
    images = bundle["images"].to(device)
    probabilities = bundle["probabilities"].to(device)
    fit_images, held_images = images[fit], images[held]
    fit_probs, held_probs = probabilities[fit], probabilities[held]
    fit_targets, held_targets = centered_log_probabilities(fit_probs), centered_log_probabilities(held_probs)
    fit_classes, held_classes = fit_probs.argmax(1), held_probs.argmax(1)
    def pooled(batch):
        return model.avgpool(model.features(batch)).flatten(1)

    fit_features = forward_batches(pooled, fit_images, batch_size, check_time)
    held_features = forward_batches(pooled, held_images, batch_size, check_time)
    candidates = []
    best, best_head, best_logits = None, None, None
    for regularization, head in solve_weights(fit_features.cpu(), fit_targets.cpu(), config["lambdas"], config["rcond"]):
        check_time()
        model.last_linear.load_state_dict({name.removeprefix("last_linear."): tensor for name, tensor in head.items()})
        fit_logits = forward_batches(model.last_linear, fit_features, batch_size, check_time)
        held_logits = forward_batches(model.last_linear, held_features, batch_size, check_time)
        holdout = score(held_logits, held_targets, held_classes)
        holdout["historical_centered_logp_mse"] = float(centered_logp_mse(held_logits, held_probs, eps=None))
        row = {"lambda": regularization, "head_state_sha256": state_digest(head),
               "fit": score(fit_logits, fit_targets, fit_classes),
               "fit_objective": fit_objective(fit_logits, fit_targets, head, regularization),
               "holdout": holdout}
        candidates.append(row)
        if best is None or candidate_rank(row) < candidate_rank(best):
            best, best_head, best_logits = row, head, (fit_logits, held_logits)
    model.last_linear.load_state_dict({name.removeprefix("last_linear."): tensor for name, tensor in best_head.items()})
    replay_diff = max(float((forward_batches(model, subset, batch_size, check_time) - expected).abs().max())
                      for subset, expected in zip((fit_images, held_images), best_logits, strict=True))
    require(replay_diff == 0.0, f"{teacher} 完整原生模型重放与评分 logits 不同：{replay_diff:g}。")
    final_visible = {name: tensor for name, tensor in model.state_dict().items() if name not in HEAD}
    require(state_digest(final_visible) == sources["visible_sha256"], f"{teacher} 主干在拟合后发生变化。")
    check_time()
    atomic_save(best_head, head_path)
    summary = artifact_context(sources, config) | {"runtime": runtime, "candidates": candidates,
                                                  "selected_lambda": best["lambda"],
                                                  "native_replay_max_abs_logit_diff": replay_diff,
                                                  "head_file_sha256": file_digest(head_path)}
    save_json(path, summary)
    return summary


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-seconds", type=float, default=600)
    args = parser.parse_args()
    if not math.isfinite(args.max_seconds) or args.max_seconds <= 0:
        parser.error("墙钟预算必须是有限正数。")
    check_time = deadline(args.max_seconds, started)
    torch.set_num_threads(4)
    try:
        with experiment_lock():
            config = settings()
            manifest, fit, held, split_sources = historical_split(config)
            device, runtime = cuda_runtime()
            images_sha = manifest["bundles"]["old/fc_only"]["images_sha256"]
            for teacher in config["teachers"]:
                check_time()
                bundle, sources = published_bundle(teacher, manifest, split_sources)
                require(sources["images_sha256"] == images_sha, "两教师的发布图片或图序不一致。")
                summary = fit_teacher(teacher, bundle, sources, fit, held, config, device, runtime, check_time)
                print(f"E0077 {teacher} 固定岭分类头 λ={summary['selected_lambda']:g}。", flush=True)
    except (OSError, RuntimeError, KeyError, ValueError, KeyboardInterrupt) as error:
        print(f"E0077 求解中止。{error}", file=sys.stderr, flush=True)
        return 2
    finally:
        print(f"run_elapsed_seconds={time.monotonic() - started:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
