"""核验并冻结预定初末态后，统一报告官方测试的聚合结果。"""

import argparse
import fcntl
import hashlib
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

import torch

from autopaper.src.combination_training import CACHE, ROOT, exp03, seed_training, state_digest, validate_state
from autopaper.src.inputs import HEAD
from autopaper.src.query_study import BATCH_SIZE, SEEDS, STEPS, prepare_inputs, split_indices

GROUPS = {
    "E0063": ("legacy_t4", "ridge_t4", "ridge_mse_half", "ridge_mse_one"),
    "E0064": ("sgd", "sgd_clipped", "adamw"),
    "E0065": ("baseline", "g1", "g2", "winner"),
    "E0066": ("joint_sgd", "unfreeze_l2sp"),
}
REPORT = HERE / "results/official_report.json"
PROGRESS = CACHE / "E0066_official_progress.json"
TEST_COUNT = 10_000


def require(condition, subject, message):
    if not condition:
        raise ValueError(f"{subject}：{message}")


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def native_checkpoint(path, template):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    state = saved["state_dict"]
    validate_state(state, template)
    digest = state_digest(state)
    require(saved.get("state_sha256", digest) == digest, path, "状态摘要不符")
    return saved, digest


def record(experiment, seed, group, endpoint, step, digest):
    return {"experiment": experiment, "b_seed": seed, "group": group, "endpoint": endpoint,
            "step": step, "status": "complete", "state_sha256": digest}


def paired_state(state, reference, names, subject):
    require(all(torch.equal(state[name], reference[name]) for name in names), subject, "约定共享或冻结的张量不一致")


def failed_record(experiment, seed, group, folder, signature, summary):
    weights = folder / "weights"
    require(not (weights / "last.pth").exists(), folder, "数值失败组存在末步文件")
    failed = torch.load(weights / "failed.pth", map_location="cpu", weights_only=True)
    step, done, reason = summary["failed_step"], summary["steps_completed"], summary["error"]
    require(failed["signature"] == signature and failed["summary"] == summary
            and type(step) is int and type(done) is int and 1 <= step <= STEPS and done in (step - 1, step)
            and isinstance(reason, str) and bool(reason.strip()), folder, "数值失败记录不完整")
    return record(experiment, seed, group, "last", done, None) | {
        "status": "failed_nonfinite", "failed_step": step, "reason": reason,
    }


def freeze_manifest():
    """只读取公共模型、发布包及实验产物，确定整个终评批次。"""
    records, states, signatures = [], {}, []
    fit, holdout = split_indices()
    expected_split = {"fit_indices": fit.tolist(), "holdout_indices": holdout.tolist()}
    holdout_digest = state_digest({"holdout": holdout})
    ordered = torch.cat((fit, holdout))
    common_query = None
    for seed in SEEDS:
        config, model, inputs = prepare_inputs(seed)
        template = model.state_dict()
        released = inputs.initial_state()
        frozen_bn = set(inputs.task_buffers) | {name for name in inputs.task_parameters if ".bn" in name
                                               or name.startswith("bn") or ".downsample.1." in name}
        full_query = {"images": inputs.images, "probabilities": inputs.probabilities}
        query_digest = state_digest(full_query)
        ordered_digest = state_digest({name: value[ordered] for name, value in full_query.items()})
        require(common_query in (None, query_digest), seed, "发布查询跨种子不一致")
        common_query = query_digest
        initials, search = {}, {}
        for experiment, groups in GROUPS.items():
            for group in groups:
                folder = HERE.parent / experiment / "results" / f"b_seed_{seed}" / group
                summary = read_json(folder / "summary.json")
                require((folder / "history.csv").is_file(), folder, "缺少历史曲线")
                path = folder / "weights/initial.pth"
                initial, digest = native_checkpoint(path, template)
                signature = initial["signature"]
                signatures.append(json_digest(signature))
                require(signature["b_seed"] == seed, folder, "B 种子不符")
                require(signature.get("group", signature.get("recipe")) == group, folder, "分组不符")
                status = summary["status"]
                if experiment == "E0065":
                    require(status == "complete" and summary["state_sha256"] == digest, folder, "搜索未完成或摘要不符")
                    require(all(signature[key] == values for key, values in expected_split.items())
                            and signature["query_sha256"] == ordered_digest
                            and signature["initial_sha256"] == state_digest(released)
                            and (signature["population"], signature["generations"]) == (8, 6),
                            folder, "搜索划分、发布输入或预算不符")
                    stages = initial["stages"]
                    head = initial["head"]
                    require(summary["head"] == head and math.isfinite(head["mse"])
                            and head["lambda"] in (0.1, 1, 10, 100), folder, "搜索头诊断不符")
                    require(stages == summary["stages"]
                            and [stage["stage"] for stage in stages] == ([] if group == "baseline" else [1, 2, 3, 4])
                            and all(stage["mutation_evaluations"] == 48 for stage in stages),
                            folder, "搜索阶段记录不完整")
                    require(signature.get("source") == summary["source"], folder, "搜索胜者来源不符")
                    immutable = released.keys() - HEAD if group == "baseline" else (
                        inputs.task_parameters.keys() | inputs.task_buffers.keys()
                    )
                    paired_state(initial["state_dict"], released, immutable, folder)
                    search[group] = (digest, head, signature.get("source"))
                    records.append(record(experiment, seed, group, "initial", 0, digest))
                    states.setdefault(digest, path)
                    continue

                require(signature["steps"] == STEPS and signature["query_sha256"] == query_digest,
                        folder, "训练总步数或发布查询不符")
                if experiment == "E0063":
                    require(all(signature[key] == values for key, values in expected_split.items())
                            and initial["state_sha256"] == digest, folder, "训练划分或初值摘要不符")
                    if status == "complete" or "initial_sha256" in summary:
                        require(summary["initial_sha256"] == digest, folder, "训练摘要中的初值摘要不符")
                    if group == "legacy_t4":
                        paired_state(initial["state_dict"], released, HEAD | inputs.task_buffers.keys(), folder)
                        initials["legacy_backbone"] = state_digest(
                            {name: value for name, value in initial["state_dict"].items() if name not in HEAD}
                        )
                    else:
                        backbone = state_digest(
                            {name: value for name, value in initial["state_dict"].items() if name not in HEAD}
                        )
                        require(backbone == initials["legacy_backbone"], folder, "构造主干不配对")
                        require(digest == initials.setdefault("ridge_constructed", digest), folder, "岭初值不配对")
                else:
                    require(signature["holdout_sha256"] == holdout_digest and signature["initial_sha256"] == digest,
                            folder, "留出划分或初值摘要不符")
                if experiment == "E0064":
                    paired_state(initial["state_dict"], released, released.keys() - HEAD, folder)
                    require(digest == initials.setdefault("ridge_released", digest), folder, "冻结参照初值不配对")
                if experiment == "E0066":
                    require(digest == search["winner"][0], folder, "接力初值与本种子搜索胜者不一致")

                records.append(record(experiment, seed, group, "initial", 0, digest))
                states.setdefault(digest, path)
                if status == "failed_nonfinite":
                    records.append(failed_record(experiment, seed, group, folder, signature, summary))
                    continue

                require(status == "complete" and summary["steps_completed"] == STEPS, folder, "缺少已完成的第 800 步")
                last = folder / "weights/last.pth"
                final, final_digest = native_checkpoint(last, template)
                require(final["signature"] == signature and final["step"] == STEPS
                        and [row["step"] for row in final["history"]] == list(range(0, STEPS + 1, 8))
                        and final["history"][-1] == summary["final"], folder, "末步签名或留出曲线不符")
                if experiment == "E0063":
                    require(summary["final_sha256"] == final_digest and final["initial_sha256"] == digest,
                            folder, "末步摘要不符")
                if experiment == "E0064":
                    paired_state(final["state_dict"], released, inputs.task_parameters.keys() | inputs.task_buffers.keys(),
                                 folder)
                if experiment == "E0066" and group == "unfreeze_l2sp":
                    paired_state(final["state_dict"], released, frozen_bn, folder)
                records.append(record(experiment, seed, group, "last", STEPS, final_digest))
                states.setdefault(final_digest, last)

        best = min(("g1", "g2"), key=lambda group: search[group][1]["mse"])
        winner_hash, winner_head, winner_source = search["winner"]
        require(winner_source == best and (winner_hash, winner_head) == search[best][:2],
                seed, "胜出状态并非按留出 MSE 选出的生成器")
        for row in records:
            if row["b_seed"] == seed and row["experiment"] == "E0065" and row["group"] == "baseline":
                row["matches_e0064_initial"] = row["state_sha256"] == initials["ridge_released"]

    manifest = {
        "batch_size": BATCH_SIZE, "test_count": TEST_COUNT, "query_sha256": common_query,
        "records": records, "source_signatures": signatures,
    }
    return manifest, states


def checked_counts(counts, states):
    require(isinstance(counts, dict) and counts.keys() <= states.keys()
            and all(type(value) is int and 0 <= value <= TEST_COUNT for value in counts.values()),
            PROGRESS, "聚合正确数与冻结清单不符")


def final_document(manifest, counts):
    results = []
    for row in manifest["records"]:
        if row["status"] == "complete":
            correct = counts[row["state_sha256"]]
            row = row | {"correct": correct, "total": TEST_COUNT, "accuracy_pct": 100 * correct / TEST_COUNT}
        results.append(row)
    return {"manifest_sha256": json_digest(manifest), "batch_size": BATCH_SIZE, "test_count": TEST_COUNT,
            "unique_states": len(counts), "results": results}


def verify_final(manifest, states):
    document = read_json(REPORT)
    counts = {}
    for row in document["results"]:
        if row["status"] == "complete":
            digest, count = row["state_sha256"], row["correct"]
            require(counts.setdefault(digest, count) == count, REPORT, "相同原生状态对应不同正确数")
    checked_counts(counts, states)
    require(counts.keys() == states.keys() and document == final_document(manifest, counts), REPORT,
            "已有报告与预先固定的批次不一致")


def save_progress(progress):
    """以仅本用户可读的原子检查点保留未公开的聚合计数。"""
    temporary = PROGRESS.with_suffix(".tmp")
    try:
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(progress, stream, ensure_ascii=False, allow_nan=False)
        temporary.replace(PROGRESS)
    finally:
        temporary.unlink(missing_ok=True)


def evaluate(manifest, states):
    if PROGRESS.is_file():
        progress = read_json(PROGRESS)
        require(progress["manifest"] == manifest, PROGRESS, "恢复清单与预先锁定的批次不一致")
    else:
        progress = {"manifest": manifest, "counts": {}}
        save_progress(progress)
    counts = progress["counts"]
    checked_counts(counts, states)
    if counts.keys() != states.keys():
        device = torch.device("cuda")
        config, model, _ = prepare_inputs(SEEDS[0])
        seed_training(config)
        settings = exp03.read_settings(ROOT / "exp/03_topk/config.toml")
        template = model.state_dict()
        model.to(device).eval()
        images, labels = exp03.load_evaluation(settings, device)
        require(len(labels) == len(images) == TEST_COUNT, REPORT, "官方测试样本数不符")
        for digest, path in states.items():
            if digest in counts:
                continue
            checkpoint, actual = native_checkpoint(path, template)
            require(actual == digest, path, "评估加载时状态已偏离冻结清单")
            model.load_state_dict(checkpoint["state_dict"], strict=True)
            del checkpoint
            percent = exp03.evaluate(model, images, labels, BATCH_SIZE)
            counts[digest] = round(percent * TEST_COUNT / 100)
            save_progress(progress)

    checked_counts(counts, states)
    current_manifest, _ = freeze_manifest()
    require(current_manifest == manifest, REPORT, "评估期间实验产物发生变化")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    exp03.base.save_json(REPORT, final_document(manifest, counts))
    verify_final(manifest, states)
    PROGRESS.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="仅核验当前产物，使用 CPU")
    args = parser.parse_args()
    try:
        if args.verify_only:
            manifest, states = freeze_manifest()
            if PROGRESS.is_file():
                progress = read_json(PROGRESS)
                require(progress["manifest"] == manifest, PROGRESS, "已有锁定清单与当前批次不一致")
                checked_counts(progress["counts"], states)
            if REPORT.is_file():
                verify_final(manifest, states)
            print(f"批次核验通过。清单 {json_digest(manifest)}，共 {len(states)} 份独立原生状态。", flush=True)
            return 0

        CACHE.mkdir(parents=True, exist_ok=True)
        with (CACHE / "E0001.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            manifest, states = freeze_manifest()
            if REPORT.is_file():
                verify_final(manifest, states)
                PROGRESS.unlink(missing_ok=True)
            else:
                evaluate(manifest, states)
        print(f"官方测试聚合报告已核验。{REPORT}", flush=True)
    except (BlockingIOError, FileNotFoundError, KeyError, ValueError, KeyboardInterrupt) as error:
        print(f"终评中止。{error}", file=sys.stderr, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
