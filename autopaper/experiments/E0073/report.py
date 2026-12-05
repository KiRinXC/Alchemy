"""锁定 E0073 预算决策和三个实验的可信终评，导出逐种子结果。"""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import importlib
import io
import json
import math
import pickle
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Callable

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(HERE.parents[2]))

import torch

from autopaper.experiments.E0001.run import CACHE, seed_training
from autopaper.experiments.E0071.a_model import TRAIN_PATH, make_model, normalize
from autopaper.experiments.E0071.report import json_digest, save_json
from autopaper.experiments.E0071.release import require, split_indices
from autopaper.experiments.E0071.release_probe import file_digest
from autopaper.experiments.E0072.inputs import bundle_path, load_bundle, visible_template
from autopaper.src.combination_training import state_digest
from config import load_config

SEEDS = (42, 1, 2)
METHODS = ("joint_mse", "strong", "kd_t6")
BUDGETS = (1000, 2000, 4000)
CONDITIONS = (("old", "blackbox"), ("old", "top10"), ("new", "blackbox"), ("new", "bnfc"))
BATCH_SIZE = 64
TEST_COUNT = 10_000
DECISION = HERE / "results/decision.json"
METRICS = ("holdout_teacher_top1_agreement", "holdout_centered_logp_mse")
FIGURES = {
    "E0073": ("budget_recovery", "protection_comparison", "paired_blackbox_gain", "holdout_selected_recovery"),
    "E0074": ("ablation_comparison",),
    "E0075": ("protection_groups", "protected_fraction_recovery"),
}


@dataclass(frozen=True)
class Evaluation:
    folder: Path
    conditions: tuple
    budgets: tuple
    methods: tuple
    a_kinds: tuple
    load_teacher: Callable
    load_a: Callable
    load_bundle: Callable
    bundle_path: Callable
    visible_template: Callable
    decision: dict | None = None

    @property
    def experiment(self):
        return self.folder.name

    @property
    def manifest_path(self):
        return self.folder / "results/official_manifest.json"

    @property
    def report_path(self):
        return self.folder / "results/official_report.json"

    @property
    def progress_path(self):
        return CACHE / f"{self.experiment}_official_progress.json"


def read_json(path):
    return json.loads(path.read_text())


def b_name(teacher, visibility, seed, method, step):
    return f"{teacher}/{visibility}/seed_{seed}/{method}_{step}"


def a_name(teacher, kind):
    return f"a/{teacher}/{kind}"


def rank(candidates, *, fallback):
    return min(candidates, key=lambda row: (-row["holdout_agreement_count"], row["holdout_centered_logp_mse"],
                                           fallback and row["visibility"] != "blackbox",
                                           METHODS.index(row["method"])), default=None)


def selections_for(records, spec):
    """只用同预算、同教师、同种子的真实留出结果选择方法。"""
    cells = {}
    for row in records:
        if row.get("status") == "complete" and "b_seed" in row:
            key = tuple(row[name] for name in ("teacher", "visibility", "b_seed", "step"))
            cells.setdefault(key, []).append(row)
    selections = []
    for teacher, visibility in spec.conditions:
        for seed in SEEDS:
            for step in spec.budgets:
                own = cells.get((teacher, visibility, seed, step), [])
                blackbox = cells.get((teacher, "blackbox", seed, step), [])
                available = own if visibility == "blackbox" else own + blackbox
                direct = rank(own, fallback=False)
                fallback = rank(available, fallback=True)
                selections.append({
                    "teacher": teacher, "visibility": visibility, "b_seed": seed, "step": step,
                    "within_visibility": direct["name"] if direct else None,
                    "with_blackbox_option": fallback["name"] if fallback else None,
                    "within_candidate_count": len(own), "with_blackbox_candidate_count": len(available),
                })
    return selections


def e0073_decision(manifest):
    """按十二组留出教师一致张数选择统一预算和方法。"""
    by_name = {row["name"]: row for row in manifest["records"]}
    budgets = []
    for step in BUDGETS:
        rows = [row for row in manifest["selections"] if row["step"] == step]
        require(len(rows) == 12, "E0073 每档应有四种条件和三个种子。")
        details = []
        for row in rows:
            chosen = by_name.get(row["within_visibility"])
            details.append({name: row[name] for name in ("teacher", "visibility", "b_seed")} | {
                "method": chosen["method"] if chosen else None,
                "agreement_count": chosen["holdout_agreement_count"] if chosen else None,
                "available_method_count": row["within_candidate_count"],
            })
        counts = [row["agreement_count"] for row in details if row["agreement_count"] is not None]
        budgets.append({"step": step, "covered_cells": len(counts),
                        "agreement_count_sum": sum(counts) if len(counts) == 12 else None, "cells": details})
    eligible = [budget for budget in budgets if budget["agreement_count_sum"] is not None]
    require(eligible, "三个预算均缺少可比较的十二组留出记录。")
    chosen = max(eligible, key=lambda budget: (budget["agreement_count_sum"], budget["step"]))["step"]
    averages = []
    include_kd = False
    for teacher, visibility in CONDITIONS:
        methods = {}
        for method in METHODS:
            cells = [by_name[b_name(teacher, visibility, seed, method, chosen)] for seed in SEEDS]
            observed = {str(row["b_seed"]): row["holdout_agreement_count"] for row in cells
                        if row["status"] == "complete"}
            methods[method] = {"agreement_count_by_seed": observed,
                               "mean_agreement_count": mean(observed.values()) if len(observed) == 3 else None}
        kd = methods["kd_t6"]["mean_agreement_count"]
        qualifies = kd is not None and any(
            methods[method]["mean_agreement_count"] is not None and kd >= methods[method]["mean_agreement_count"]
            for method in ("joint_mse", "strong"))
        include_kd |= qualifies
        averages.append({"teacher": teacher, "visibility": visibility, "methods": methods, "kd_qualifies": qualifies})
    return {
        "experiment": "E0073", "source_manifest_sha256": json_digest(manifest),
        "step": chosen, "methods": list(METHODS if include_kd else METHODS[:2]),
        "budget_holdout_agreement": budgets, "chosen_budget_condition_method_means": averages,
    }


def read_decision():
    decision = read_json(DECISION)
    manifest = read_json(HERE / "results/official_manifest.json")
    require(decision == e0073_decision(manifest), "E0073 的留出决策与固定清单不一致。")
    return decision


def lock_decision(manifest, *, create):
    decision = e0073_decision(manifest)
    if DECISION.is_file():
        require(read_json(DECISION) == decision, "E0073 的现有决策偏离固定留出结果。")
    else:
        require(create, "缺少 E0073 固定留出决策。")
        save_json(DECISION, decision)
    return decision


def native_e0073(teacher):
    """读取 E0072 元数据已约束的 E0073 两份 A 权重。"""
    from autopaper.experiments.E0072.prepare import NEW_WEIGHT, SOURCE_PATH

    path, epoch = (SOURCE_PATH, 69) if teacher == "old" else (NEW_WEIGHT, 100)
    before = file_digest(path)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = make_model()
    model.load_state_dict(saved["state_dict"], strict=True)
    digest = state_digest(model.state_dict())
    require(saved["epoch"] == epoch and before == file_digest(path)
            and (saved.get("sha256", digest) == digest), f"A 源权重不符：{path}")
    return model.eval().requires_grad_(False), digest


def e0073_spec():
    from autopaper.experiments.E0072.prepare import checked_sources

    original_images, sources = checked_sources()

    def load_checked_bundle(teacher, visibility):
        bundle = load_bundle(teacher, visibility)
        require(torch.equal(bundle["images"], original_images)
                and torch.equal(bundle["probabilities"], sources[teacher][1]),
                "E0073 发布图或概率偏离固定的原始查询缓存。")
        return bundle

    return Evaluation(HERE, CONDITIONS, BUDGETS, METHODS, ("normal",), native_e0073,
                      lambda teacher, _: native_e0073(teacher)[0], load_checked_bundle, bundle_path, visible_template)


def holdout_metrics(saved):
    """验证末步留出指标可由对应端点的历史直接读取。"""
    step = saved["step"]
    history = saved["history"]
    summary = saved.get("summary")
    last = history[-1]
    require(last["step"] == step and (summary is None or summary["final"] == last), "端点缺少匹配的留出记录。")
    agreement, mse = (last[name] for name in METRICS)
    count = round(agreement * 100)
    require(0 <= count <= 100 and math.isclose(agreement, count / 100, abs_tol=1e-8)
            and math.isfinite(mse) and mse >= 0, "留出指标超出有效范围。")
    return count, mse


def mask_sizes(model, visible):
    """以原生 ResNet 的参数和状态字节两种口径计算实际保护量。"""
    parameters = dict(model.named_parameters())
    state = model.state_dict()
    parameter_count = sum(value.numel() for value in parameters.values())
    hidden_count = sum(value.numel() for key, value in parameters.items() if key not in visible)
    state_size = sum(value.numel() * value.element_size() for value in state.values())
    hidden_size = sum(value.numel() * value.element_size() for key, value in state.items() if key not in visible)
    return {"protected_parameters": hidden_count, "all_native_parameters": parameter_count,
            "protected_parameters_pct": 100 * hidden_count / parameter_count,
            "protected_state_bytes": hidden_size, "all_native_state_bytes": state_size,
            "protected_state_bytes_pct": 100 * hidden_size / state_size}


def checked_failure(args, path):
    """只接受训练器落盘的明确数值终止记录。"""
    from autopaper.experiments.E0073 import train

    source = args[:-1]
    while alias := train.trajectory_alias(*source[:3]):
        source = (*alias, *source[3:])
    failure = train.failed_path(*source)
    require(failure.is_file(), f"缺少端点或正式数值失败记录：{path}")
    receipt = (read_json(failure) if failure.suffix == ".json"
               else torch.load(failure, map_location="cpu", weights_only=True))
    signature = receipt["signature"]
    last = receipt["step"]
    require(type(last) is int and 0 <= last < args[-1] and receipt["failed_step"] == last + 1
            and isinstance(receipt["error"], str) and receipt["error"].strip()
            and all(signature[key] == value for key, value in zip(
                ("experiment", "teacher", "visibility", "b_seed", "method"), source)),
            f"失败记录未解释该端点缺失：{failure}")
    return {"status": "failed_nonfinite", "steps_completed": last, "failure_sha256": file_digest(failure),
            "failure_reason": receipt["error"]}


def source_label(path):
    return path.relative_to(HERE.parent).as_posix()


def freeze_manifest(spec, check_time):
    """使用分离的可信端和 B 发布包，锁定可复现的完整评测清单。"""
    from autopaper.experiments.E0073 import train

    fit, held = split_indices()
    require(fit.shape == (400,) and held.shape == (100,)
            and torch.equal(torch.cat((fit, held)).sort().values, torch.arange(500)), "固定查询划分未隔离。")
    by_condition = {}
    a_rows = []
    common_images = None
    for teacher in dict.fromkeys(teacher for teacher, _ in spec.conditions):
        model, teacher_sha = spec.load_teacher(teacher)
        trusted_state = model.state_dict()
        require(state_digest(trusted_state) == teacher_sha, f"A 状态摘要不符：{teacher}")
        teacher_probs = None
        for ref, visibility in spec.conditions:
            if ref != teacher:
                continue
            path = spec.bundle_path(teacher, visibility)
            before = file_digest(path)
            bundle = spec.load_bundle(teacher, visibility)
            visible, meta = bundle["visible_state"], bundle["metadata"]
            require(meta["teacher_sha256"] == teacher_sha and visible.keys() == spec.visible_template(visibility).keys()
                    and all(torch.equal(tensor, trusted_state[name]) for name, tensor in visible.items())
                    and file_digest(path) == before, f"发布包和 A 权重或遮罩不符：{path}")
            if common_images is None:
                common_images = bundle["images"]
            if teacher_probs is None:
                teacher_probs = bundle["probabilities"]
            require(torch.equal(bundle["images"], common_images) and torch.equal(bundle["probabilities"], teacher_probs),
                    f"查询图序或同一 A 的概率不一致：{path}")
            by_condition[teacher, visibility] = meta | mask_sizes(model, visible) | {
                "file_sha256": before, "visible_tensor_count": len(visible),
                "query_sha256": state_digest({"images": bundle["images"], "probabilities": bundle["probabilities"]}),
            }
        for kind in spec.a_kinds:
            scored = model if kind == "normal" else spec.load_a(teacher, kind)
            a_rows.append({"name": a_name(teacher, kind), "teacher": teacher, "a_kind": kind, "status": "complete",
                           "state_sha256": state_digest(scored.state_dict()), "teacher_sha256": teacher_sha})
        del model, scored, trusted_state

    records = a_rows
    trajectories = []
    batch_hashes = {}
    for seed in SEEDS:
        batches = train.batches_for(load_config(seed=seed, b_ratio="0.01"), fit)
        require(len(batches) == BUDGETS[-1] and torch.isin(torch.cat(batches), fit).all(),
                f"B seed {seed} 的批次包含留出行。")
        batch_hashes[seed] = (train.batch_digest(batches[:1000]), train.batch_digest(batches))
    for teacher, visibility in spec.conditions:
        condition = by_condition[teacher, visibility]
        for seed in SEEDS:
            joint_initial = None
            for method in spec.methods:
                previous_history = []
                for step in spec.budgets:
                    check_time()
                    args = spec.experiment, teacher, visibility, seed, method, step
                    path = train.endpoint_path(*args)
                    row = {"name": b_name(*args[1:]), "teacher": teacher, "visibility": visibility, "b_seed": seed,
                           "method": method, "step": step}
                    if not path.is_file():
                        records.append(row | checked_failure(args, path))
                        continue
                    before = file_digest(path)
                    model, saved = train.load_endpoint(*args)
                    signature, history = saved["signature"], saved["history"]
                    require(saved["step"] == step and state_digest(model.state_dict()) == saved["state_sha256"]
                            and signature["query_sha256"] == condition["query_sha256"]
                            and signature["b_seed"] == seed and file_digest(path) == before,
                            f"端点的权重、种子或查询与固定条件不符：{path}")
                    expected = {"visible_sha256": condition["visible_sha256"],
                                "teacher_sha256": condition["teacher_sha256"]}
                    for key, value in expected.items():
                        if key in signature:
                            require(signature[key] == value, f"端点状态来源不符：{path} 的 {key}")
                    prefix = signature.get("prefix_batch_order_sha256", signature["batch_order_sha256"])
                    expected_prefix, expected_full = batch_hashes[seed]
                    require(prefix == expected_prefix
                            and ("prefix_batch_order_sha256" not in signature
                                 or signature["batch_order_sha256"] == expected_full),
                            f"固定种子的训练批次指纹不符：{path}")
                    if method == "joint_mse":
                        joint_initial = signature["initial_state_sha256"]
                    elif method == "kd_t6" and joint_initial is not None:
                        require(signature["initial_state_sha256"] == joint_initial,
                                f"Joint 与 KD 未共享同种子原生初值：{path}")
                    require(history[:len(previous_history)] == previous_history
                            and all(r1["step"] < r2["step"] for r1, r2 in zip(history, history[1:])),
                            f"多预算端点未共享同一轨迹：{path}")
                    previous_history = history
                    count, mse = holdout_metrics(saved)
                    records.append(row | {
                        "status": "complete", "checkpoint": source_label(path), "checkpoint_sha256": before,
                        "state_sha256": saved["state_sha256"],
                        "holdout_agreement_count": count, "holdout_centered_logp_mse": mse,
                        "initial_state_sha256": signature["initial_state_sha256"],
                        "prefix_batch_order_sha256": prefix, "batch_order_sha256": signature["batch_order_sha256"],
                    })
                    del model, saved
                for item in previous_history:
                    trajectories.append({"teacher": teacher, "visibility": visibility, "b_seed": seed, "method": method,
                                         "step": item["step"], **{metric: item[metric] for metric in METRICS}})
    expected_a = len({teacher for teacher, _ in spec.conditions}) * len(spec.a_kinds)
    expected = expected_a + len(spec.conditions) * len(SEEDS) * len(spec.methods) * len(spec.budgets)
    require(len(records) == len({row["name"] for row in records}) == expected, "终评端点数量不符。")
    return {
        "experiment": spec.experiment, "conditions": [list(condition) for condition in spec.conditions],
        "methods": list(spec.methods), "budgets": list(spec.budgets), "b_seeds": list(SEEDS),
        "decision_sha256": json_digest(spec.decision) if spec.decision else None,
        "query_partition_sha256": state_digest({"fit": fit, "held": held}),
        "query_fit_rows": len(fit), "query_holdout_rows": len(held),
        "selection_rule": ["higher_logged_holdout_agreement_count", "lower_logged_holdout_centered_logp_mse",
                           "prefer_blackbox_when_allowed", *METHODS],
        "bundles": {"/".join(key): bundle for key, bundle in by_condition.items()},
        "test_count": TEST_COUNT, "batch_size": BATCH_SIZE, "test_order": "official_file_order",
        "a_stripping": ("stateless_unit_affine_current_batch_stats_separate_from_train"
                        if "strip" in spec.a_kinds else None),
        "evaluator_sha256": file_digest(Path(__file__)), "records": records,
        "selections": selections_for(records, spec), "holdout_history": trajectories,
    }


def verified_manifest(spec, check_time, *, create):
    manifest = freeze_manifest(spec, check_time)
    if spec.manifest_path.is_file():
        require(read_json(spec.manifest_path) == manifest, "复核清单与既有端点或查询选模不一致。")
    else:
        require(create, "尚未锁定终评清单。")
        save_json(spec.manifest_path, manifest)
    if spec.experiment == "E0073":
        lock_decision(manifest, create=create)
    return manifest


def checkpoint_model(spec, row):
    """逐端点重新加载锁定状态，避免将全部模型同时驻留。"""
    from autopaper.experiments.E0073 import train

    if "a_kind" in row:
        model = spec.load_a(row["teacher"], row["a_kind"])
    else:
        args = spec.experiment, row["teacher"], row["visibility"], row["b_seed"], row["method"], row["step"]
        path = train.endpoint_path(*args)
        require(source_label(path) == row["checkpoint"] and file_digest(path) == row["checkpoint_sha256"],
                f"终评检查点的来源或文件改变：{path}")
        model, _ = train.load_endpoint(*args)
        require(file_digest(path) == row["checkpoint_sha256"], f"终评读取时检查点变化：{path}")
    require(state_digest(model.state_dict()) == row["state_sha256"], f"终评模型偏离锁定状态：{row['name']}")
    return model.requires_grad_(False)


def checked_progress(spec, manifest):
    if not spec.progress_path.is_file():
        return None
    progress = read_json(spec.progress_path)
    validate_progress(manifest, progress)
    return progress


def validate_progress(manifest, progress):
    expected = [row["name"] for row in manifest["records"] if row["status"] == "complete"]
    counts = progress["correct"]
    require(progress["manifest_sha256"] == json_digest(manifest)
            and list(counts) == expected[:len(counts)]
            and all(type(value) is int and 0 <= value <= TEST_COUNT for value in counts.values())
            and isinstance(progress["test_sha256"], str) and len(progress["test_sha256"]) == 64,
            "终评恢复计数与锁定清单不符。")


@torch.inference_mode()
def evaluate(spec, manifest, check_time):
    require(read_json(spec.manifest_path) == manifest, "读取官方标签前的固定清单不一致。")
    if spec.experiment == "E0073":
        lock_decision(manifest, create=False)
    complete = [row for row in manifest["records"] if row["status"] == "complete"]
    progress = checked_progress(spec, manifest)
    if progress is not None and len(progress["correct"]) == len(complete):
        return progress
    check_time()
    seed_training(load_config(seed=42))
    device = torch.device("cuda")
    raw = TRAIN_PATH.with_name("test").read_bytes()
    test_sha256 = hashlib.sha256(raw).hexdigest()
    if progress is None:
        progress = {"manifest_sha256": json_digest(manifest), "test_sha256": test_sha256, "correct": {}}
    require(test_sha256 == progress["test_sha256"], "恢复时官方测试数据已变更。")
    payload = pickle.loads(raw, encoding="latin1")
    images = torch.from_numpy(payload["data"]).reshape(-1, 3, 32, 32)
    labels = torch.tensor(payload["fine_labels"], dtype=torch.long)
    require(images.dtype == torch.uint8 and images.shape == (TEST_COUNT, 3, 32, 32)
            and labels.shape == (TEST_COUNT,) and bool(((0 <= labels) & (labels < 100)).all()),
            "官方测试文件的样本数或格式不符。")
    del payload, raw
    images, labels = normalize(images.to(device)), labels.to(device)
    for row in complete[len(progress["correct"]):]:
        check_time()
        model = checkpoint_model(spec, row).to(device)
        correct = torch.zeros((), dtype=torch.long, device=device)
        finite = torch.ones((), dtype=torch.bool, device=device)
        for start in range(0, TEST_COUNT, BATCH_SIZE):
            check_time()
            logits = model(images[start:start + BATCH_SIZE])
            finite.logical_and_(torch.isfinite(logits).all())
            correct.add_(logits.argmax(1).eq(labels[start:start + BATCH_SIZE]).sum())
        require(bool(finite), f"官方终评出现非有限值：{row['name']}")
        progress["correct"][row["name"]] = int(correct)
        save_json(spec.progress_path, progress)
        print(f"{spec.experiment} 终评 {len(progress['correct'])}/{len(complete)}，{row['name']}", flush=True)
        del model
    return progress


def matched_mean(values):
    """三种子完整时报告预定均值，缺失时保留观测均值和覆盖。"""
    observed = [value for value in values if value is not None]
    return {"seed_coverage": len(observed), "observed_seed_mean": mean(observed) if observed else None,
            "three_seed_mean": mean(observed) if len(observed) == len(SEEDS) else None}


def compare_reuse(spec, manifest, correct, test_sha):
    """统一终评后复核跨实验引用的相同模型。"""
    sources = {}
    result = []
    for row in manifest["records"]:
        checkpoint = row.get("checkpoint")
        if not checkpoint:
            continue
        origin = checkpoint.split("/", 1)[0]
        if origin == spec.experiment or not origin.startswith("E"):
            continue
        if origin not in sources:
            path = spec.folder.parent / origin / "results/official_report.json"
            report = read_json(path) if path.is_file() else None
            if report and report.get("test_sha256"):
                require(report["test_sha256"] == test_sha, f"{origin} 官方报告的测试文件摘要不匹配。")
            sources[origin] = {candidate["state_sha256"]: candidate["correct"] for candidate in report["results"]
                               if candidate.get("correct") is not None} if report else {}
        old_count = sources[origin].get(row["state_sha256"])
        result.append({"name": row["name"], "origin": origin, "correct": correct[row["name"]],
                       "source_correct": old_count, "counts_match": old_count == correct[row["name"]]
                       if old_count is not None else None})
    return result


def final_document(spec, manifest, progress):
    correct = progress["correct"]
    require(len(correct) == sum(row["status"] == "complete" for row in manifest["records"]),
            "正式报告缺少成功端点的官方计数。")
    results = []
    for row in manifest["records"]:
        count = correct.get(row["name"])
        results.append(row | {"correct": count, "total": TEST_COUNT if count is not None else None,
                              "accuracy_pct": 100 * count / TEST_COUNT if count is not None else None})
    by_name = {row["name"]: row for row in results}
    selections = []
    for row in manifest["selections"]:
        selected = row.copy()
        for mode in ("within_visibility", "with_blackbox_option"):
            candidate = by_name.get(row[mode], {})
            for key in ("accuracy_pct", "method", "visibility", "holdout_agreement_count", "holdout_centered_logp_mse"):
                selected[f"{mode}_{key}"] = candidate.get(key)
        selections.append(selected)
    by_selection = {(row["teacher"], row["visibility"], row["b_seed"], row["step"]): row for row in selections}
    for row in selections:
        baseline = by_selection[row["teacher"], "blackbox", row["b_seed"], row["step"]]
        for mode in ("within_visibility", "with_blackbox_option"):
            key = f"{mode}_accuracy_pct"
            row[f"{mode}_blackbox_gap_pp"] = (row[key] - baseline[key]
                                            if row[key] is not None and baseline[key] is not None else None)
    summary = []
    size_keys = ("protected_parameters", "all_native_parameters", "protected_parameters_pct",
                 "protected_state_bytes", "all_native_state_bytes", "protected_state_bytes_pct")
    for teacher, visibility in spec.conditions:
        sizes = {key: manifest["bundles"][f"{teacher}/{visibility}"][key] for key in size_keys}
        teacher_scores = {f"a_{kind}_accuracy_pct": by_name[a_name(teacher, kind)]["accuracy_pct"] for kind in spec.a_kinds}
        for step in spec.budgets:
            for series in (*spec.methods, "within_visibility", "with_blackbox_option"):
                values, baselines = [], []
                for seed in SEEDS:
                    if series in spec.methods:
                        values.append(by_name[b_name(teacher, visibility, seed, series, step)]["accuracy_pct"])
                        baselines.append(by_name[b_name(teacher, "blackbox", seed, series, step)]["accuracy_pct"])
                    else:
                        key = f"{series}_accuracy_pct"
                        values.append(by_selection[teacher, visibility, seed, step][key])
                        baselines.append(by_selection[teacher, "blackbox", seed, step][key])
                gaps = [score - bb if score is not None and bb is not None else None
                        for score, bb in zip(values, baselines, strict=True)]
                summary.append({"teacher": teacher, "visibility": visibility, "step": step, "series": series,
                                **teacher_scores, **sizes, **matched_mean(values),
                                **{f"seed_{seed}_accuracy_pct": value for seed, value in zip(SEEDS, values)},
                                **{f"blackbox_{key}": value for key, value in matched_mean(baselines).items()},
                                **{f"gap_pp_{key}": value for key, value in matched_mean(gaps).items()},
                                **{f"seed_{seed}_blackbox_gap_pp": value for seed, value in zip(SEEDS, gaps)}})
    student_rows = [row for row in results if "b_seed" in row]
    a_rows = [row for row in results if "a_kind" in row]
    return {"experiment": spec.experiment, "manifest_sha256": json_digest(manifest),
            "test_sha256": progress["test_sha256"], "test_count": TEST_COUNT,
            "coverage": {"expected_b_endpoints": len(student_rows), "completed_b_endpoints": sum(
                row["status"] == "complete" for row in student_rows), "a_endpoints": len(a_rows)},
            "results": results, "selections": selections, "summary": summary,
            "reuse_checks": compare_reuse(spec, manifest, correct, progress["test_sha256"])}


def csv_content(rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def export_tables(spec, manifest, report, *, verify):
    tables = {
        "per_seed.csv": report["results"], "selections.csv": report["selections"],
        "summary.csv": report["summary"], "holdout_history.csv": manifest["holdout_history"],
        "reuse_checks.csv": report["reuse_checks"],
    }
    for filename, rows in tables.items():
        if not rows:
            continue
        path = spec.report_path.parent / filename
        content = csv_content(rows)
        if verify:
            require(path.read_text() == content, f"导出表与锁定的报告不一致：{path}")
        else:
            temporary = path.with_suffix(".csv.tmp")
            try:
                temporary.write_text(content)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)


def verify_report(spec, manifest, *, tables):
    document = read_json(spec.report_path)
    progress = {"manifest_sha256": document["manifest_sha256"], "test_sha256": document["test_sha256"],
                "correct": {row["name"]: row["correct"] for row in document["results"] if row["correct"] is not None}}
    validate_progress(manifest, progress)
    require(document == final_document(spec, manifest, progress), "正式报告的计数、选择或汇总偏离清单。")
    if tables:
        export_tables(spec, manifest, document, verify=True)
    return document


def verify_figures(spec):
    for stem in FIGURES[spec.experiment]:
        path = spec.report_path.parent / f"{stem}.pdf"
        with path.open("rb") as stream:
            require(stream.read(5) == b"%PDF-" and path.stat().st_size > 100, f"缺少有效图件：{path}")


def run(spec_factory):
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--lock-only", action="store_true", help="仅用 CPU 核验并落盘清单与适用的决策")
    mode.add_argument("--verify-only", action="store_true", help="仅用 CPU 复核清单及现有报告与表")
    parser.add_argument("--max-seconds", type=float, default=3600)
    args = parser.parse_args()
    if not math.isfinite(args.max_seconds) or args.max_seconds <= 0:
        parser.error("墙钟预算必须是有限正数。")

    def check_time():
        if time.monotonic() - started >= args.max_seconds:
            raise TimeoutError("到达墙钟预算。")

    torch.set_num_threads(4)
    try:
        spec = spec_factory()
        if args.verify_only:
            manifest = verified_manifest(spec, check_time, create=False)
            checked_progress(spec, manifest)
            if spec.report_path.is_file():
                verify_report(spec, manifest, tables=True)
                verify_figures(spec)
            print(f"{spec.experiment} CPU 已核验固定清单及现有报告，清单 {json_digest(manifest)}。", flush=True)
            return 0
        CACHE.mkdir(parents=True, exist_ok=True)
        with (CACHE / "E0001.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            manifest = verified_manifest(spec, check_time, create=True)
            print(f"{spec.experiment} 固定清单 {json_digest(manifest)}，共 {len(manifest['records'])} 项。", flush=True)
            if args.lock_only:
                return 0
            if not spec.report_path.is_file():
                progress = evaluate(spec, manifest, check_time)
                save_json(spec.report_path, final_document(spec, manifest, progress))
            report = verify_report(spec, manifest, tables=False)
            export_tables(spec, manifest, report, verify=False)
            importlib.import_module(f"autopaper.experiments.{spec.experiment}.plots").main()
            verify_figures(spec)
            spec.progress_path.unlink(missing_ok=True)
            print(f"{spec.experiment} 已核验官方报告、导出表及图件。", flush=True)
    except (OSError, KeyError, ValueError, KeyboardInterrupt) as error:
        print(f"终评中止。{error}", file=sys.stderr, flush=True)
        return 2
    finally:
        print(f"run_elapsed_seconds={time.monotonic() - started:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(run(e0073_spec))
