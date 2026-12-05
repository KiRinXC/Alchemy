"""锁定硬标签留出选择，并统一评测全部完整的 4000 步端点。"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import math
import pickle
import sys
import time
from itertools import product
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))

import tomli
import torch

from autopaper.experiments.E0073 import report as evaluator
from autopaper.experiments.E0073.report import file_digest, json_digest, read_json, require, save_json
from autopaper.experiments.E0071.a_model import TRAIN_PATH, normalize

RESULTS = HERE / "results"
HARD_MANIFEST = RESULTS / "hard_manifest.json"
SOFT_MANIFEST = RESULTS / "soft_fusion_manifest.json"
REPORT = RESULTS / "official_report.json"
PROGRESS = evaluator.CACHE / "E0078_official_progress.json"
SCHEMES = {"T": ("E0073", "old", "top10", 6172), "O": ("E0074", "E6", "bnfc", 5971)}
CONDITIONS = tuple(f"{scheme}-{access}" for scheme in SCHEMES for access in ("BB", "PUB"))
METHODS = ("joint_ce", "strong_ce_1x", "strong_ce_10x")
SEEDS = evaluator.SEEDS
STEP = 4000
LANDMARKS = (1000, 2000, 4000)
SELECTED = ("within_visibility", "with_blackbox_option")
COUNT = evaluator.TEST_COUNT
RULE = (
    "holdout_agreement_count_desc",
    "holdout_ce_asc",
    "fallback_blackbox_first",
    "method_priority",
)


def reference(path):
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": file_digest(path)}


def historical_manifests():
    """锁定历史清单和准确率引用路径，不读取历史正式成绩。"""
    references = {}
    partition = images = None
    for scheme, (experiment, teacher, pub, _) in SCHEMES.items():
        base = HERE.parent / experiment / "results"
        path = base / "official_manifest.json"
        manifest = read_json(path)
        require(manifest["experiment"] == experiment and STEP in manifest["budgets"]
                and tuple(manifest["methods"]) == evaluator.METHODS and tuple(manifest["b_seeds"]) == SEEDS
                and manifest["test_count"] == COUNT and manifest["batch_size"] == evaluator.BATCH_SIZE
                and manifest["test_order"] == "official_file_order"
                and (manifest["query_fit_rows"], manifest["query_holdout_rows"]) == (400, 100),
                f"{experiment} 历史终评协议不一致。")
        if partition is None:
            partition = manifest["query_partition_sha256"]
            images = manifest["bundles"][f"{teacher}/blackbox"]["images_sha256"]
        require(manifest["query_partition_sha256"] == partition
                and all(manifest["bundles"][f"{teacher}/{access}"]["images_sha256"] == images
                        for access in ("blackbox", pub)), f"{experiment} 查询图片或划分不一致。")
        references[scheme] = {"manifest": reference(path), "manifest_sha256": json_digest(manifest),
                              "report": (base / "official_report.json").relative_to(ROOT).as_posix(),
                              "teacher": teacher, "publication": pub,
                              **{key: manifest["bundles"][f"{teacher}/{pub}"][key]
                                 for key in ("protected_parameters", "all_native_parameters")}}
    return references, partition, images


def candidate_name(condition, seed, method):
    return f"{condition}/seed_{seed}/{method}_{STEP}"


def select(candidates, *, fallback):
    return min(candidates, key=lambda row: (-row["holdout_agreement_count"], row["holdout_ce"],
                                            fallback and row["visibility"] != "blackbox",
                                            METHODS.index(row["method"])), default=None)


def selections_for(records):
    rows = []
    for condition, seed in product(CONDITIONS, SEEDS):
        own = [row for row in records if row["condition"] == condition and row["b_seed"] == seed
               and row["status"] == "complete"]
        fallback = own if condition.endswith("-BB") else own + [
            row for row in records if row["condition"] == condition.replace("-PUB", "-BB")
            and row["b_seed"] == seed and row["status"] == "complete"
        ]
        direct, combined = select(own, fallback=False), select(fallback, fallback=True)
        rows.append({"condition": condition, "b_seed": seed, "step": STEP,
                     "within_visibility": direct["name"] if direct else None,
                     "with_blackbox_option": combined["name"] if combined else None,
                     "within_candidate_count": len(own), "with_blackbox_candidate_count": len(fallback)})
    return rows


def checked_hard_manifest():
    manifest = read_json(HARD_MANIFEST)
    require(manifest["experiment"] == HERE.name and manifest["step"] == STEP
            and tuple(manifest["conditions"]) == CONDITIONS and tuple(manifest["methods"]) == METHODS
            and tuple(manifest["b_seeds"]) == SEEDS and tuple(manifest["selection_rule"]) == RULE
            and [row["name"] for row in manifest["records"]] == [
                candidate_name(*args) for args in product(CONDITIONS, SEEDS, METHODS)]
            and manifest["selections"] == selections_for(manifest["records"]),
            "硬标签清单的端点或留出选择不一致。")
    return manifest


def checked_fusion(manifest):
    fusion = read_json(SOFT_MANIFEST)
    require(fusion["hard_manifest_sha256"] == json_digest(manifest), "软接口融合清单与硬标签清单不一致。")
    return json_digest(fusion)


def validate_progress(manifest, fusion_sha, test_sha, progress, *, finished=False):
    expected = [row["name"] for row in manifest["records"] if row["status"] == "complete"]
    counts = progress["correct"]
    require(progress["manifest_sha256"] == json_digest(manifest)
            and progress["soft_fusion_manifest_sha256"] == fusion_sha and progress["test_sha256"] == test_sha
            and list(counts) == expected[:len(counts)] and (not finished or len(counts) == len(expected))
            and all(type(value) is int and 0 <= value <= COUNT for value in counts.values()),
            "正式评测恢复计数与锁定规则不符。")


def historical_results(manifest):
    """在双清单锁定之后，从历史正式报告按原始正确张数引用。"""
    entries, sources, test_sha = {}, {}, None
    for scheme, (experiment, teacher, pub, teacher_correct) in SCHEMES.items():
        locked = manifest["historical_sources"][scheme]
        path = ROOT / locked["manifest"]["path"]
        require(reference(path) == locked["manifest"], f"历史清单变化：{path}")
        historical = read_json(path)
        path = ROOT / locked["report"]
        ref = reference(path)
        report = read_json(path)
        require(ref == reference(path) and report["experiment"] == experiment and report["test_count"] == COUNT
                and report["manifest_sha256"] == locked["manifest_sha256"] == json_digest(historical),
                f"{experiment} 正式计数未对应原锁定清单。")
        if test_sha is None:
            test_sha = report["test_sha256"]
        require(report["test_sha256"] == test_sha, "历史官方测试文件不一致。")
        by_name = {row["name"]: row for row in report["results"]}
        locked_by_name = {row["name"]: row for row in historical["records"]}
        official_teacher = by_name[evaluator.a_name(teacher, "normal")]
        require(official_teacher["correct"] == teacher_correct and official_teacher["total"] == COUNT,
                f"{experiment} 原生 A 正确张数变更。")
        source = {"experiment": experiment, "teacher": teacher, "publication": pub,
                  "teacher_correct": teacher_correct, "report": ref,
                  "selection": "historical_locked_soft_holdout",
                  "hidden_parameters": locked["protected_parameters"],
                  "total_parameters": locked["all_native_parameters"]}
        sources[scheme] = source
        choices = {(row["visibility"], row["b_seed"]): row for row in historical["selections"]
                   if row["teacher"] == teacher and row["step"] == STEP}
        for access, seed, series in product(("blackbox", pub), SEEDS, (*evaluator.METHODS, *SELECTED)):
            name = (choices[access, seed][series] if series in SELECTED else
                    evaluator.b_name(teacher, access, seed, series, STEP))
            row = by_name[name] if name is not None else {}
            if row:
                count = row["correct"]
                require(all(row[key] == value for key, value in locked_by_name[name].items())
                        and (row["teacher"], row["b_seed"], row["step"]) == (teacher, seed, STEP)
                        and ((row["status"] == "complete" and type(count) is int and 0 <= count <= COUNT
                              and row["total"] == COUNT and row["accuracy_pct"] == 100 * count / COUNT)
                             or (row["status"] != "complete" and count is None and row["total"] is None
                                 and row["accuracy_pct"] is None)), f"历史原始记录不一致：{name}")
            bb_or_pub = "BB" if access == "blackbox" else "PUB"
            entries[f"{scheme}-{bb_or_pub}", series, seed] = row
    return entries, sources, test_sha


def percentage(count):
    return None if count is None else 100 * count / COUNT


def difference(a, b):
    return None if a is None or b is None else a - b


def aggregate(rows, metrics):
    """保留种子覆盖，任何缺失都不填造三种子均值。"""
    output = {}
    for metric in metrics:
        observed = [row[metric] for row in rows if row[metric] is not None]
        n = len(observed)
        output.update({f"{metric}_n": n,
                       f"{metric}_observed_mean": mean(observed) if n else None,
                       f"{metric}_mean": mean(observed) if n == len(SEEDS) else None,
                       f"{metric}_sample_sd": stdev(observed) if n > 1 else None})
    return output


def series_rows(entries, methods, interface, sources):
    per_seed, summary, contrasts, contrast_summary = [], [], [], []
    for series in (*methods, *SELECTED):
        indexed = {}
        for scheme, seed in product(SCHEMES, SEEDS):
            bb, pub = (entries[f"{scheme}-{access}", series, seed] for access in ("BB", "PUB"))
            bb_count, pub_count = bb.get("correct"), pub.get("correct")
            gap = difference(pub_count, bb_count)
            row = {"interface": interface, "scheme": scheme, "series": series, "b_seed": seed,
                   "source_experiment": sources[scheme]["experiment"], "A_correct": sources[scheme]["teacher_correct"],
                   "BB_correct": bb_count, "PUB_correct": pub_count, "G_correct_delta": gap,
                   "BB_pct": percentage(bb_count), "PUB_pct": percentage(pub_count), "G_pp": percentage(gap),
                   **{f"{access}_{field}": result.get(field) for access, result in (("BB", bb), ("PUB", pub))
                      for field in ("name", "method", "visibility", "status")}}
            per_seed.append(row)
            indexed[scheme, seed] = row
        for scheme in SCHEMES:
            group = [indexed[scheme, seed] for seed in SEEDS]
            summary.append({"interface": interface, "scheme": scheme, "series": series,
                            **aggregate(group, ("BB_pct", "PUB_pct", "G_pp"))})
        group = []
        for seed in SEEDS:
            t, o = indexed["T", seed], indexed["O", seed]
            delta_b = difference(t["PUB_correct"], o["PUB_correct"])
            delta_g = difference(t["G_correct_delta"], o["G_correct_delta"])
            group.append({"interface": interface, "series": series, "b_seed": seed,
                          "delta_B_correct": delta_b, "delta_G_correct": delta_g,
                          "delta_B_pp": percentage(delta_b), "delta_G_pp": percentage(delta_g)})
        contrasts.extend(group)
        contrast_summary.append({"interface": interface, "series": series,
                                 **aggregate(group, ("delta_B_pp", "delta_G_pp"))})
    return per_seed, summary, contrasts, contrast_summary


def validate_history(history, through, interval):
    require([row["step"] for row in history] == list(range(0, through + 1, interval)),
            "轨迹的留出打点步数不一致。")
    for row in history:
        for subset, count in (("fit", 400), ("holdout", 100)):
            agreement, ce = row[f"{subset}_agreement_count"], row[f"{subset}_ce"]
            require(type(agreement) is int and 0 <= agreement <= count and math.isfinite(ce) and ce >= 0,
                    f"轨迹第 {row['step']} 步的 {subset} 计分非法。")


def freeze_hard(check_time):
    from autopaper.experiments.E0078 import inputs, train

    historical, partition, images = historical_manifests()
    config_path = HERE / "config.toml"
    with config_path.open("rb") as stream:
        config = tomli.load(stream)
    require((tuple(config["conditions"]), tuple(config["seeds"]), tuple(config["methods"]),
             tuple(config["endpoints"]), config["steps"], config["batch_size"],
             config["fit_count"], config["holdout_count"])
            == (CONDITIONS, SEEDS, METHODS, LANDMARKS, STEP, evaluator.BATCH_SIZE, 400, 100),
            "硬标签训练与评测的固定设置偏离协议。")
    release = RESULTS / "release_sources.json"
    release_ref = reference(release)
    prepared = read_json(release)
    require(prepared["query_partition_sha256"] == partition, "可信制备记录的划分与历史发布不一致。")
    bundles, records, history = {}, [], []
    for condition in CONDITIONS:
        teacher, visibility = inputs.CONDITIONS[condition]
        scheme = condition[0]
        locked = historical[scheme]
        expected = read_json(ROOT / locked["manifest"]["path"])["bundles"][
            f"{locked['teacher']}/{visibility}"]
        bundle = inputs.load_bundle(condition)
        metadata = bundle["metadata"]
        require(metadata["teacher_sha256"] == expected["teacher_sha256"]
                and metadata["images_sha256"] == images == expected["images_sha256"]
                and metadata["visible_sha256"] == expected["visible_sha256"],
                f"{condition} 的教师、图片或可见权重偏离历史发布。")
        path = inputs.bundle_path(condition)
        bundle_ref = reference(path)
        published = prepared["sources"][condition]
        require(all(published[key] == value for key, value in metadata.items())
                and published["hard_bundle"] == bundle_ref["path"]
                and published["hard_bundle_sha256"] == bundle_ref["sha256"]
                and metadata["split_sha256"] == partition
                and published["source_probability_sha256"] == expected["probabilities_sha256"]
                and published["source_file_sha256"] == expected["file_sha256"]
                and published["protected_parameters"] == expected["protected_parameters"]
                and published["all_native_parameters"] == expected["all_native_parameters"],
                f"{condition} 发布包与可信制备记录不一致。")
        bundles[condition] = bundle_ref | {"metadata": metadata}
        for seed, method in product(SEEDS, METHODS):
            check_time()
            args = condition, seed, method
            row = {"name": candidate_name(*args), "condition": condition, "teacher": teacher,
                   "visibility": visibility, "b_seed": seed, "method": method, "step": STEP}
            summary = read_json(train.output_path(*args) / "summary.json")
            step = summary["steps_completed"]
            status = summary["status"]
            initial_failure = False
            require(status in ("complete", "numerical_failure"),
                    f"轨迹未完成，不可锁定：{row['name']}。")
            if status == "complete":
                require(step == summary["target_step"] == STEP, f"轨迹提前终止：{row['name']}。")
                path = train.endpoint_path(*args, STEP)
                checkpoint = reference(path)
                model, saved = train.load_endpoint(*args, STEP, bundle=bundle)
                del model
                require(reference(path) == checkpoint and summary["state_sha256"] == saved["state_sha256"]
                        and summary["final"] == saved["history"][-1],
                        f"轨迹端点与摘要不一致：{row['name']}。")
                logits = saved["holdout_logits"]
                labels = bundle["teacher_class_ids"][bundle["holdout_positions"]]
                count = int(logits.argmax(1).eq(labels).sum())
                ce = torch.nn.functional.cross_entropy(logits, labels).item()
                require(logits.shape == (100, 100) and logits.dtype == torch.float32
                        and bool(torch.isfinite(logits).all())
                        and count == saved["history"][-1]["holdout_agreement_count"]
                        and math.isclose(ce, saved["history"][-1]["holdout_ce"], rel_tol=1e-5, abs_tol=1e-6),
                        f"最终留出 logits 与计分不一致：{row['name']}。")
                row.update(checkpoint=checkpoint["path"], checkpoint_sha256=checkpoint["sha256"],
                           state_sha256=saved["state_sha256"], **saved["history"][-1])
            else:
                path = train.failed_path(*args)
                checkpoint = reference(path)
                saved = torch.load(path, weights_only=True, map_location="cpu")
                *_, expected_signature = train.prepare(*args, bundle=bundle)
                initial_failure = step == saved["failed_step"] == 0 and not saved["history"]
                require(reference(path) == checkpoint and saved["signature"] == expected_signature
                        and saved["step"] == step < STEP and summary["failed_step"] == saved["failed_step"]
                        and (initial_failure or saved["failed_step"] == step + 1)
                        and summary["error"] == saved["error"]
                        and summary["final"] == (saved["history"][-1] if saved["history"] else None)
                        and isinstance(saved["error"], str) and bool(saved["error"]),
                        f"数值失败凭据与轨迹不一致：{row['name']}。")
                row.update(failure_checkpoint=checkpoint["path"], failure_sha256=checkpoint["sha256"],
                           failure_reason=saved["error"])
            signature = saved["signature"]
            row.update(status=status, steps_completed=step, initial_state_sha256=signature["initial_state_sha256"],
                       batch_order_sha256=signature["batch_order_sha256"])
            if not initial_failure:
                validate_history(saved["history"], step, train.SCORE_EVERY)
            history.extend({key: row[key] for key in ("name", "condition", "b_seed", "method", "status")}
                           | item for item in saved["history"])
            records.append(row)
            del saved
        for seed in SEEDS:
            peers = [row for row in records if row["condition"] == condition and row["b_seed"] == seed]
            require(len({row["batch_order_sha256"] for row in peers}) == 1
                    and len({row["initial_state_sha256"] for row in peers if row["method"] != "joint_ce"}) == 1,
                    f"{condition} 种子 {seed} 的批序或 Strong 配方初始化不一致。")
    for seed in SEEDS:
        require(len({row["batch_order_sha256"] for row in records if row["b_seed"] == seed}) == 1,
                f"种子 {seed} 的批序在四个条件中不一致。")
    for scheme in SCHEMES:
        require(bundles[f"{scheme}-BB"]["metadata"]["labels_sha256"]
                == bundles[f"{scheme}-PUB"]["metadata"]["labels_sha256"], f"{scheme} 同教师的两组硬标签不一致。")
    require(reference(release) == release_ref, "可信制备记录在锁定期间发生变化。")
    return {"experiment": HERE.name, "step": STEP, "conditions": list(CONDITIONS), "b_seeds": list(SEEDS),
            "methods": list(METHODS), "selection_rule": list(RULE), "test_count": COUNT,
            "test_order": "official_file_order", "test_batch_size": evaluator.BATCH_SIZE,
            "query_partition_sha256": partition, "images_sha256": images,
            "release_sources": release_ref, "config": reference(config_path),
            "evaluator": reference(Path(__file__).resolve()), "bundles": bundles,
            "historical_sources": historical, "records": records, "selections": selections_for(records),
            "history": history}


@torch.inference_mode()
def evaluate(manifest, fusion_sha, test_sha, check_time):
    """只有两份锁定清单均有效时才接触官方测试数据。"""
    from autopaper.experiments.E0078 import inputs, train

    require(checked_hard_manifest() == manifest and checked_fusion(manifest) == fusion_sha,
            "读取官方标签前锁定清单已发生变化。")
    progress = read_json(PROGRESS) if PROGRESS.is_file() else {
        "manifest_sha256": json_digest(manifest), "soft_fusion_manifest_sha256": fusion_sha,
        "test_sha256": test_sha, "correct": {},
    }
    validate_progress(manifest, fusion_sha, test_sha, progress)
    eligible = [row for row in manifest["records"] if row["status"] == "complete"]
    remaining = eligible[len(progress["correct"]):]
    if not remaining:
        return progress
    check_time()
    evaluator.seed_training(evaluator.load_config(seed=42))
    device = torch.device("cuda")
    raw = TRAIN_PATH.with_name("test").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == test_sha, "官方测试文件与历史终评的摘要不一致。")
    payload = pickle.loads(raw, encoding="latin1")
    images = torch.from_numpy(payload["data"]).reshape(-1, 3, 32, 32)
    labels = torch.tensor(payload["fine_labels"], dtype=torch.long)
    require(images.dtype == torch.uint8 and images.shape == (COUNT, 3, 32, 32)
            and labels.shape == (COUNT,) and bool(((0 <= labels) & (labels < 100)).all()),
            "官方测试集样本数、形状或标签范围不一致。")
    del payload, raw
    images, labels = normalize(images.to(device)), labels.to(device)
    last_condition, bundle = None, None
    for row in remaining:
        check_time()
        condition = row["condition"]
        if condition != last_condition:
            path = inputs.bundle_path(condition)
            expected = manifest["bundles"][condition]
            bundle = inputs.load_bundle(condition)
            require(reference(path) == {key: expected[key] for key in ("path", "sha256")}
                    and bundle["metadata"] == expected["metadata"], f"{condition} 的发布包变化。")
            last_condition = condition
        args = condition, row["b_seed"], row["method"], STEP
        path = train.endpoint_path(*args)
        expected = {"path": row["checkpoint"], "sha256": row["checkpoint_sha256"]}
        require(reference(path) == expected, f"官方评测的端点变化：{row['name']}")
        model, saved = train.load_endpoint(*args, bundle=bundle)
        require(saved["state_sha256"] == row["state_sha256"] and reference(path) == expected,
                f"评测加载时端点状态出现变化：{row['name']}")
        del saved
        model = model.to(device).requires_grad_(False)
        correct = torch.zeros((), dtype=torch.long, device=device)
        finite = torch.ones((), dtype=torch.bool, device=device)
        for start in range(0, COUNT, evaluator.BATCH_SIZE):
            check_time()
            end = start + evaluator.BATCH_SIZE
            logits = model(images[start:end])
            finite.logical_and_(torch.isfinite(logits).all())
            correct.add_(logits.argmax(1).eq(labels[start:end]).sum())
        require(bool(finite), f"官方评测出现非有限输出：{row['name']}")
        progress["correct"][row["name"]] = int(correct)
        save_json(PROGRESS, progress)
        print(f"E0078 已统一评测 {len(progress['correct'])}/{len(eligible)}：{row['name']}", flush=True)
        del model, logits
    return progress


def assemble(manifest, fusion_sha, progress, historical, sources, test_sha):
    validate_progress(manifest, fusion_sha, test_sha, progress, finished=True)
    records = []
    for row in manifest["records"]:
        count = progress["correct"].get(row["name"])
        records.append(row | {"correct": count, "total": COUNT if count is not None else None,
                              "accuracy_pct": percentage(count)})
    by_name = {row["name"]: row for row in records}
    entries = {(row["condition"], row["method"], row["b_seed"]): row for row in records}
    entries.update({(row["condition"], series, row["b_seed"]): by_name.get(row[series], {})
                    for row in manifest["selections"] for series in SELECTED})
    hard_sources = {scheme: {"experiment": HERE.name, "teacher_correct": source["teacher_correct"]}
                    for scheme, source in sources.items()}
    hard_tables = series_rows(entries, METHODS, "hard", hard_sources)
    soft_tables = series_rows(historical, evaluator.METHODS, "soft_historical", sources)
    document = {"experiment": HERE.name, "manifest_sha256": progress["manifest_sha256"],
            "soft_fusion_manifest_sha256": fusion_sha, "test_sha256": test_sha, "test_count": COUNT,
            "results": records, "selections": manifest["selections"],
            "historical_sources": sources,
            "reference_note": "软接口沿用 E0073/E0074 的 4000 步端点及原留出规则；硬接口沿用相同图片、教师、可见设置和官方测试顺序。命中软融合候选的计分另见融合报告。",
            "g_definition": "PUB_pct - BB_pct within seed",
            "delta_b_definition": "T-PUB_pct - O-PUB_pct within seed",
            "delta_g_definition": "T-G_pp - O-G_pp within seed",
            **{key: hard + soft for key, hard, soft in zip(
                ("per_seed", "summary", "contrasts_per_seed", "contrasts"), hard_tables, soft_tables, strict=True)}}
    document["hard_main_table"] = hard_selection_table(document, "within_visibility")
    document["hard_blackbox_fallback_table"] = hard_selection_table(document, "with_blackbox_option")
    document["soft_hard_reference"] = soft_hard_reference(document)
    return document


def scheme_info(scheme, source):
    hidden, total = source["hidden_parameters"], source["total_parameters"]
    return {"scheme": scheme, "teacher": source["teacher"], "publication": source["publication"],
            "hidden_parameters": hidden, "total_parameters": total, "hidden_parameters_pct": 100 * hidden / total,
            "teacher_correct": source["teacher_correct"], "teacher_accuracy_pct": percentage(source["teacher_correct"])}


def hard_selection_table(document, series):
    """把教师、保护规模与选法后 B 的统计并列。"""
    return [scheme_info(row["scheme"], document["historical_sources"][row["scheme"]])
            | {"step": STEP, **{key: value for key, value in row.items() if key != "interface"}}
            for row in document["summary"] if row["interface"] == "hard" and row["series"] == series]


def soft_hard_reference(report):
    """并排给出两种接口共用的选择策略，标明软结果的历史出处。"""
    index = {(row["interface"], row["scheme"], row["series"]): row for row in report["summary"]}
    rows = []
    for scheme, series in product(SCHEMES, SELECTED):
        source = report["historical_sources"][scheme]
        row = scheme_info(scheme, source) | {"series": series, "step": STEP,
               "historical_soft_source": source["report"]["path"],
               "historical_soft_note": "历史端点与原留出选择；扩展软接口选择另见融合报告。",
               "hard_source": REPORT.relative_to(ROOT).as_posix()}
        for interface in ("soft_historical", "hard"):
            summary = index[interface, scheme, series]
            row.update({f"{interface}_{metric}_{stat}": summary[f"{metric}_{stat}"]
                        for metric, stat in product(("BB_pct", "PUB_pct", "G_pp"), ("n", "mean", "sample_sd"))})
        rows.append(row)
    return rows


def export_tables(manifest, report, *, verify):
    history = manifest["history"]
    tables = {key: report[key] for key in ("per_seed", "summary", "contrasts_per_seed", "contrasts")}
    tables.update(fixed_4000=report["results"], selections=report["selections"], hard_learning_history=history,
                  **{key: report[key] for key in ("hard_main_table", "hard_blackbox_fallback_table",
                                                 "soft_hard_reference")},
                  hard_metrics_1k_2k_4k=[row for row in history if row["step"] in LANDMARKS])
    for name, rows in tables.items():
        path = RESULTS / f"{name}.csv"
        content = evaluator.csv_content(rows)
        if verify:
            require(path.read_text() == content, f"导出表不符合固定端点与计数：{path}")
        else:
            temporary = path.with_suffix(".csv.tmp")
            try:
                temporary.write_text(content, encoding="utf-8")
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--lock-only", action="store_true", help="只在 CPU 预锁硬端点和留出选择")
    mode.add_argument("--verify-only", action="store_true", help="只在 CPU 复核锁定清单及正式结果")
    parser.add_argument("--max-seconds", type=float, default=3600)
    args = parser.parse_args()
    if not math.isfinite(args.max_seconds) or args.max_seconds <= 0:
        parser.error("墙钟预算须为有限正数。")

    def check_time():
        if time.monotonic() - started >= args.max_seconds:
            raise TimeoutError("到达墙钟预算。")

    from autopaper.experiments.E0078 import plots

    torch.set_num_threads(4)
    try:
        if args.verify_only:
            require(REPORT.is_file(), "缺少 E0078 正式报告，无法复核。")
        evaluator.CACHE.mkdir(parents=True, exist_ok=True)
        with (evaluator.CACHE / "E0001.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.lock_only or args.verify_only:
                manifest = freeze_hard(check_time)
                if HARD_MANIFEST.is_file():
                    require(checked_hard_manifest() == manifest, "已锁定清单与现有端点或来源不一致。")
                else:
                    require(args.lock_only, "缺少预先锁定的硬标签清单。")
                    save_json(HARD_MANIFEST, manifest)
                print(f"E0078 固定 {len(manifest['records'])} 条硬标签轨迹，{json_digest(manifest)}。", flush=True)
                if args.lock_only:
                    return 0
            else:
                manifest = checked_hard_manifest()
                require(manifest["evaluator"] == reference(Path(__file__).resolve())
                        and manifest["config"] == reference(HERE / "config.toml"), "配置或评测器偏离预锁清单。")

            fusion_sha = checked_fusion(manifest)
            historical, sources, test_sha = historical_results(manifest)
            if REPORT.is_file():
                report = read_json(REPORT)
                progress = {"manifest_sha256": report["manifest_sha256"],
                            "soft_fusion_manifest_sha256": report["soft_fusion_manifest_sha256"],
                            "test_sha256": report["test_sha256"],
                            "correct": {row["name"]: row["correct"] for row in report["results"]
                                        if row["correct"] is not None}}
                require(assemble(manifest, fusion_sha, progress, historical, sources, test_sha) == report,
                        "已生成的正式报告与锁定端点或历史计数不符。")
            else:
                progress = evaluate(manifest, fusion_sha, test_sha, check_time)
                report = assemble(manifest, fusion_sha, progress, historical, sources, test_sha)
                save_json(REPORT, report)
            if PROGRESS.is_file():
                require(read_json(PROGRESS) == progress, "恢复计数与正式报告不一致。")
            export_tables(manifest, report, verify=args.verify_only)
            if not args.verify_only:
                plots.render(RESULTS, manifest, report)
                PROGRESS.unlink(missing_ok=True)
            plots.verify(RESULTS)
            print("E0078 已核验官方计分、配对表和图件。", flush=True)
    except (OSError, RuntimeError, KeyError, ValueError, KeyboardInterrupt) as error:
        print(f"E0078 评测中止。{error}", file=sys.stderr, flush=True)
        return 2
    finally:
        print(f"run_elapsed_seconds={time.monotonic() - started:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
