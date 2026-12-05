"""先锁定 400/100 留出选择，再可信终评两份选定的原生岭模型。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import math
import pickle
import sys
import time
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(HERE.parents[2]))

import torch

from autopaper.experiments.E0071.a_model import TRAIN_PATH, normalize
from autopaper.experiments.E0077 import solve

MANIFEST = solve.RESULTS / "official_manifest.json"
REPORT = solve.RESULTS / "official_report.json"
PROGRESS = solve.RESULTS / "official_progress.json.tmp"
REFERENCE_REPORT = solve.REFERENCE / "official_report.json"
HISTORICAL_VISIBILITIES = ("blackbox", "fc_only")
STEP = 4000


def ridge_name(teacher):
    return f"{teacher}/fc_only/ridge"


def holdout_order(row, priority):
    mse = row.get("historical_holdout_centered_logp_mse", row["holdout_centered_logp_mse"])
    return -row["holdout_agreement_count"], mse, priority.index(row["method"])


def historical_cells(reference, config):
    """只从 E0075 的预评估清单读取真实轨迹和留出选模。"""
    methods = config["combo_tie_priority"][:-1]
    solve.require(reference["methods"] == methods and reference["b_seeds"] == config["seeds"]
                  and reference["budgets"] == [STEP], "E0075 的三配方、真实种子或 4000 步口径不符。")
    records = {row["name"]: row for row in reference["records"]}
    selection_index = {(row["teacher"], row["visibility"], row["b_seed"]): row for row in reference["selections"]}
    historical = []
    selections = []
    for teacher in config["teachers"]:
        row = records[f"a/{teacher}/normal"]
        teacher_sha = reference["bundles"][f"{teacher}/fc_only"]["teacher_sha256"]
        solve.require(row["status"] == "complete" and row["teacher_sha256"] == row["state_sha256"] == teacher_sha,
                      f"{teacher} 的 E0075 A 端点来源不符。")
        historical.append(row)
        for visibility in HISTORICAL_VISIBILITIES:
            for seed in config["seeds"]:
                candidates = [records[f"{teacher}/{visibility}/seed_{seed}/{method}_{STEP}"] for method in methods]
                for method, item in zip(methods, candidates, strict=True):
                    count, mse = item["holdout_agreement_count"], item["holdout_centered_logp_mse"]
                    solve.require(item["status"] == "complete"
                                  and (item["teacher"], item["visibility"], item["b_seed"], item["method"], item["step"])
                                  == (teacher, visibility, seed, method, STEP) and type(count) is int
                                  and 0 <= count <= config["holdout_count"] and math.isfinite(mse) and mse >= 0,
                                  f"E0075 候选的历史留出记录不符：{item['name']}")
                selection = selection_index[teacher, visibility, seed]
                best = min(candidates, key=lambda row: holdout_order(row, methods))
                solve.require(selection["step"] == STEP and selection["within_candidate_count"] == len(candidates)
                              and selection["within_visibility"] == best["name"], "历史组内留出选择不符。")
                historical.extend(candidates)
                selections.append({"teacher": teacher, "visibility": visibility, "b_seed": seed, "name": best["name"]})
    return historical, selections


def freeze(check_time):
    """固定两份岭头和逐种子组合选择，构造过程中只读取 E0075 留出清单。"""
    config = solve.settings()
    reference, fit, held, split_sources = solve.historical_split(config)
    historical, selections = historical_cells(reference, config)
    ridge, combo = [], []
    runtime = None
    for teacher in config["teachers"]:
        check_time()
        bundle, sources = solve.published_bundle(teacher, reference, split_sources)
        solve.require(sources["images_sha256"] == reference["bundles"]["old/fc_only"]["images_sha256"],
                      "两教师的 500 张发布图或图序不一致。")
        summary, head = solve.checked_solution(teacher, sources, config)
        if runtime is None:
            runtime = summary["runtime"]
        solve.require(summary["runtime"] == runtime, "两个已求解分类头的推理口径不符。")
        row = min(summary["candidates"], key=solve.candidate_rank)
        summary_path, head_path = solve.artifact_paths(teacher)
        candidate = {
            "name": ridge_name(teacher), "teacher": teacher, "visibility": "fc_only", "method": "ridge",
            "lambda": row["lambda"], "fit_agreement_count": row["fit"]["agreement_count"],
            "fit_centered_logp_mse": row["fit"]["centered_logp_mse"],
            "holdout_agreement_count": row["holdout"]["agreement_count"],
            "holdout_centered_logp_mse": row["holdout"]["centered_logp_mse"],
            "historical_holdout_centered_logp_mse": row["holdout"]["historical_centered_logp_mse"],
            "model_state_sha256": solve.state_digest(bundle["visible_state"] | head),
            "head": head_path.relative_to(solve.ROOT).as_posix(), "head_file_sha256": summary["head_file_sha256"],
            "head_state_sha256": row["head_state_sha256"],
            "candidates": summary_path.relative_to(solve.ROOT).as_posix(),
            "candidates_file_sha256": solve.file_digest(summary_path), "sources": sources,
        }
        ridge.append(candidate)
        for seed in config["seeds"]:
            options = [row for row in historical if row["teacher"] == teacher and row.get("visibility") == "fc_only"
                       and row["b_seed"] == seed] + [candidate]
            best = min(options, key=lambda row: holdout_order(row, config["combo_tie_priority"]))
            mse = best.get("historical_holdout_centered_logp_mse", best["holdout_centered_logp_mse"])
            combo.append({"teacher": teacher, "b_seed": seed, "name": best["name"], "method": best["method"],
                          "candidates": [row["name"] for row in options],
                          "holdout_agreement_count": best["holdout_agreement_count"],
                          "holdout_comparison_centered_logp_mse": mse})
    return {"experiment": HERE.name, "settings": config, "torch_runtime": runtime,
            "query_sources": split_sources, "query_fit_rows": fit.tolist(), "query_holdout_rows": held.tolist(),
            "test_count": solve.TEST_COUNT, "test_order": "official_file_order", "historical_step": STEP,
            "official_endpoints": ridge, "historical_endpoints": historical, "historical_selections": selections,
            "combo_selections": combo, "historical_report": REFERENCE_REPORT.relative_to(solve.ROOT).as_posix(),
            "evaluator_sha256": solve.file_digest(Path(__file__))}


def locked_manifest(check_time, *, create):
    manifest = freeze(check_time)
    if MANIFEST.is_file():
        solve.require(solve.read_json(MANIFEST) == manifest, "当前端点或留出选择与已锁定清单不一致。")
    else:
        solve.require(create, "还没有预锁定的官方评估清单。")
        solve.save_json(MANIFEST, manifest)
    return manifest


def historical_report(manifest):
    """在选择已锁定后核验历史官方参照，按原始正确张数引用成绩。"""
    historical = solve.read_json(REFERENCE_REPORT)
    solve.require(historical["experiment"] == "E0075"
                  and historical["manifest_sha256"] == manifest["query_sources"]["e0075_manifest_sha256"]
                  and historical["test_count"] == manifest["test_count"], "E0075 历史官方报告脱离原固定清单。")
    results = {row["name"]: row for row in historical["results"]}
    rows = []
    for record in manifest["historical_endpoints"]:
        row = results[record["name"]]
        count = row["correct"]
        solve.require(all(row[key] == value for key, value in record.items()) and type(count) is int
                      and row["total"] == solve.TEST_COUNT and 0 <= count <= solve.TEST_COUNT
                      and row["accuracy_pct"] == 100 * count / solve.TEST_COUNT,
                      f"E0075 历史结果不符合预定参照：{row['name']}")
        rows.append(row)
    return {"results": rows, "test_sha256": historical["test_sha256"],
            "report_sha256": solve.json_digest(historical)}


def checked_progress(manifest, reference, progress, *, finished=False):
    expected = [row["name"] for row in manifest["official_endpoints"]]
    counts = progress["correct"]
    solve.require(progress["manifest_sha256"] == solve.json_digest(manifest)
                  and progress["test_sha256"] == reference["test_sha256"]
                  and list(counts) == expected[:len(counts)]
                  and (not finished or len(counts) == len(expected))
                  and all(type(count) is int and 0 <= count <= solve.TEST_COUNT for count in counts.values()),
                  "终评计数与锁定清单或官方测试文件摘要不符。")


@torch.inference_mode()
def evaluate(manifest, reference, check_time):
    """仅评价预锁定的两份岭模型，逐个保存官方正确张数。"""
    solve.require(solve.read_json(MANIFEST) == manifest, "读取官方文件前的锁定清单有变更。")
    progress = (solve.read_json(PROGRESS) if PROGRESS.is_file() else
                {"manifest_sha256": solve.json_digest(manifest), "test_sha256": reference["test_sha256"], "correct": {}})
    checked_progress(manifest, reference, progress)
    remaining = manifest["official_endpoints"][len(progress["correct"]):]
    if not remaining:
        return progress
    check_time()
    device, runtime = solve.cuda_runtime()
    solve.require(runtime == manifest["torch_runtime"], "可信终评的 CUDA 口径与岭留出评分不符。")
    raw = TRAIN_PATH.with_name("test").read_bytes()
    solve.require(hashlib.sha256(raw).hexdigest() == progress["test_sha256"], "官方测试文件与 E0075 的摘要不同。")
    payload = pickle.loads(raw, encoding="latin1")
    images = torch.from_numpy(payload["data"]).reshape(-1, 3, 32, 32)
    labels = torch.tensor(payload["fine_labels"], dtype=torch.long)
    solve.require(images.dtype == torch.uint8 and images.shape == (solve.TEST_COUNT, 3, 32, 32)
                  and labels.shape == (solve.TEST_COUNT,) and bool(((0 <= labels) & (labels < 100)).all()),
                  "官方测试文件的样本数、形状或标签范围不符。")
    del payload, raw
    images, labels = normalize(images.to(device)), labels.to(device)
    old_manifest, _, _, split_sources = solve.historical_split(manifest["settings"])
    for row in remaining:
        teacher = row["teacher"]
        bundle, sources = solve.published_bundle(teacher, old_manifest, split_sources)
        _, head = solve.checked_solution(teacher, sources, manifest["settings"])
        solve.require(sources == row["sources"] and solve.state_digest(bundle["visible_state"] | head)
                      == row["model_state_sha256"], f"终评重建的原生状态变更：{teacher}")
        model = solve.native_model(bundle["visible_state"], head).to(device)
        logits = solve.forward_batches(model, images, manifest["settings"]["batch_size"], check_time)
        progress["correct"][row["name"]] = int(logits.argmax(1).eq(labels).sum())
        solve.save_json(PROGRESS, progress)
        print(f"E0077 完成 {teacher} 岭头官方终评。", flush=True)
        del model, logits
    return progress


def accuracy(count):
    return 100 * count / solve.TEST_COUNT


def assemble(manifest, reference, progress):
    """把历史真实种子、单一岭头及逐种子组合按不同统计口径汇总。"""
    checked_progress(manifest, reference, progress, finished=True)
    ridge = [row | {"correct": progress["correct"][row["name"]], "total": solve.TEST_COUNT,
                    "accuracy_pct": accuracy(progress["correct"][row["name"]]), "source": "E0077_official"}
             for row in manifest["official_endpoints"]]
    historical = [row | {"source": "E0075_official"} for row in reference["results"]]
    by_name = {row["name"]: row for row in historical + ridge}

    def finish_selection(row):
        picked = by_name[row["name"]]
        return row | {key: picked[key] for key in ("method", "correct", "total", "accuracy_pct", "source",
                                                    "holdout_agreement_count", "holdout_centered_logp_mse")}

    selections = [finish_selection(row) for row in manifest["historical_selections"]]
    combo = [finish_selection(row) for row in manifest["combo_selections"]]
    summary = []
    methods = manifest["settings"]["combo_tie_priority"][:-1]
    seeds = manifest["settings"]["seeds"]
    for teacher in manifest["settings"]["teachers"]:
        a = by_name[f"a/{teacher}/normal"]
        head = by_name[ridge_name(teacher)]
        summary.extend([single_summary(teacher, "A", a, a), single_summary(teacher, "ridge", head, a)])
        for visibility in HISTORICAL_VISIBILITIES:
            for method in methods:
                rows = [by_name[f"{teacher}/{visibility}/seed_{seed}/{method}_{STEP}"] for seed in seeds]
                summary.append(seed_summary(teacher, visibility, method, rows, a))
            rows = [row for row in selections if (row["teacher"], row["visibility"]) == (teacher, visibility)]
            summary.append(seed_summary(teacher, visibility, "within_visibility", rows, a))
        rows = [row for row in combo if row["teacher"] == teacher]
        summary.append(seed_summary(teacher, "fc_only", "combo_holdout_selection", rows, a))
    return {"experiment": HERE.name, "manifest_sha256": progress["manifest_sha256"],
            "test_sha256": progress["test_sha256"], "test_count": solve.TEST_COUNT,
            "historical_report": manifest["historical_report"], "historical_report_sha256": reference["report_sha256"],
            "results": historical + ridge, "historical_selections": selections, "combo_selections": combo,
            "summary": summary}


def single_summary(teacher, series, row, a):
    pct = row["accuracy_pct"]
    return {"teacher": teacher, "visibility": "fc_only" if series == "ridge" else None, "series": series,
            "single_accuracy_pct": pct, "single_correct": row["correct"], "three_seed_mean_pct": None,
            "distinct_endpoints": 1, "ridge_heads": int(series == "ridge"), "ridge_selected_seeds": None,
            "selected_lambda": row.get("lambda"), "a_accuracy_pct": a["accuracy_pct"],
            "gap_to_a_pp": pct - a["accuracy_pct"]}


def seed_summary(teacher, visibility, series, rows, a):
    scores = {f"seed_{row['b_seed']}_accuracy_pct": row["accuracy_pct"] for row in rows}
    selected = sum(row["method"] == "ridge" for row in rows)
    average = mean(scores.values())
    return {"teacher": teacher, "visibility": visibility, "series": series, "single_accuracy_pct": None,
            "three_seed_mean_pct": average, "distinct_endpoints": len({row["name"] for row in rows}),
            "ridge_heads": int(selected > 0), "ridge_selected_seeds": selected, "a_accuracy_pct": a["accuracy_pct"],
            "gap_to_a_pp": average - a["accuracy_pct"], **scores}


def candidate_table(manifest):
    rows = []
    for endpoint in manifest["official_endpoints"]:
        path = solve.ROOT / endpoint["candidates"]
        solve.require(solve.file_digest(path) == endpoint["candidates_file_sha256"], "候选表偏离预锁定记录。")
        for row in solve.read_json(path)["candidates"]:
            rows.append({"teacher": endpoint["teacher"], "lambda": row["lambda"],
                         "selected": row["lambda"] == endpoint["lambda"],
                         **{f"{subset}_{key}": value for subset in ("fit", "holdout", "fit_objective")
                            for key, value in row[subset].items()}})
    return rows


def export_tables(manifest, report, *, verify):
    per_seed = [row for row in report["results"] if "b_seed" in row]
    per_seed = [{"series": row["method"], **row} for row in per_seed]
    per_seed.extend({"series": "within_visibility", **row} for row in report["historical_selections"])
    per_seed.extend({"series": "combo_holdout_selection", "visibility": "fc_only", **row}
                    for row in report["combo_selections"])
    per_seed_fields = ("teacher", "visibility", "b_seed", "series", "method", "name", "source", "correct", "total",
                       "accuracy_pct", "holdout_agreement_count", "holdout_centered_logp_mse",
                       "holdout_comparison_centered_logp_mse")
    tables = {"summary": report["summary"], "per_seed": [{key: row.get(key) for key in per_seed_fields} for row in per_seed],
              "ridge_candidates": candidate_table(manifest)}
    for stem, rows in tables.items():
        path = solve.RESULTS / f"{stem}.csv"
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        content = stream.getvalue()
        if verify:
            solve.require(path.read_text(encoding="utf-8") == content, f"导出表与终评结果不符：{path}")
        else:
            temporary = path.with_suffix(".csv.tmp")
            try:
                temporary.write_text(content, encoding="utf-8")
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)


def checked_report(manifest, reference):
    report = solve.read_json(REPORT)
    official = {row["name"]: row["correct"] for row in report["results"] if row["source"] == "E0077_official"}
    progress = {"manifest_sha256": report["manifest_sha256"], "test_sha256": report["test_sha256"], "correct": official}
    solve.require(report == assemble(manifest, reference, progress), "官方报告与锁定判据或来源不一致。")
    if PROGRESS.is_file():
        solve.require(solve.read_json(PROGRESS) == progress, "恢复记录与已生成的官方报告不一致。")
    return report


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--lock-only", action="store_true", help="只在 CPU 上固定两份岭头及组合选择")
    mode.add_argument("--verify-only", action="store_true", help="只在 CPU 上复核现有清单、结果和表")
    parser.add_argument("--max-seconds", type=float, default=600)
    args = parser.parse_args()
    if not math.isfinite(args.max_seconds) or args.max_seconds <= 0:
        parser.error("墙钟预算必须是有限正数。")
    check_time = solve.deadline(args.max_seconds, started)
    torch.set_num_threads(4)
    try:
        with solve.experiment_lock():
            manifest = locked_manifest(check_time, create=not args.verify_only)
            print(f"E0077 固定清单 {solve.json_digest(manifest)}，共两份新的官方评测端点。", flush=True)
            if args.lock_only:
                return 0
            if args.verify_only and not REPORT.is_file() and not PROGRESS.is_file():
                return 0
            reference = historical_report(manifest)
            if not REPORT.is_file():
                if args.verify_only:
                    checked_progress(manifest, reference, solve.read_json(PROGRESS))
                    return 0
                progress = evaluate(manifest, reference, check_time)
                solve.save_json(REPORT, assemble(manifest, reference, progress))
            report = checked_report(manifest, reference)
            export_tables(manifest, report, verify=args.verify_only)
            from autopaper.experiments.E0077 import plots

            if not args.verify_only:
                plots.draw(report)
            plots.verify()
            if not args.verify_only:
                PROGRESS.unlink(missing_ok=True)
            print("E0077 已核验官方报告、表和图。", flush=True)
    except (OSError, RuntimeError, KeyError, ValueError, KeyboardInterrupt) as error:
        print(f"E0077 终评中止。{error}", file=sys.stderr, flush=True)
        return 2
    finally:
        print(f"run_elapsed_seconds={time.monotonic() - started:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
