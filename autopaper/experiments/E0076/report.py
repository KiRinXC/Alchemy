"""在独立终评前锁定 E7 端点，按相同种子与 E0074 做 2×2 对照。"""

import argparse
import fcntl
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import tomli
import torch

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(HERE.parents[2]))

from autopaper.experiments.E0073 import report as evaluator
from autopaper.experiments.E0073.report import file_digest, json_digest, read_json, require, save_json
from autopaper.experiments.E0076.train_b import TEACHER, VISIBILITIES, trajectory_engine
from autopaper.src.combination_training import state_digest

CELLS = (
    ("E7", "original", "ce"),
    ("E6", "original", "full"),
    ("E2", "reparameterized", "ce"),
    ("E5", "reparameterized", "full"),
)
METHODS = evaluator.METHODS
SEEDS = evaluator.SEEDS
STEP = 4000
SERIES = (*METHODS, "within_visibility", "with_blackbox_option")
METRICS = ("a_accuracy_pct", "blackbox_accuracy_pct", "bnfc_accuracy_pct", "g_pp")
DELTA_FIELDS = dict(zip(METRICS, ("a_delta_pp", "blackbox_delta_pp", "bnfc_delta_pp", "g_delta_pp"), strict=True))
CONTRASTS = {
    "E7_minus_E6": {"E7": 1, "E6": -1},
    "add_losses_original": {"E6": 1, "E7": -1},
    "add_losses_reparameterized": {"E5": 1, "E2": -1},
    "reparameterize_ce": {"E2": 1, "E7": -1},
    "reparameterize_full": {"E5": 1, "E6": -1},
    "interaction": {"E5": 1, "E2": -1, "E6": -1, "E7": 1},
}
HISTORY = HERE.parent / "E0074" / "results"


def file_reference(path):
    return {"path": path.relative_to(HERE.parents[2]).as_posix(), "file_sha256": file_digest(path)}


def spec():
    """读取本轮配置，检查训练入口与已锁定的历史配方一致。"""
    from autopaper.experiments.E0076 import inputs, prepare
    from autopaper.experiments.E0076.train_a import OUTPUT

    with (HERE / "config.toml").open("rb") as stream:
        config = tomli.load(stream)
    decision = evaluator.read_decision()
    require((config["teacher"], tuple(config["seeds"]), tuple(config["visibilities"]),
             tuple(config["methods"]), config["steps"], config["fit_count"], config["holdout_count"])
            == (TEACHER, SEEDS, VISIBILITIES, METHODS, STEP, 400, 100)
            and (decision["step"], tuple(decision["methods"])) == (STEP, METHODS),
            "E0076 的 B 配置或 E0073 的历史决策与固定比较不符。")
    conditions = tuple((TEACHER, visibility) for visibility in VISIBILITIES)
    evaluation = evaluator.Evaluation(
        HERE, conditions, (STEP,), METHODS, ("normal",),
        prepare.load_teacher, lambda teacher, _: prepare.load_teacher(teacher)[0],
        inputs.load_bundle, inputs.bundle_path, inputs.visible_template, decision,
    )
    return evaluation, OUTPUT / "weights/last.pth"


def historical_sources():
    """核验历史计数的原始清单及冻结选择，不重新运行历史模型。"""
    manifest_path = HISTORY / "official_manifest.json"
    report_path = HISTORY / "official_report.json"
    refs = {"manifest": file_reference(manifest_path), "report": file_reference(report_path),
            "figure": file_reference(HISTORY / "ablation_comparison.pdf"),
            "training_decision": file_reference(evaluator.DECISION)}
    manifest, report = read_json(manifest_path), read_json(report_path)
    require(refs["manifest"] == file_reference(manifest_path) and refs["report"] == file_reference(report_path),
            "历史清单或历史报告在读取期间发生变化。")
    require(manifest["experiment"] == report["experiment"] == "E0074"
            and manifest["budgets"] == [STEP] and manifest["methods"] == list(METHODS)
            and manifest["b_seeds"] == list(SEEDS)
            and manifest["test_count"] == report["test_count"] == evaluator.TEST_COUNT
            and report["manifest_sha256"] == json_digest(manifest),
            "E0074 已锁定结果的比较口径不一致。")
    progress = {"manifest_sha256": report["manifest_sha256"], "test_sha256": report["test_sha256"],
                "correct": {row["name"]: row["correct"] for row in report["results"] if row["correct"] is not None}}
    evaluator.validate_progress(manifest, progress)
    expected = []
    for row in manifest["records"]:
        count = progress["correct"].get(row["name"])
        expected.append(row | {"correct": count, "total": evaluator.TEST_COUNT if count is not None else None,
                               "accuracy_pct": 100 * count / evaluator.TEST_COUNT if count is not None else None})
    conditions = tuple(map(tuple, manifest["conditions"]))
    for teacher in ("E0", "E2", "E5", "E6"):
        require(all((teacher, visibility) in conditions for visibility in VISIBILITIES),
                f"E0074 历史清单缺少 {teacher} 的两种发布。")
    selection_spec = SimpleNamespace(conditions=conditions, budgets=(STEP,))
    require(report["results"] == expected
            and len(progress["correct"]) == sum(row["status"] == "complete" for row in manifest["records"])
            and manifest["selections"] == evaluator.selections_for(manifest["records"], selection_spec),
            "E0074 历史计数或留出选择与锁定清单不一致。")
    return manifest, report, refs


def verify_failure(row, check_time, engine):
    """检查正式数值失败凭据与当前发布、随机流及中断状态相符。"""
    check_time()
    args = HERE.name, row["teacher"], row["visibility"], row["b_seed"], row["method"]
    path = engine.failed_path(*args)
    _, _, _, _, batches, _, signature, _ = engine.prepare(*args)
    receipt = torch.load(path, map_location="cpu", weights_only=True)
    completed = row["steps_completed"]
    require(receipt["signature"] == signature and receipt["step"] == completed
            and receipt["error"] == row["failure_reason"]
            and receipt["error"] in ("训练损失非有限。", "训练梯度非有限。", "留出均方误差出现非有限值。")
            and receipt["state_sha256"] == state_digest(receipt["state_dict"])
            and torch.equal(receipt["batch_indices"], batches[completed])
            and receipt["optimizer_phase"] == engine.phase_for(row["method"], completed + 1)
            and [item["step"] for item in receipt["history"]]
            == list(range(0, completed + 1, engine.recipe.SCORE_EVERY))
            and row["failure_sha256"] == file_digest(path),
            f"数值失败凭据与本轮训练轨迹不符：{path}")
    return path.relative_to(HERE.parents[2]).as_posix()


def verified_manifest(evaluation, checkpoint, history, check_time, *, create, engine):
    """先锁定合法 A、18 个 B 结局、留出选择与历史来源。"""
    old_manifest, old_report, refs = history
    checkpoint_ref = file_reference(checkpoint)
    manifest = evaluator.freeze_manifest(evaluation, check_time)
    require(checkpoint_ref == file_reference(checkpoint), "E7 A 固定端点在锁定期间发生变化。")
    require(manifest["query_partition_sha256"] == old_manifest["query_partition_sha256"]
            and manifest["decision_sha256"] == old_manifest["decision_sha256"]
            and (manifest["query_fit_rows"], manifest["query_holdout_rows"]) == (400, 100),
            "E7 与历史结果的留出或配方决策不一致。")
    images_sha = manifest["bundles"]["E7/blackbox"]["images_sha256"]
    for teacher in ("E0", "E2", "E5", "E6"):
        for visibility in VISIBILITIES:
            require(old_manifest["bundles"][f"{teacher}/{visibility}"]["images_sha256"] == images_sha,
                    f"E7 与 {teacher}/{visibility} 没有使用同一批查询图。")
    require(len(manifest["records"]) == 19 and len(manifest["selections"]) == 6,
            "E7 的 A、B 或留出选模记录数不符。")
    manifest["records"][0]["a_checkpoint"] = checkpoint_ref
    for row in manifest["records"][1:]:
        if row["status"] == "failed_nonfinite":
            row["failure_checkpoint"] = verify_failure(row, check_time, engine)
    manifest["historical_sources"] = refs | {"manifest_sha256": old_report["manifest_sha256"],
                                             "test_sha256": old_report["test_sha256"]}
    manifest["implementation"] = {
        "report": file_reference(Path(__file__).resolve()),
        "train_b": file_reference(HERE / "train_b.py"),
        "trajectory_engine": file_reference(Path(engine.__file__).resolve()),
    }
    if evaluation.manifest_path.is_file():
        require(read_json(evaluation.manifest_path) == manifest, "已有 E0076 清单与当前端点或历史来源不一致。")
    else:
        require(create, "缺少 E0076 预锁终评清单。")
        save_json(evaluation.manifest_path, manifest)
    return manifest


def study_rows(manifest, report, teachers):
    """通过冻结的端点名索引每个固定方法和两种选模规则。"""
    records = {row["name"]: row for row in report["results"]}
    choices = {(row["teacher"], row["visibility"], row["b_seed"]): row for row in manifest["selections"]}
    rows = []
    for teacher in teachers:
        a = records[evaluator.a_name(teacher, "normal")]
        for series in SERIES:
            for seed in SEEDS:
                pair = {}
                for visibility in VISIBILITIES:
                    if series in METHODS:
                        name = evaluator.b_name(teacher, visibility, seed, series, STEP)
                    else:
                        name = choices[teacher, visibility, seed][series]
                    result = records[name] if name is not None else {}
                    require(not result or (result["teacher"], result["b_seed"], result["step"]) == (teacher, seed, STEP),
                            f"选定端点与固定种子或预算不符：{name}")
                    pair[visibility] = result
                blackbox, bnfc = (pair[visibility].get("accuracy_pct") for visibility in VISIBILITIES)
                rows.append({
                    "teacher": teacher, "source_experiment": report["experiment"],
                    "step": STEP, "series": series, "b_seed": seed,
                    "a_record": a["name"], "a_correct": a["correct"], "a_total": a["total"],
                    "a_accuracy_pct": a["accuracy_pct"],
                    **{f"{visibility}_{field}": result.get(old_field) for visibility, result in pair.items()
                       for field, old_field in (("record", "name"), ("method", "method"),
                                                ("selected_visibility", "visibility"), ("status", "status"),
                                                ("correct", "correct"), ("total", "total"),
                                                ("accuracy_pct", "accuracy_pct"))},
                    "g_pp": bnfc - blackbox if bnfc is not None and blackbox is not None else None,
                })
    return rows


def paired_means(rows, metrics):
    return {
        f"{metric}_{stat}": value
        for metric in metrics
        for stat, value in evaluator.matched_mean([row[metric] for row in rows]).items()
    }


def historical_e0(manifest, report):
    """记录 E0 的软回答与准确率来源，保留独立背景行。"""
    bundle = manifest["bundles"]["E0/blackbox"]
    info = {key: bundle[key] for key in (
        "teacher_sha256", "images_sha256", "probabilities_sha256", "query_sha256", "file_sha256",
    )}
    return {"query": {"path": "autopaper/experiments/E0074/release/E0_blackbox.pth", **info},
            "accuracy_source": "autopaper/experiments/E0074/results/official_report.json",
            "per_seed": study_rows(manifest, report, ("E0",))}


def factorial_document(manifest, report, history):
    """按三种 B 方法及两种留出选择分别生成完整配对。"""
    old_manifest, old_report, _ = history
    require(manifest["historical_sources"]["test_sha256"] == report["test_sha256"] == old_report["test_sha256"],
            "E7 与 E0074 的官方测试文件指纹不一致。")
    rows = study_rows(manifest, report, (TEACHER,)) + study_rows(old_manifest, old_report, ("E6", "E2", "E5"))
    index = {(row["teacher"], row["series"], row["b_seed"]): row for row in rows}
    per_seed, summary, differences, contrast_summary = [], [], [], []
    for teacher, start, objective in CELLS:
        for series in SERIES:
            group = [index[teacher, series, seed] for seed in SEEDS]
            factors = {"starting_state": start, "objective": objective}
            per_seed.extend(row | factors for row in group)
            a = group[0]
            summary.append({
                "teacher": teacher, **factors, "step": STEP, "series": series,
                "source_experiment": a["source_experiment"],
                "a_correct": a["a_correct"], "a_total": a["a_total"], "a_accuracy_pct": a["a_accuracy_pct"],
                **paired_means(group, METRICS[1:]),
            })
    for label, coefficients in CONTRASTS.items():
        for series in SERIES:
            group = []
            for seed in SEEDS:
                row = {"contrast": label, "series": series, "b_seed": seed}
                for metric, delta in DELTA_FIELDS.items():
                    values = {teacher: index[teacher, series, seed][metric] for teacher in coefficients}
                    row[delta] = (sum(values[teacher] * weight for teacher, weight in coefficients.items())
                                  if all(value is not None for value in values.values()) else None)
                group.append(row)
            differences.extend(group)
            contrast_summary.append({
                "contrast": label, "series": series, "a_delta_pp": group[0]["a_delta_pp"],
                **paired_means(group, (DELTA_FIELDS[metric] for metric in METRICS[1:])),
            })
    return {"g_definition": "bnfc_accuracy_pct - paired_blackbox_accuracy_pct",
            "a_checkpoints_per_cell": 1, "contrast_coefficients": CONTRASTS,
            "per_seed": per_seed, "summary": summary, "contrast_per_seed": differences, "contrasts": contrast_summary,
            "e0_context": historical_e0(old_manifest, old_report)}


def final_document(evaluation, manifest, progress, history):
    evaluator.validate_progress(manifest, progress)
    document = evaluator.final_document(evaluation, manifest, progress)
    document["factorial"] = factorial_document(manifest, document, history)
    return document


def export_tables(evaluation, manifest, document, *, verify):
    evaluator.export_tables(evaluation, manifest, document, verify=verify)
    factorial = document["factorial"]
    for filename, field in (("main_per_seed.csv", "per_seed"), ("main_table.csv", "summary"),
                            ("contrasts_per_seed.csv", "contrast_per_seed"), ("contrasts.csv", "contrasts")):
        path = evaluation.report_path.parent / filename
        content = evaluator.csv_content(factorial[field])
        if verify:
            require(path.read_text() == content, f"2×2 导出表与锁定计数不一致：{path}")
        else:
            temporary = path.with_suffix(".csv.tmp")
            try:
                temporary.write_text(content)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)


def verify_report(evaluation, manifest, history):
    document = read_json(evaluation.report_path)
    progress = {"manifest_sha256": document["manifest_sha256"], "test_sha256": document["test_sha256"],
                "correct": {row["name"]: row["correct"] for row in document["results"] if row["correct"] is not None}}
    require(document == final_document(evaluation, manifest, progress, history),
            "E0076 正式报告中的计数、留出选择或配对结果偏离清单。")
    return document


def checked_progress(evaluation, manifest):
    progress = evaluator.checked_progress(evaluation, manifest)
    expected_test = manifest["historical_sources"]["test_sha256"]
    require(progress is None or progress["test_sha256"] == expected_test,
            "中断的终评与历史锁定的官方测试文件不一致。")
    return progress


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--lock-only", action="store_true", help="只用 CPU 预锁端点和留出选择")
    mode.add_argument("--verify-only", action="store_true", help="只用 CPU 复核固定清单及现有结果")
    parser.add_argument("--max-seconds", type=float, default=3600)
    args = parser.parse_args()
    if not math.isfinite(args.max_seconds) or args.max_seconds <= 0:
        parser.error("墙钟预算必须是有限正数。")

    def check_time():
        if time.monotonic() - started >= args.max_seconds:
            raise TimeoutError("到达墙钟预算。")

    from autopaper.experiments.E0076 import plots

    torch.set_num_threads(4)
    try:
        evaluation, checkpoint = spec()
        history = historical_sources()
        with trajectory_engine() as engine:
            if args.verify_only:
                manifest = verified_manifest(evaluation, checkpoint, history, check_time, create=False, engine=engine)
                checked_progress(evaluation, manifest)
                if evaluation.report_path.is_file():
                    document = verify_report(evaluation, manifest, history)
                    export_tables(evaluation, manifest, document, verify=True)
                    plots.verify(evaluation.folder, document)
                print(f"E0076 CPU 已复核清单及现有结果，清单 {json_digest(manifest)}。", flush=True)
                return 0
            evaluator.CACHE.mkdir(parents=True, exist_ok=True)
            with (evaluator.CACHE / "E0001.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                manifest = verified_manifest(evaluation, checkpoint, history, check_time, create=True, engine=engine)
                print(f"E0076 固定清单 {json_digest(manifest)}，共 {len(manifest['records'])} 项。", flush=True)
                if args.lock_only:
                    return 0
                if not evaluation.report_path.is_file():
                    if checked_progress(evaluation, manifest) is None:
                        save_json(evaluation.progress_path, {"manifest_sha256": json_digest(manifest), "correct": {},
                                  "test_sha256": manifest["historical_sources"]["test_sha256"]})
                    progress = evaluator.evaluate(evaluation, manifest, check_time)
                    save_json(evaluation.report_path, final_document(evaluation, manifest, progress, history))
                document = verify_report(evaluation, manifest, history)
                export_tables(evaluation, manifest, document, verify=False)
                plots.render(evaluation.folder, document)
                plots.verify(evaluation.folder, document)
                evaluation.progress_path.unlink(missing_ok=True)
                print("E0076 已核验正式计数、2×2 表和图件。", flush=True)
    except (OSError, KeyError, ValueError, KeyboardInterrupt) as error:
        print(f"终评中止。{error}", file=sys.stderr, flush=True)
        return 2
    finally:
        print(f"run_elapsed_seconds={time.monotonic() - started:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
