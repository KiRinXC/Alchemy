"""从正式报告导出逐种子配对的综合附表。"""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
EXPERIMENTS = ("E0073", "E0074", "E0075")
SEEDS = (42, 1, 2)
BUDGETS = (1000, 2000, 4000)
METHODS = ("joint_mse", "strong", "kd_t6")
SELECTED = ("within_visibility", "with_blackbox_option")
A_KINDS = ("normal", "strip", "probe")
E74_CONTRASTS = (
    (("E1", 1), ("E0", -1)), (("E2", 1), ("E1", -1)),
    (("E3", 1), ("E2", -1)), (("E4", 1), ("E2", -1)),
    (("E5", 1), ("E3", -1)), (("E5", 1), ("E4", -1)),
    (("E5", 1), ("E3", -1), ("E4", -1), ("E2", 1)),
    (("E5", 1), ("E6", -1)),
)
FIELDS = (
    "experiment", "comparison", "contrast", "metric", "series",
    "from_step", "to_step", "step_increment", "unit", "coverage", "expected",
    "seed_42", "seed_1", "seed_2", "three_seed_mean", "single_value",
    "timed_attempts", "successful_attempts", "failed_attempts", "wall_seconds",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def value(row):
    """由官方正确张数统一换算成百分比，失败或缺失保留为空。"""
    if row is None or row.get("correct") is None:
        return None
    count, total = row["correct"], row["total"]
    if type(count) is not int or total != 10_000 or not 0 <= count <= total:
        raise ValueError(f"官方计数无效：{row.get('name')}")
    return 100 * count / total


class Scores:
    """按教师、可见性、配方、种子和步数读取既定结果。"""

    def __init__(self, report):
        endpoints = report["results"]
        self.named = {row["name"]: row for row in endpoints}
        self.direct = {(row["teacher"], row["visibility"], row["b_seed"], row["method"], row["step"]): row
                       for row in endpoints if "b_seed" in row}
        self.selections = {(row["teacher"], row["visibility"], row["b_seed"], row["step"]): row
                           for row in report["selections"]}
        if len(self.named) != len(endpoints) or len(self.selections) != len(report["selections"]):
            raise ValueError("官方报告含重复端点或选模记录。")

    def a(self, teacher, kind):
        return value(self.named.get(f"a/{teacher}/{kind}"))

    def b(self, teacher, visibility, seed, series, step):
        if series in SELECTED:
            chosen = self.selections.get((teacher, visibility, seed, step), {}).get(series)
            return value(self.named[chosen]) if chosen is not None else None
        return value(self.direct.get((teacher, visibility, seed, series, step)))


def contrast_value(parts):
    return sum(sign * value_ for sign, value_ in parts) if all(value_ is not None for _, value_ in parts) else None


def make_row(experiment, comparison, label, metric, series, step, earlier=None):
    return {"experiment": experiment, "comparison": comparison, "contrast": label, "metric": metric,
            "series": series, "to_step": step, "from_step": earlier,
            "step_increment": step - earlier if earlier is not None else None, "unit": "percentage_points"}


def with_pairs(row, compute):
    values = {f"seed_{seed}": compute(seed) for seed in SEEDS}
    present = [number for number in values.values() if number is not None]
    return row | values | {"coverage": len(present), "expected": len(SEEDS),
                           "three_seed_mean": mean(present) if len(present) == len(SEEDS) else None}


def budget_rows(scores):
    for teacher, visible in (("old", "top10"), ("new", "bnfc")):
        comparison = f"{teacher}/{visible}"
        for series in (*METHODS, *SELECTED):
            def gap(seed, step):
                return contrast_value(((1, scores.b(teacher, visible, seed, series, step)),
                                       (-1, scores.b(teacher, "blackbox", seed, series, step))))

            for step in BUDGETS:
                row = make_row("E0073", comparison, f"{visible}-blackbox", "b_above_own_blackbox", series, step)
                yield with_pairs(row, lambda seed: gap(seed, step))
            for earlier, step in zip(BUDGETS, BUDGETS[1:]):
                label = f"{step}-{earlier}"
                reads = {
                    "visible_b": lambda seed, budget: scores.b(teacher, visible, seed, series, budget),
                    "blackbox_b": lambda seed, budget: scores.b(teacher, "blackbox", seed, series, budget),
                    "b_above_own_blackbox": gap,
                }
                for metric, read in reads.items():
                    row = make_row("E0073", comparison, label, metric, series, step, earlier)
                    yield with_pairs(row, lambda seed: contrast_value(((1, read(seed, step)),
                                                                        (-1, read(seed, earlier)))))


def ablation_rows(scores, step, methods):
    for terms in E74_CONTRASTS:
        label = "".join(("+" if sign > 0 else "-") + condition for condition, sign in terms).lstrip("+")
        for kind in A_KINDS:
            result = contrast_value([(sign, scores.a(teacher, kind)) for teacher, sign in terms])
            row = make_row("E0074", "A ablations", label, f"a_{kind}", "single_a_endpoint", None)
            yield row | {"coverage": int(result is not None), "expected": 1, "single_value": result}
        for series in (*methods, *SELECTED):
            for metric in ("visible_b", "blackbox_b", "b_above_own_blackbox"):
                parts = []
                for teacher, sign in terms:
                    if metric != "blackbox_b":
                        parts.append((teacher, "bnfc", sign))
                    if metric != "visible_b":
                        parts.append((teacher, "blackbox", -sign if metric == "b_above_own_blackbox" else sign))
                row = make_row("E0074", "A ablations", label, metric, series, step)
                yield with_pairs(row, lambda seed: contrast_value(
                    [(sign, scores.b(teacher, visibility, seed, series, step))
                     for teacher, visibility, sign in parts]))


def mask_rows(scores, step, methods):
    contrasts = [
        (teacher, "fc_only-bnfc", ((teacher, "fc_only", 1), (teacher, "bnfc", -1)))
        for teacher in ("old", "new")
    ]
    contrasts.extend((visibility, "old-new", (("old", visibility, 1), ("new", visibility, -1)))
                     for visibility in ("blackbox", "fc_only", "bnfc", "top10"))
    contrasts.append(("fc_only/bnfc", "(old_fc_only-old_bnfc)-(new_fc_only-new_bnfc)",
                      (("old", "fc_only", 1), ("old", "bnfc", -1),
                       ("new", "fc_only", -1), ("new", "bnfc", 1))))
    for comparison, label, parts in contrasts:
        for series in (*methods, *SELECTED):
            row = make_row("E0075", comparison, label, "b_accuracy_drop", series, step)
            yield with_pairs(row, lambda seed: contrast_value(
                [(sign, scores.b(teacher, visibility, seed, series, step))
                 for teacher, visibility, sign in parts]))


def timing_rows(experiment, path):
    """按设备合计实际墙钟时间，计入失败与重试。"""
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for device in sorted({row["device"] for row in rows}):
        attempts = [row for row in rows if row["device"] == device]
        finished = [row for row in attempts if row["wall_seconds"] and row["exit_code"]]
        seconds = [float(row["wall_seconds"]) for row in finished]
        if any(not math.isfinite(number) or number < 0 for number in seconds):
            raise ValueError(f"墙钟值不合法：{path}")
        yield {"experiment": experiment, "comparison": device, "contrast": "all_logged_attempts",
               "metric": "wall_time", "series": "runner_timing", "unit": "seconds",
               "coverage": len(finished), "expected": len(attempts), "timed_attempts": len(finished),
               "successful_attempts": sum(int(row["exit_code"]) == 0 for row in finished),
               "failed_attempts": sum(int(row["exit_code"]) != 0 for row in finished),
               "wall_seconds": sum(seconds) if len(finished) == len(attempts) else None}


def synthesize(experiments):
    reports = {name: read_json(experiments / name / "results/official_report.json") for name in EXPERIMENTS}
    if any(report["experiment"] != name or report["test_count"] != 10_000 for name, report in reports.items()):
        raise ValueError("正式报告的实验标识或测试样本数不符。")
    if len({report["test_sha256"] for report in reports.values()}) != 1:
        raise ValueError("三个正式报告使用了不同的官方测试文件。")
    decision = read_json(experiments / "E0073/results/decision.json")
    step, methods = decision["step"], tuple(decision["methods"])
    if (step not in BUDGETS or methods not in (METHODS[:2], METHODS)
            or decision["source_manifest_sha256"] != reports["E0073"]["manifest_sha256"]):
        raise ValueError("E0073 的留出决策与正式报告不符。")
    for name in EXPERIMENTS[1:]:
        observed = {(row["method"], row["step"]) for row in reports[name]["results"] if "b_seed" in row}
        if observed != {(method, step) for method in methods}:
            raise ValueError(f"{name} 的固定配方或步数与 E0073 留出决策不符。")
    rows = list(budget_rows(Scores(reports["E0073"])))
    rows.extend(ablation_rows(Scores(reports["E0074"]), step, methods))
    rows.extend(mask_rows(Scores(reports["E0075"]), step, methods))
    for name in EXPERIMENTS:
        rows.extend(timing_rows(name, experiments / name / "results/timing.csv"))
    return rows


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".csv.tmp")
    try:
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows({key: round(value_, 8) if isinstance(value_, float) else value_
                              for key, value_ in row.items()} for row in rows)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results/contrasts.csv")
    args = parser.parse_args()
    rows = synthesize(HERE.parent)
    write_csv(args.output, rows)
    print(f"已导出 {len(rows)} 行：{args.output}")


if __name__ == "__main__":
    main()
