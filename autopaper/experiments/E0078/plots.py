"""绘制固定 4000 步软硬参照与硬标签学习曲线。"""

import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(HERE.parents[2]))

from autopaper.experiments.E0073.plots import LABELS, plt, style
from autopaper.experiments.E0078 import report

FIGURES = ("hard_soft_official.pdf", "hard_learning_curves.pdf")
HARD_LABELS = {"joint_ce": "Joint CE", "strong_ce_1x": "Strong CE 1×", "strong_ce_10x": "Strong CE 10×"}
SERIES_LABELS = LABELS | HARD_LABELS | {
    "within_visibility": "Within\ngroup", "with_blackbox_option": "BB\nfallback",
    "strong_ce_1x": "Strong CE\n1×", "strong_ce_10x": "Strong CE\n10×",
}
METHOD_COLORS = dict(zip(report.METHODS, ("#355f89", "#b96437", "#328565"), strict=True))
MEASURES = (("fit_ce", "Fit CE"), ("holdout_agreement_count", "Holdout agreement (%)"),
            ("holdout_ce", "Holdout CE"))
OFFICIAL = (("BB_pct", "Black-box B (%)"), ("PUB_pct", "Public condition B (%)"), ("G_pp", "Paired gain (pp)"))
SCHEME_LABELS = {"T": "T · E0 / Top-10", "O": "O · E6 / BN+FC"}
SEED_STYLES = dict(zip(report.SEEDS, ("-", "--", ":"), strict=True))


def save(figure, directory, filename, digest):
    path = directory / filename
    temporary = path.with_suffix(".pdf.tmp")
    try:
        figure.savefig(temporary, format="pdf", metadata={
            "Title": f"E0078 {filename}", "Subject": digest, "CreationDate": None,
        })
        temporary.replace(path)
    finally:
        plt.close(figure)
        temporary.unlink(missing_ok=True)


def official_figure(document):
    """显示三个固定配方与两条冻结策略的独立参照。"""
    rows = {(row["interface"], row["scheme"], row["series"]): row for row in document["summary"]}
    interfaces = (("soft_historical", report.evaluator.METHODS, "Historical soft"),
                  ("hard", report.METHODS, "Hard"))
    figure, axes = plt.subplots(3, 2, figsize=(11, 8.2), sharey="row", sharex="col", layout="constrained")
    x = list(range(5))
    for col, (interface, methods, label) in enumerate(interfaces):
        series = (*methods, *report.SELECTED)
        axes[0, col].set_title(label, loc="left", weight="bold")
        for row_index, (metric, metric_label) in enumerate(OFFICIAL):
            axis = axes[row_index, col]
            axis.axhline(0, color="#606060", linewidth=0.7)
            for scheme, offset, color in (("T", -0.19, "#426f99"), ("O", 0.19, "#30856a")):
                selected = [rows[interface, scheme, item] for item in series]
                xy = [(pos + offset, row[f"{metric}_mean"], row[f"{metric}_sample_sd"])
                      for pos, row in zip(x, selected, strict=True)]
                axis.bar([pos for pos, _, _ in xy], [value if value is not None else math.nan for _, value, _ in xy],
                         width=0.35, color=color, label=SCHEME_LABELS[scheme], zorder=2)
                for (pos, avg, sd), row in zip(xy, selected, strict=True):
                    if avg is None:
                        axis.annotate(f'{row[f"{metric}_n"]}/3', (pos, 0), xytext=(0, 2),
                                      textcoords="offset points", ha="center", fontsize=7, color=color)
                    else:
                        axis.errorbar(pos, avg, yerr=sd, fmt="none", ecolor="#353535",
                                      elinewidth=0.9, capsize=2, zorder=3)
            axis.grid(axis="y", alpha=0.22)
            if col == 0:
                axis.set_ylabel(metric_label)
        axes[-1, col].set_xticks(x, [SERIES_LABELS[item] for item in series])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncols=2)
    figure.supxlabel("Official CIFAR-100 test · 4,000 steps · three-seed mean ± sample SD", fontsize=9)
    return figure


def learning_figure(manifest):
    """细线逐种子保留数值失败前的观测，粗线仅覆盖三种子同时存在的步数。"""
    grouped = defaultdict(list)
    for row in manifest["history"]:
        grouped[row["condition"], row["method"]].append(row)
    figure, axes = plt.subplots(3, 4, figsize=(14, 8.0), sharex=True, sharey="row", layout="constrained")
    metric_steps = sorted({row["step"] for row in manifest["history"]})
    for column, condition in enumerate(report.CONDITIONS):
        axes[0, column].set_title(condition, loc="left", weight="bold")
        for row_index, (metric, metric_label) in enumerate(MEASURES):
            axis = axes[row_index, column]
            for method, color in METHOD_COLORS.items():
                rows = grouped[condition, method]
                by_step = defaultdict(list)
                for seed in report.SEEDS:
                    trace = [row for row in rows if row["b_seed"] == seed]
                    for row in trace:
                        by_step[row["step"]].append(row[metric])
                    axis.plot([row["step"] for row in trace], [row[metric] for row in trace],
                              color=color, linewidth=0.8, linestyle=SEED_STYLES[seed], alpha=0.35)
                aggregate = [mean(by_step[step]) if len(by_step[step]) == len(report.SEEDS) else math.nan
                             for step in metric_steps]
                axis.plot(metric_steps, aggregate, linewidth=1.8, color=color, label=HARD_LABELS[method])
            if column == 0:
                axis.set_ylabel(metric_label)
            axis.grid(alpha=0.2)
            axis.set_xlim(0, report.STEP)
        axes[-1, column].set_xticks((0, *report.LANDMARKS), ("0", "1k", "2k", "4k"))
    fit_axis = axes[0, 0]
    fit_values = [row["fit_ce"] for row in manifest["history"]]
    if 0 in fit_values:
        # 线性区覆盖零到最小正值所在数量级的下界，正值保留十进制刻度。
        smallest_positive = min((value for value in fit_values if value > 0), default=1.0)
        threshold = 10.0 ** math.floor(math.log10(smallest_positive))
        fit_axis.set_yscale("symlog", linthresh=threshold)
        if max(fit_values) == 0:
            fit_axis.set_ylim(0, threshold)
            fit_axis.set_yticks([0])
        else:
            fit_axis.set_ylim(bottom=0)
        fit_axis.set_ylabel("Fit CE (symlog scale)")
    elif fit_values:
        fit_axis.set_yscale("log")
        fit_axis.set_ylabel("Fit CE (log scale)")
    axes[0, -1].legend(loc="best", fontsize=8)
    figure.supxlabel("Optimizer steps · individual seeds in thin lines · complete means in thick lines", fontsize=9)
    return figure


def render(directory, manifest, document):
    style()
    save(official_figure(document), directory, FIGURES[0], report.json_digest(document))
    save(learning_figure(manifest), directory, FIGURES[1], report.json_digest(manifest))


def verify(directory):
    """确认图件完整且绑定当前正式计数和学习曲线。"""
    digests = [report.json_digest(report.read_json(path)) for path in (report.REPORT, report.HARD_MANIFEST)]
    for name, digest in zip(FIGURES, digests, strict=True):
        path = directory / name
        data = path.read_bytes()
        report.require(data.startswith(b"%PDF-") and data.rstrip().endswith(b"%%EOF") and digest.encode() in data,
                       f"图件不完整或数据源不一致：{path}")


if __name__ == "__main__":
    render(report.RESULTS, report.checked_hard_manifest(), report.read_json(report.REPORT))
    verify(report.RESULTS)
