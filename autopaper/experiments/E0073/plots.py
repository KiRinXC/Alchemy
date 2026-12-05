"""绘制 E0073 的预算恢复、固定方案比较及超黑盒收益。"""

import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(HERE.parents[2]))

os.environ.setdefault("MPLCONFIGDIR", str(HERE.parents[1] / ".local/cache/matplotlib"))
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from autopaper.experiments.E0073.report import BUDGETS, CONDITIONS, METHODS, read_json

COLORS = {"joint_mse": "#2b6694", "strong": "#bf6b2b", "kd_t6": "#398567",
          "within_visibility": "#595796", "with_blackbox_option": "#655849"}
LABELS = {"joint_mse": "Joint MSE", "strong": "Strong", "kd_t6": "KD, T=6",
          "within_visibility": "Within group", "with_blackbox_option": "Black-box option"}
CONDITION_LABELS = {
    ("old", "blackbox"): "G1 · Old A / All-Shield",
    ("old", "top10"): "G2 · Old A / Top-10",
    ("new", "blackbox"): "G3 · New A / All-Shield",
    ("new", "bnfc"): "G4 · New A / BN+FC",
}


def summary_index(folder):
    report = read_json(folder / "results/official_report.json")
    return {(row["teacher"], row["visibility"], row["step"], row["series"]): row for row in report["summary"]}


def covered(row, field):
    """三种子缺一时留空，并由图注和原表保留缺失信息。"""
    value = row[field]
    return math.nan if value is None else value


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelsize": 10, "axes.titlesize": 11, "legend.frameon": False,
                         "figure.dpi": 140, "pdf.fonttype": 42})


def save_figure(figure, folder, name):
    directory = folder / "results"
    directory.mkdir(parents=True, exist_ok=True)
    figure.savefig(directory / f"{name}.pdf", bbox_inches="tight")
    plt.close(figure)


def budget_axis(axis):
    axis.set_xticks(BUDGETS, [f"{step:,}" for step in BUDGETS])
    axis.set_xlabel("Optimizer steps")
    axis.grid(axis="y", alpha=0.23)


def panel_series(axis, table, condition, series, field, **kwargs):
    rows = [table[(*condition, step, series)] for step in BUDGETS]
    values = [covered(row, field) for row in rows]
    axis.plot(BUDGETS, values, marker="o", color=COLORS[series], **kwargs)
    if not all(math.isfinite(value) for value in values):
        axis.text(0.02, 0.05, "Incomplete seed coverage", fontsize=8, transform=axis.transAxes)
    budget_axis(axis)


def plot_recovery(table, folder):
    figure, axes = plt.subplots(2, 2, sharey=True, figsize=(9, 6.2), layout="constrained")
    for axis, condition in zip(axes.flat, CONDITIONS, strict=True):
        for method in METHODS:
            panel_series(axis, table, condition, method, "three_seed_mean", label=LABELS[method])
        axis.set_title(CONDITION_LABELS[condition], loc="left")
        axis.set_ylabel("Official top-1 accuracy (%)")
    axes[0, 0].legend()
    save_figure(figure, folder, "budget_recovery")


def plot_schemes(table, folder, *, gap):
    figure, axes = plt.subplots(1, 3, sharey=True, figsize=(11, 3.7), layout="constrained")
    for axis, method in zip(axes, METHODS, strict=True):
        for condition, linestyle in ((("old", "top10"), "-"), (("new", "bnfc"), "--")):
            panel_series(axis, table, condition, method, "gap_pp_three_seed_mean" if gap else "three_seed_mean",
                         linestyle=linestyle, label=CONDITION_LABELS[condition].split(" · ")[1])
        if gap:
            axis.axhline(0, color="0.4", linewidth=0.8)
        axis.set_title(LABELS[method])
    axes[0].set_ylabel("Accuracy above own All-Shield (pp)" if gap else "Official top-1 accuracy (%)")
    axes[0].legend()
    save_figure(figure, folder, "paired_blackbox_gain" if gap else "protection_comparison")


def plot_selected(table, folder):
    figure, axes = plt.subplots(2, 2, sharey=True, figsize=(9, 6.2), layout="constrained")
    for axis, condition in zip(axes.flat, CONDITIONS, strict=True):
        for series in ("with_blackbox_option", "within_visibility"):
            panel_series(axis, table, condition, series, "three_seed_mean", label=LABELS[series],
                         linestyle="--" if series == "within_visibility" else "-")
        axis.set_title(CONDITION_LABELS[condition], loc="left")
        axis.set_ylabel("Selected B top-1 accuracy (%)")
    axes[0, 0].legend()
    save_figure(figure, folder, "holdout_selected_recovery")


def main():
    style()
    table = summary_index(HERE)
    plot_recovery(table, HERE)
    plot_schemes(table, HERE, gap=False)
    plot_schemes(table, HERE, gap=True)
    plot_selected(table, HERE)


if __name__ == "__main__":
    main()
