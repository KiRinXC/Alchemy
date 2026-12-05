"""绘制 E0075 保护策略分组对照及保护量与恢复率关系。"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(HERE.parents[2]))

import numpy as np

from autopaper.experiments.E0073.plots import COLORS, LABELS, covered, plt, save_figure, style, summary_index
from autopaper.experiments.E0073.report import read_decision
from autopaper.experiments.E0075.inputs import TEACHERS, VISIBILITIES

MASKS = {"blackbox": "All-Shield", "fc_only": "FC only", "bnfc": "BN+FC", "top10": "Top-10"}


def main():
    style()
    decision = read_decision()
    step = decision["step"]
    table = summary_index(HERE)
    series = (*decision["methods"], "within_visibility", "with_blackbox_option")
    figure, axes = plt.subplots(1, 2, sharey=True, figsize=(10, 4), layout="constrained")
    x = np.arange(len(VISIBILITIES))
    width = 0.82 / len(series)
    for axis, teacher in zip(axes, TEACHERS, strict=True):
        for index, key in enumerate(series):
            values = [covered(table[teacher, visibility, step, key], "three_seed_mean") for visibility in VISIBILITIES]
            axis.bar(x + (index - (len(series) - 1) / 2) * width, values, width=width,
                     color=COLORS[key], label=LABELS[key])
        a = table[teacher, "blackbox", step, series[0]]["a_normal_accuracy_pct"]
        axis.axhline(a, color="0.35", linewidth=0.9, linestyle="--", label="Normal A")
        axis.set_title(f"{teacher.title()} A")
        axis.set_xticks(x, [MASKS[visibility] for visibility in VISIBILITIES])
        axis.grid(axis="y", alpha=0.22)
    axes[0].set_ylabel("Official top-1 accuracy (%)")
    handles, names = axes[1].get_legend_handles_labels()
    figure.legend(handles, names, loc="outside lower center", ncols=3, fontsize=9)
    save_figure(figure, HERE, "protection_groups")

    figure, axes = plt.subplots(1, 2, sharey=True, figsize=(10, 4), layout="constrained")
    for axis, teacher in zip(axes, TEACHERS, strict=True):
        for key in (*decision["methods"], "with_blackbox_option"):
            rows = sorted([table[teacher, visibility, step, key] for visibility in VISIBILITIES],
                          key=lambda row: row["protected_parameters_pct"])
            axis.plot([row["protected_parameters_pct"] for row in rows],
                      [covered(row, "three_seed_mean") for row in rows], color=COLORS[key], marker="o",
                      label=LABELS[key])
        axis.set_xscale("symlog", linthresh=1)
        axis.set_xticks([0, 0.5, 1, 10, 100], ["0", "0.5", "1", "10", "100"])
        axis.set_xlim(0, 115)
        axis.set_xlabel("Protected native parameters (%)")
        axis.grid(alpha=0.22)
        axis.set_title(f"{teacher.title()} A")
    axes[0].set_ylabel("Official top-1 accuracy (%)")
    handles, names = axes[1].get_legend_handles_labels()
    figure.legend(handles, names, loc="outside lower center", ncols=len(names), fontsize=9)
    save_figure(figure, HERE, "protected_fraction_recovery")


if __name__ == "__main__":
    main()
