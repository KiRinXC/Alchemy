"""绘制 E0074 七种干预下的合法 A、剥离诊断和 B 对照。"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(HERE.parents[2]))

import numpy as np

from autopaper.experiments.E0073.plots import COLORS, LABELS, covered, plt, save_figure, style, summary_index
from autopaper.experiments.E0073.report import read_decision
from autopaper.experiments.E0074.inputs import TEACHERS


def main():
    style()
    decision = read_decision()
    step, methods = decision["step"], decision["methods"]
    table = summary_index(HERE)
    x = np.arange(len(TEACHERS))
    figure, axes = plt.subplots(3, 1, figsize=(10, 8.8), layout="constrained", sharex=True)

    def grouped(axis, labels, values, colors):
        width = 0.76 / len(labels)
        for index, (label, series, color) in enumerate(zip(labels, values, colors, strict=True)):
            axis.bar(x + (index - (len(labels) - 1) / 2) * width, series, width=width, label=label, color=color)
        axis.grid(axis="y", alpha=0.22)
        axis.legend(loc="lower left", bbox_to_anchor=(0, 1.02), borderaxespad=0,
                    ncols=len(labels), fontsize=9)

    rows = [table[teacher, "bnfc", step, methods[0]] for teacher in TEACHERS]
    a_fields = ("a_normal_accuracy_pct", "a_strip_accuracy_pct", "a_probe_accuracy_pct")
    grouped(axes[0], ("Normal A", "Stripped A head", "Stripped linear probe"),
            [[row[field] for row in rows] for field in a_fields], ("#3a638a", "#ab7461", "#398567"))
    grouped(axes[1], [LABELS[method] for method in methods] + ["Selected All-Shield"],
            [[covered(table[teacher, "bnfc", step, method], "three_seed_mean") for teacher in TEACHERS]
             for method in methods] + [[covered(table[teacher, "blackbox", step, "within_visibility"], "three_seed_mean")
                                       for teacher in TEACHERS]],
            [COLORS[method] for method in methods] + ["#777777"])
    series = (*methods, "within_visibility", "with_blackbox_option")
    grouped(axes[2], [LABELS[key] for key in series],
            [[covered(table[teacher, "bnfc", step, key], "gap_pp_three_seed_mean") for teacher in TEACHERS]
             for key in series], [COLORS[key] for key in series])
    axes[2].axhline(0, color="0.35", linewidth=0.8)
    axes[0].set_ylabel("A top-1 (%)")
    axes[1].set_ylabel("B top-1 (%)")
    axes[2].set_ylabel("Above own black box (pp)")
    axes[2].set_xticks(x, TEACHERS)
    figure.suptitle(f"A ablations · {step:,} optimizer steps")
    save_figure(figure, HERE, "ablation_comparison")


if __name__ == "__main__":
    main()
