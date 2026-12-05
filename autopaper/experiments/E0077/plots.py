"""绘制三种历史 FC-only 配方与单次岭解的官方准确率。"""

from pathlib import Path

FIGURE = Path(__file__).resolve().parent / "results/fc_only_ridge.pdf"
PLOTS = (("joint_mse", "Joint MSE"), ("strong", "Strong"), ("kd_t6", "KD (T=6)"), ("ridge", "Ridge"))


def draw(report):
    """按教师分组，保留每个历史种子的点，并单独标出唯一的岭解。"""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    table = {(row["teacher"], row["series"]): row for row in report["summary"] if row["visibility"] == "fc_only"}
    figure, axes = plt.subplots(1, 2, sharey=True, figsize=(8.8, 4), layout="constrained")
    colors = ("#4b7597", "#b04b3f")
    limits = []
    for axis, (teacher, title) in zip(axes, (("old", "Old A (E0)"), ("new", "Reconstructed A (E5)")), strict=True):
        a_pct = table[teacher, "ridge"]["a_accuracy_pct"]
        axis.axhline(a_pct, color="#333333", linestyle="--", linewidth=1.1, zorder=3)
        axis.text(0.03, a_pct + 0.65, f"A  {a_pct:.2f}%", transform=axis.get_yaxis_transform(), fontsize=9)
        limits.append(a_pct)
        for index, (series, _) in enumerate(PLOTS):
            row = table[teacher, series]
            if series == "ridge":
                values = [row["single_accuracy_pct"]]
                axis.bar(index, values[0], color=colors[1], width=0.65, zorder=2)
                axis.annotate(f"{values[0]:.2f}%", (index, values[0]), xytext=(0, -8), textcoords="offset points",
                              ha="center", va="top", fontsize=9, color="white")
            else:
                values = [row[f"seed_{seed}_accuracy_pct"] for seed in (42, 1, 2)]
                axis.bar(index, row["three_seed_mean_pct"], color=colors[0], width=0.65, zorder=2)
                axis.scatter([index - 0.15, index, index + 0.15], values, color="white", edgecolor="#243441",
                             linewidth=0.75, s=17, zorder=4)
            limits.extend(values)
        axis.set_xticks(range(len(PLOTS)), [label for _, label in PLOTS])
        axis.set_title(title, loc="left", fontweight="bold")
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#e0e5e8", linewidth=0.65)
        axis.set_axisbelow(True)
    axes[0].set_ylim(0, max(limits) + 6)
    axes[0].set_ylabel("Official top-1 accuracy (%)")
    figure.legend(handles=[Patch(color=colors[0], label="E0075 three-seed mean"),
                           Line2D([], [], linestyle="none", marker="o", markerfacecolor="white",
                                  markeredgecolor="#243441", markersize=5, label="E0075 individual seed"),
                           Patch(color=colors[1], label="E0077 single ridge head")],
                  loc="outside lower center", ncols=3, frameon=False, fontsize=9)
    temporary = FIGURE.with_suffix(".pdf.tmp")
    try:
        figure.savefig(temporary, format="pdf", bbox_inches="tight", metadata={"CreationDate": None})
        temporary.replace(FIGURE)
    finally:
        plt.close(figure)
        temporary.unlink(missing_ok=True)


def verify():
    with FIGURE.open("rb") as stream:
        if stream.read(5) != b"%PDF-" or FIGURE.stat().st_size <= 100:
            raise ValueError(f"无效的 FC-only 对照图：{FIGURE}")
