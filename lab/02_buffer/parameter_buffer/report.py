"""从已完成的实验记录生成汇总表、曲线和带数值的准确率图。"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import os
import sys
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from itertools import product
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

train = importlib.import_module("lab.02_buffer.parameter_buffer.train")
KS = tuple(range(10, 16))
PARAMETERS = ("Public & Frozen", "Public & Trainable", "Fine-tuned & Frozen", "Fine-tuned & Trainable")
BUFFERS = ("Public & Frozen", "Public & Updated", "Fine-tuned & Frozen", "Fine-tuned & Updated")
BASELINES = dict(zip(train.BASELINE.values(), ("All-Shield", "TS Freeze", "TS Joint")))
PAIRS = tuple(product(train.PARAMETERS, train.BUFFERS))
INK = "#152c42"
MUTED = "#456075"
GRID = "#dce6ed"
MISSING = "#edf0f2"
MISSING_TEXT = "#6a4c46"
STYLE = (
    ("#ac481d", "-", "s", 5, "#ac481d"),
    ("#1765a1", "-", "o", 8, "white"),
    ("#007c70", "-.", "^", 5, "#007c70"),
    ("#582f80", "--", "x", 5, "#582f80"),
)


def load_results(folder):
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    with (folder / "accuracy.tsv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    indexed = {(int(row["k"]), row["parameter_policy"], row["buffer_policy"]): row for row in rows}
    if not summary["all_attempted"] or len(rows) != len(indexed) or indexed.keys() != {
        (k, *pair) for k, pair in product(KS, PAIRS)
    }:
        raise ValueError("需要完整且无重复的96个矩阵单元。")
    for row in rows:
        status, score = row["status"], row["best_accuracy"]
        if status not in {"complete", "diverged"} or (
            status == "complete" and (not score or not 0 <= Decimal(score) <= 100)
        ) or (status == "diverged" and score):
            raise ValueError("准确率与训练状态不一致。")
    return indexed


def accuracy_rows(indexed):
    """仅对六个规模均完成的策略计算均值。"""
    rows = []
    for pair in PAIRS:
        values = tuple(Decimal(row["best_accuracy"]) if row["status"] == "complete" else None
                       for row in (indexed[(k, *pair)] for k in KS))
        mean = sum(values) / len(KS) if None not in values else None
        rows.append((*values, mean))
    return rows


def maxima(rows):
    return tuple(max((value for value in column if value is not None), default=None) for column in zip(*rows))


def format_accuracy(value):
    return str(value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def write_csv(folder, indexed):
    path = folder / "results.csv"
    counts = Counter(row["group"] for row in indexed.values())
    extras = ("baseline", "shared_group", "group_size")
    rows = []
    for (_, parameter, buffer), original in indexed.items():
        row = original.copy()
        for field in ("parameter_policy", "buffer_policy", "group"):
            row[field] = row[field].replace("victim_", "finetuned_")
        size = counts[original["group"]]
        row.update(baseline=BASELINES.get((parameter, buffer), ""), shared_group="true" if size > 1 else "false",
                   group_size=size)
        rows.append(row)
    train.exp03.write_table(path, rows, (*next(iter(indexed.values())), *extras))
    return path


def write_markdown(folder, rows, best):
    path = folder / "accuracy_table.md"
    names = ("公开冻结", "公开训练", "微调冻结", "微调训练")
    buffers = ("公开冻结", "公开更新", "微调冻结", "微调更新")
    header = ("已知私有参数", "缓冲区", *(f"Top-{k}" for k in KS), "Mean")
    lines = [
        "# 最佳准确率（%）", "",
        "表中参数策略用于已知的未受保护参数。未知参数使用公共初始化并参与训练。每列最高值加粗，包含并列。",
        "Mean 是六个 Top-k 最佳准确率的算术均值。有任一组发散则均值记为不适用。",
        "官方测试集用于选模。实验使用固定种子。", "",
        "| " + " | ".join(header) + " |",
        "| :--- | :--- |" + " ---: |" * 7,
    ]
    for i, ((parameter, buffer), values) in enumerate(zip(PAIRS, rows)):
        label = buffers[i % 4]
        if (parameter, buffer) in BASELINES:
            label += f"（{BASELINES[parameter, buffer]}）"
        texts = []
        for j, (value, highest) in enumerate(zip(values, best)):
            if value is None:
                texts.append("发散" if j < len(KS) else "不适用")
            else:
                text = format_accuracy(value)
                texts.append(f"**{text}**" if value == highest else text)
        lines.append("| " + " | ".join((names[i // 4], label, *texts)) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def save(figure, folder, stem, formats=("png",)):
    paths = []
    try:
        for suffix in formats:
            path = folder / f"{stem}.{suffix}"
            tmp = path.with_suffix(f".{suffix}.tmp")
            try:
                figure.savefig(tmp, format=suffix, dpi=300, facecolor="white")
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
            paths.append(path)
    finally:
        plt.close(figure)
    return paths


def plot_topk(folder, indexed, rows):
    figure, axes = plt.subplots(2, 2, figsize=(10.5, 6.7), sharex=True, sharey=True)
    baseline = float(indexed[(KS[0], *next(iter(BASELINES)))]["best_accuracy"])
    figure.suptitle("Best accuracy across protection levels", fontsize=19, fontweight="bold", color=INK, y=0.97)
    for i, (axis, name) in enumerate(zip(axes.flat, PARAMETERS)):
        axis.set_title(f"({chr(97 + i)}) {name}", loc="left", color=INK, fontsize=13, fontweight="semibold")
        axis.axhline(baseline, color=MUTED, linestyle=":", linewidth=1.5)
        for j in range(len(BUFFERS)):
            y = [float(v) if v is not None else math.nan for v in rows[i * 4 + j][:-1]]
            color, style, marker, size, fill = STYLE[j]
            axis.plot(KS, y, color=color, linestyle=style, marker=marker, markersize=size, markerfacecolor=fill,
                      linewidth=1.5, markeredgewidth=1.2)
        axis.set_xticks(KS, [f"{k}" for k in KS])
        axis.yaxis.grid(color=GRID, linewidth=0.75)
        axis.set_axisbelow(True)
        axis.tick_params(length=0, pad=5)
    observed = [float(value) for row in rows for value in row[:-1] if value is not None]
    axes[0, 0].set_ylim(min(observed) - 0.9, max(observed) + 1.0)
    figure.supxlabel("Protected Top-k", y=0.16, fontsize=11, color=INK)
    figure.supylabel("Accuracy (%)", x=0.025, fontsize=11, color=INK)
    handles = [
        Line2D([], [], color=color, linestyle=style, marker=marker, markersize=size, markerfacecolor=fill,
               linewidth=1.5, label=name)
        for name, (color, style, marker, size, fill) in zip(BUFFERS, STYLE)
    ]
    handles.append(Line2D([], [], color=MUTED, linestyle=":", label=f"All-Shield ({baseline:.2f}%)"))
    figure.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.075), ncol=5, frameon=False,
                  fontsize=9, title="BN buffers", title_fontsize=10)
    overlap = all(None not in rows[i + 1][:-1] and rows[i + 1][:-1] == rows[i + 3][:-1]
                  for i in range(0, len(rows), 4))
    missing = "Missing points indicate numerical divergence."
    note = f"Updated-buffer curves overlap exactly. {missing}" if overlap else missing
    figure.text(0.5, 0.043, note, ha="center", color=MUTED, fontsize=9)
    figure.text(0.5, 0.018, "Panels describe known parameters. Unknown parameters start from public initialization and are trainable.",
                ha="center", color=MUTED, fontsize=9)
    figure.subplots_adjust(left=0.085, right=0.975, top=0.89, bottom=0.21, hspace=0.28, wspace=0.16)
    return save(figure, folder, "topk_accuracy")


def draw_cell(axis, x, y, value, scale, *, top=False, missing="N/A", baseline=None):
    cmap = matplotlib.colormaps["Blues"]
    color = cmap(scale(float(value))) if value is not None else MISSING
    luminance = sum(weight * component for weight, component in zip((0.2126, 0.7152, 0.0722), color)) if (
        value is not None
    ) else 1.0
    foreground = "white" if luminance < 0.50 else INK if value is not None else MISSING_TEXT
    axis.add_patch(Rectangle((x, y), 1, 1, facecolor=color, edgecolor="white", linewidth=0.8))
    axis.text(x + 0.5, y + (0.41 if baseline else 0.5), format_accuracy(value) if value is not None else missing,
              ha="center", va="center", color=foreground, fontsize=10.5, fontweight="bold" if top else "normal")
    if baseline:
        axis.text(x + 0.5, y + 0.74, baseline, ha="center", va="center", color=foreground, fontsize=8)


def colorbar(figure, cax, scale, label="Accuracy (%)"):
    mappable = matplotlib.cm.ScalarMappable(norm=scale, cmap="Blues")
    bar = figure.colorbar(mappable, cax=cax)
    bar.solids.set_rasterized(False)
    bar.set_label(label, color=INK, labelpad=9)
    bar.outline.set_visible(False)


def plot_mean(folder, rows, best):
    figure = plt.figure(figsize=(9.4, 5.6))
    axis = figure.add_axes([0.25, 0.15, 0.63, 0.65])
    values = [float(row[-1]) for row in rows if row[-1] is not None]
    scale = Normalize(min(values) - 0.15, max(values) + 0.15)
    for i, (pair, row) in enumerate(zip(PAIRS, rows)):
        top = row[-1] is not None and row[-1] == best[-1]
        draw_cell(axis, i % 4, i // 4, row[-1], scale, top=top, baseline=BASELINES.get(pair))
        if top:
            axis.add_patch(Rectangle((i % 4 + 0.025, i // 4 + 0.025), 0.95, 0.95,
                                     fill=False, edgecolor="#e58e28", linewidth=2.0))
    axis.set_xlim(0, 4)
    axis.set_ylim(4, 0)
    axis.set_xticks([j + 0.5 for j in range(4)], [name.replace(" & ", "\n") for name in BUFFERS])
    axis.set_yticks([j + 0.5 for j in range(4)], PARAMETERS)
    axis.xaxis.tick_top()
    axis.tick_params(length=0, pad=8, labelsize=9)
    axis.set_ylabel("Known private parameters", labelpad=12, color=INK)
    axis.spines[:].set_visible(False)
    cax = figure.add_axes([0.905, 0.19, 0.014, 0.55])
    colorbar(figure, cax, scale, "Mean best accuracy (%)")
    figure.suptitle("Mean best accuracy across Top-10 to Top-15", fontweight="bold", fontsize=17, color=INK, y=0.98)
    figure.text(0.56, 0.90, "Batch normalization buffers", ha="center", color=MUTED, fontsize=10)
    figure.text(0.5, 0.075, "Bold values and outlines mark the highest mean, including ties.", ha="center",
                color=MUTED, fontsize=9)
    figure.text(0.5, 0.04, "N/A indicates at least one diverged Top-k run. Every reported mean uses all six values.",
                ha="center", color=MUTED, fontsize=9)
    return save(figure, folder, "mean_accuracy_heatmap")


def plot_heatmap(folder, rows, best):
    figure = plt.figure(figsize=(12.3, 10.0))
    axis = figure.add_axes([0.025, 0.115, 0.89, 0.79])
    vals = [float(value) for row in rows for value in row if value is not None]
    scale = Normalize(min(vals), max(vals))
    axis.set_xlim(-3.7, 7)
    axis.set_ylim(16, -0.9)
    axis.axis("off")
    for j, label in enumerate([*(f"Top-{k}" for k in KS), "Mean"]):
        axis.text(j + 0.5, -0.42, label, fontsize=10.5, color=INK, fontweight="bold", ha="center", va="center")
    axis.text(-3.55, -0.42, "Parameters", fontsize=11, color=INK, fontweight="bold", va="center")
    axis.text(-1.75, -0.42, "Buffers", fontsize=11, color=INK, fontweight="bold", va="center")
    for i, (pair, values) in enumerate(zip(PAIRS, rows)):
        if i % 4 == 0:
            axis.add_patch(Rectangle((-3.7, i), 1.8, 4, facecolor="#e5eef5", edgecolor="white", linewidth=1))
            axis.text(-2.8, i + 2, PARAMETERS[i // 4].replace(" & ", " &\n"), ha="center", va="center",
                      fontsize=10.5, color=INK, fontweight="semibold")
        baseline = BASELINES.get(pair)
        axis.add_patch(Rectangle((-1.9, i), 1.9, 1, facecolor="#f0f5f8", edgecolor="white", linewidth=1))
        axis.text(-1.75, i + (0.40 if baseline else 0.5), BUFFERS[i % 4], va="center", fontsize=10, color=INK)
        if baseline:
            axis.text(-1.75, i + 0.73, baseline, va="center", fontsize=8, color=MUTED, fontweight="semibold")
        for j, value in enumerate(values):
            draw_cell(axis, j, i, value, scale, top=value is not None and value == best[j],
                      missing="Diverged" if j < len(KS) else "N/A")
    for y in (0, 4, 8, 12, 16):
        axis.hlines(y, -3.7, 7, color="#a8bccd", linewidth=1.05)
    axis.vlines(6, -0.78, 16, color="#59768e", linewidth=1.2)
    colorbar(figure, figure.add_axes([0.932, 0.19, 0.013, 0.64]), scale)
    figure.suptitle("Best accuracy by parameter and buffer policy", fontweight="bold", fontsize=20, color=INK, y=0.973)
    figure.text(0.5, 0.919, "Policies apply to known private parameters. Unknown parameters use public initialization and are trainable.\n"
                "Public initialization includes B’s independently initialized classifier.",
                ha="center", color=MUTED, fontsize=10)
    figure.text(0.5, 0.075, "Bold values mark column maxima, including ties. Diverged runs have no reported best accuracy.",
                ha="center", color=MUTED, fontsize=10)
    figure.text(0.5, 0.047, "Mean is reported only when all six Top-k runs finish. The official test set was used to select the best epoch.",
                ha="center", color=MUTED, fontsize=10)
    return save(figure, folder, "accuracy_heatmap", ("png", "pdf"))


def report_results(folder: Path) -> list[Path]:
    indexed = load_results(folder)
    rows = accuracy_rows(indexed)
    best = maxima(rows)
    paths = [write_csv(folder, indexed), write_markdown(folder, rows, best)]
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False}):
        paths.extend(plot_topk(folder, indexed, rows))
        paths.extend(plot_mean(folder, rows, best))
        paths.extend(plot_heatmap(folder, rows, best))
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    settings, _ = train.read_settings()
    parser.add_argument("results", nargs="?", type=Path,
                        default=ROOT / "results" / train.LAB / train.lab01.run_path(settings))
    args = parser.parse_args()
    for path in report_results(args.results):
        print(path)


if __name__ == "__main__":
    main()
