"""将六组已完成的阶段轨迹保存为六页 PDF。"""

import csv
import json
import math
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(HERE.parents[1] / ".local" / "cache" / "matplotlib"))

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator

SEEDS = (42, 1, 2)
GENERATORS = ("g1", "g2")
GENERATIONS = tuple(range(7))
STAGE_SITE_COUNTS = (5, 5, 5, 4)
MOMENTS = ("mean_mse", "var_mse")
METRICS = ("holdout_mse", "teacher_agreement_pct")
MARKERS = ("o", "s", "^", "D", "x")


def load_curves(results):
    """校验完成状态和历代胜者，保留 CSV 中的实际数值。"""
    curves = {}
    for seed in SEEDS:
        for generator in GENERATORS:
            folder = results / f"b_seed_{seed}" / generator
            summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
            if summary.get("status") != "complete":
                raise ValueError(f"搜索尚未完成：{folder}")
            with (folder / "history.csv").open(newline="", encoding="utf-8") as stream:
                history = [row for row in csv.DictReader(stream) if row["role"] == "incumbent"]
            stages = []
            for stage, site_count in enumerate(STAGE_SITE_COUNTS, 1):
                rows = sorted((row for row in history if int(row["stage"]) == stage),
                              key=lambda row: int(row["generation"]))
                if tuple(int(row["generation"]) for row in rows) != GENERATIONS:
                    raise ValueError(f"{folder} 的 S{stage} 缺少完整且唯一的第 0–6 代记录。")
                layers = tuple(
                    key.removesuffix(".mean_mse")
                    for key, value in rows[0].items()
                    if key.endswith(".mean_mse") and value
                )
                if len(layers) != site_count:
                    raise ValueError(f"{folder} 的 S{stage} 层数与协议不符。")
                metrics = {}
                for key in (
                    *(f"{layer}.{moment}" for moment in MOMENTS for layer in layers),
                    *METRICS,
                ):
                    values = [float(row[key]) for row in rows]
                    maximum = 100 if key == "teacher_agreement_pct" else math.inf
                    if not all(math.isfinite(value) and 0 <= value <= maximum for value in values):
                        raise ValueError(f"{folder} 的 S{stage} 含无效数值：{key}")
                    metrics[key] = values
                stages.append((layers, metrics))
            if len(history) != len(stages) * len(GENERATIONS):
                raise ValueError(f"{folder} 包含意外的 incumbent 记录。")
            curves[seed, generator] = stages
    return curves


def draw_page(pdf, seed, generator, stages):
    figure, axes = plt.subplots(4, 4, figsize=(17, 12), layout="constrained", sharex=True)
    figure.suptitle(f"E0065  |  B seed {seed}  |  {generator.upper()}  |  Stage incumbents", fontsize=17)
    titles = ("BN mean MSE", "BN variance MSE", "Holdout centered log-probability MSE",
              "Holdout teacher top-1 agreement (%)")
    for axis, title in zip(axes[0], titles, strict=True):
        axis.set_title(title, fontsize=11)

    for stage, (row, (layers, metrics)) in enumerate(zip(axes, stages, strict=True), 1):
        row[0].set_ylabel(f"S{stage}", fontsize=12)
        for axis, moment in zip(row[:2], MOMENTS, strict=True):
            positive = []
            for layer, marker in zip(layers, MARKERS):
                values = metrics[f"{layer}.{moment}"]
                positive.extend(value for value in values if value > 0)
                axis.plot(GENERATIONS, values, label=layer, marker=marker, linewidth=1.3, markersize=3)
            # 对称对数轴保留精确的零，零附近按线性刻度显示。
            if positive:
                axis.set_yscale("symlog", linthresh=min(positive) / 2)
        row[0].legend(loc="best", fontsize=6.5, framealpha=0.9)
        for axis, metric in zip(row[2:], METRICS, strict=True):
            axis.plot(GENERATIONS, metrics[metric], color="#1f5262", marker="o", markersize=3)
            axis.yaxis.set_major_locator(MaxNLocator(nbins=4))
        for axis in row:
            axis.grid(alpha=0.25)
            axis.set_xticks(GENERATIONS)
    for axis in axes[-1]:
        axis.set_xlabel("CMA-ES generation (0 = initial incumbent)")
    pdf.savefig(figure)
    plt.close(figure)


def plot(results):
    """所有输入校验成功后生成 PDF，完成后一次性替换目标文件。"""
    curves = load_curves(results)
    destination = results / "stage_curves.pdf"
    temporary = destination.with_suffix(".tmp")
    try:
        with PdfPages(temporary) as pdf:
            for (seed, generator), stages in curves.items():
                draw_page(pdf, seed, generator, stages)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


if __name__ == "__main__":
    print(plot(HERE / "results"))
