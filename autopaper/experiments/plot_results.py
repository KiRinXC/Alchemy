"""从已完成组的逐轮记录绘制 H/P 学习曲线。"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

HERE = Path(__file__).resolve().parent
TEMPERATURES = {"E0001": 1, "E0002": 4, "E0003": 4}
SOURCES = {"H": "H · Mixed task and public state", "P": "P · Public state"}
METHODS = {
    "sgd_reference": ("SGD reference", "#505866", "--"),
    "joint": ("Adam joint", "#20689c", ":"),
    "probe_once_fixed": ("Once, then fixed", "#b46419", "-."),
    "probe_refresh": ("Refresh each epoch", "#058069", "-"),
}
ANCHOR_METHODS = {
    "sgd_reference": METHODS["sgd_reference"],
    "l2_anchor": ("L² anchor", "#b46419", "-."),
    "mixconnect": ("MixConnect", "#058069", "-"),
}
EPOCHS = range(1, 101)


def read_runs(folder: Path, methods=METHODS) -> dict[tuple[str, str], dict[int, list[float]]]:
    """纳入标记完成且具有完整 100 轮记录的每个种子。"""
    runs = {(source, method): {} for source in SOURCES for method in methods}
    for seed_folder in (folder / "results").glob("b_seed_*"):
        seed_text = seed_folder.name.removeprefix("b_seed_")
        if not seed_folder.is_dir() or not seed_text.isdecimal():
            continue
        for (source, method), curves in runs.items():
            group = seed_folder / source / method
            summary_path = group / "summary.json"
            if not summary_path.is_file():
                continue
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if summary["status"] != "complete":
                continue
            with (group / "history.csv").open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            if summary["epochs_completed"] != len(EPOCHS) or [int(row["epoch"]) for row in rows] != list(EPOCHS):
                raise ValueError(f"已完成组的轮次记录不完整：{group}")
            values = [float(row["test_accuracy"]) for row in rows]
            if not all(0 <= value <= 100 for value in values) or not math.isclose(
                values[-1], float(summary["final_accuracy"]), rel_tol=0, abs_tol=1e-9
            ):
                raise ValueError(f"已完成组的准确率与摘要不符：{group}")
            curves[int(seed_text)] = values
    return runs


def paired_anchor_runs(folder: Path) -> tuple[dict, list[int]]:
    """只取 E0002 SGD 和 E0003 两种规则均有完整 H/P 的共同种子。"""
    runs = read_runs(HERE / "E0002", ("sgd_reference",)) | read_runs(folder, ("l2_anchor", "mixconnect"))
    seeds = sorted(set.intersection(*(set(curves) for curves in runs.values())))
    if not seeds:
        raise ValueError("E0003 暂无三个规则的 H/P 均完成的共同种子。")
    return {group: {seed: curves[seed] for seed in seeds} for group, curves in runs.items()}, seeds


def report_visible_displacements(folder: Path, seeds: list[int]) -> None:
    """用同一组合法可见参数键对齐三种规则的末态相对位移。"""
    import torch

    torch.set_num_threads(2)
    print("Epoch 100 visible-parameter relative displacement (49 tensors)")
    print(f"{'B seed':>6} {'Source':>6} {'SGD':>10} {'L² anchor':>10} {'MixConnect':>10}")
    for seed in seeds:
        bundle = torch.load(HERE.parent / "inputs" / f"top12_b_seed_{seed}.pth", map_location="cpu", weights_only=True)
        visible = bundle["task_parameters"]
        if len(visible) != 49 or not visible.keys().isdisjoint(bundle["protected"]):
            raise ValueError(f"B seed {seed} 发布包的可见参数键不符。")
        for source in SOURCES:
            reference = HERE / "E0002" / "results" / f"b_seed_{seed}" / source / "sgd_reference" / "weights"
            initial = torch.load(reference / "initial.pth", map_location="cpu", weights_only=True)["state_dict"]
            last = torch.load(reference / "last.pth", map_location="cpu", weights_only=True)["state_dict"]
            centers = visible if source == "H" else bundle["public_state"]
            if any(not torch.equal(initial[name], centers[name]) for name in visible):
                raise ValueError(f"SGD 对照的可见参数初值与合法中心不符：{reference}")
            delta = sum((last[name] - initial[name]).square().sum() for name in visible)
            scale = sum(initial[name].square().sum() for name in visible)
            displacements = [(delta / scale.clamp_min(1e-12)).sqrt().item()]
            for method in ("l2_anchor", "mixconnect"):
                path = folder / "results" / f"b_seed_{seed}" / source / method / "diagnostics.json"
                rows = json.loads(path.read_text(encoding="utf-8"))
                row = next(entry for entry in rows if entry["epoch"] == EPOCHS[-1])
                displacements.append(row["visible_relative_displacement"])
            print(f"{seed:>6} {source:>6}" + "".join(f" {value:>10.6f}" for value in displacements))


def plot_results(experiment: str) -> Path:
    """绘制逐轮均值与已观测范围，并输出第 100 轮统计。"""
    folder = HERE / experiment
    methods, paired_seeds = METHODS, []
    if experiment == "E0003":
        methods = ANCHOR_METHODS
        runs, paired_seeds = paired_anchor_runs(folder)
    else:
        runs = read_runs(folder)
    if not any(runs.values()):
        raise ValueError(f"{experiment} 暂无可绘制的完整训练组。")

    os.environ["MPLCONFIGDIR"] = str(HERE.parent / ".local/cache/matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    print(f"{experiment} · T{TEMPERATURES[experiment]} · Epoch 100 accuracy (%)")
    with plt.rc_context({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10}):
        fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6), sharex=True, sharey=True)
        for axis, (source, title) in zip(axes, SOURCES.items()):
            for method, (label, color, style) in methods.items():
                curves = runs[source, method]
                seeds = sorted(curves)
                count = len(seeds)
                if not count:
                    print(f"{source}/{method}  n=0")
                    continue
                values = np.asarray([curves[seed] for seed in seeds])
                final = values[:, -1]
                sd = f"{final.std(ddof=1):.3f}" if count > 1 else "NA"
                by_seed = ", ".join(f"{seed}={score:.2f}" for seed, score in zip(seeds, final))
                detail = f"seeds [{by_seed}]"
                if paired_seeds and method != "sgd_reference":
                    baseline = runs[source, "sgd_reference"]
                    paired = ", ".join(f"{seed}={score - baseline[seed][-1]:+.2f}" for seed, score in zip(seeds, final))
                    detail += f"  vs SGD (pp) [{paired}]"
                print(f"{source}/{method}  n={count}  mean={final.mean():.3f}  sd={sd}  {detail}")
                if count >= 2:
                    axis.fill_between(EPOCHS, values.min(axis=0), values.max(axis=0), color=color, alpha=0.13)
                axis.plot(EPOCHS, values.mean(axis=0), label=f"{label} (n={count})", color=color,
                          linestyle=style, linewidth=1.8)
            axis.set_title(title, loc="left", fontsize=11)
            axis.set_xticks([1, 20, 40, 60, 80, 100])
            axis.set_xlim(1, 100)
            axis.grid(axis="y", alpha=0.2)
            if axis.lines:
                axis.legend(loc="lower right", fontsize=8, frameon=False)
            else:
                axis.text(0.5, 0.5, "No completed runs", transform=axis.transAxes, ha="center")

        axes[0].set_ylim(bottom=0)
        axes[0].set_ylabel("Official test accuracy (%)")
        fig.suptitle(f"{experiment} · CIFAR-100 · T{TEMPERATURES[experiment]}", fontweight="bold")
        fig.supxlabel("Epoch", y=0.105)
        seed_note = "n counts paired B seeds." if paired_seeds else "n counts B seeds."
        fig.text(0.5, 0.04, f"Official test set reused for model selection. {seed_note} "
                 "Shading shows observed min–max (n ≥ 2).", ha="center", fontsize=9)
        fig.subplots_adjust(left=0.09, right=0.98, bottom=0.21, top=0.84, wspace=0.11)

        destination = folder / "learning_curves.png"
        temporary = destination.with_suffix(".png.tmp")
        try:
            fig.savefig(temporary, format="png", dpi=180)
            temporary.replace(destination)
        finally:
            plt.close(fig)
            temporary.unlink(missing_ok=True)
    if paired_seeds:
        report_visible_displacements(folder, paired_seeds)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiments", nargs="+", choices=TEMPERATURES, help="要绘制的实验编号")
    args = parser.parse_args()
    for experiment in dict.fromkeys(args.experiments):
        print(plot_results(experiment).relative_to(HERE.parent))


if __name__ == "__main__":
    main()
