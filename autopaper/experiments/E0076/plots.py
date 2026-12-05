"""绘制同一 2×2 消融中的合法 A、黑盒 B 与公开卷积 B。"""

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(HERE.parents[2]))

from autopaper.experiments.E0073.plots import LABELS, plt, style
from autopaper.experiments.E0073.report import json_digest, read_json, require
from autopaper.experiments.E0076.report import CELLS, SERIES, STEP

FILENAME = "ablation_factorial.pdf"
BLACKBOX = "#4d6e8c"
BNFC = "#25916d"
TEACHER = "#414141"
PANEL_TITLES = {
    "original": "Original A",
    "reparameterized": "Reparameterized A",
    "ce": "CE only",
    "full": "CE + stripping losses",
}
TICK_LABELS = LABELS | {"within_visibility": "Within\ngroup", "with_blackbox_option": "Black-box\noption"}


def render(folder, document):
    """从同一正式报告绘图，以报告摘要绑定导出图件。"""
    style()
    require(document["experiment"] == "E0076", "图件需要 E0076 正式报告。")
    rows = {(row["teacher"], row["series"]): row for row in document["factorial"]["summary"]}
    figure, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(10, 6.8), layout="constrained")
    x = list(range(len(SERIES)))
    width = 0.32

    measured = [row[key] for row in rows.values()
                for key in ("a_accuracy_pct", "blackbox_accuracy_pct_three_seed_mean", "bnfc_accuracy_pct_three_seed_mean")
                if row[key] is not None]
    upper = min(100, 10 * math.ceil((max(measured) + 9) / 10))
    for axis, (teacher, start, objective) in zip(axes.flat, CELLS, strict=True):
        group = [rows[teacher, series] for series in SERIES]
        a = group[0]["a_accuracy_pct"]
        for metric, direction, color, label in (
            ("blackbox_accuracy_pct", -1, BLACKBOX, "Black-box B"),
            ("bnfc_accuracy_pct", 1, BNFC, "BN+FC B"),
        ):
            positions = [value + direction * (width / 2 + 0.02) for value in x]
            bars = [row[f"{metric}_three_seed_mean"] for row in group]
            axis.bar(positions, [math.nan if value is None else value for value in bars],
                     width=width, color=color, label=label, zorder=3)
            for position, value, row in zip(positions, bars, group, strict=True):
                if value is None:
                    axis.text(position, 1.5, f'{row[f"{metric}_seed_coverage"]}/3', ha="center", fontsize=7)
        axis.axhline(a, color=TEACHER, linewidth=1.1, linestyle=(0, (4, 3)), label="Normal A", zorder=4)
        axis.text(4.46, a + 1.3, f"{a:.2f}%", ha="right", va="bottom", fontsize=8, color=TEACHER)
        axis.set_title(f"{teacher} · {PANEL_TITLES[start]} · {PANEL_TITLES[objective]}", loc="left")
        axis.set_ylim(0, upper)
        axis.set_xlim(-0.55, len(x) - 0.45)
        axis.set_xticks(x, [TICK_LABELS[series] for series in SERIES])
        axis.grid(axis="y", alpha=0.2, zorder=0)

    for axis in axes[:, 0]:
        axis.set_ylabel("Official top-1 accuracy (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes[0, 0].legend(handles, labels, loc="upper center", ncols=3, fontsize=8)
    figure.suptitle(f"A starting state and training objective · {STEP:,} B optimizer steps")
    figure.supxlabel("B means across seeds 42, 1 and 2. Black-box option can select the paired black-box B.",
                     fontsize=9)
    path = folder / "results" / FILENAME
    temporary = path.with_suffix(".pdf.tmp")
    try:
        figure.savefig(temporary, format="pdf", metadata={
            "Title": "E0076 factorial ablation",
            "Subject": f"E0076 official report SHA-256 {json_digest(document)}",
            "CreationDate": None,
        })
        temporary.replace(path)
    finally:
        plt.close(figure)
        temporary.unlink(missing_ok=True)


def verify(folder, document):
    path = folder / "results" / FILENAME
    content = path.read_bytes()
    require(content.startswith(b"%PDF-") and content.rstrip().endswith(b"%%EOF")
            and json_digest(document).encode("ascii") in content,
            f"图件缺失、损坏或与正式报告不符：{path}")


def main():
    document = read_json(HERE / "results" / "official_report.json")
    render(HERE, document)
    verify(HERE, document)


if __name__ == "__main__":
    main()
