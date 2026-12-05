"""仅为 E0075 补制 FC-only 包，并核验 E0072 的原有条件。"""

from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch

from autopaper.experiments.E0072 import inputs as reference
from autopaper.experiments.E0074 import prepare as ablation
from autopaper.experiments.E0075 import inputs


def load_teacher(teacher: str):
    """复用固定旧 A 和新 A 的可信 CPU 核验。"""
    if teacher not in inputs.TEACHERS:
        raise ValueError(f"未知 A 条件：{teacher}")
    return ablation.load_teacher("E0" if teacher == "old" else "E5")


def prepare_teacher(teacher: str, images: torch.Tensor | None) -> torch.Tensor:
    model, digest = load_teacher(teacher)
    state = model.state_dict()
    baseline = reference.load_bundle(teacher, "blackbox")
    if baseline["metadata"]["teacher_sha256"] != digest or (
        images is not None and not torch.equal(baseline["images"], images)
    ):
        raise ValueError(f"{teacher} 的 E0072 旧包不符合锁定教师或查询图序。")
    images = baseline["images"]
    probabilities = baseline["probabilities"]
    for visibility in ("top10", "bnfc"):
        bundle = reference.load_bundle(teacher, visibility)
        if (bundle["metadata"]["teacher_sha256"] != digest or not torch.equal(bundle["images"], images)
                or not torch.equal(bundle["probabilities"], probabilities)
                or any(not torch.equal(value, state[name]) for name, value in bundle["visible_state"].items())):
            raise ValueError(f"{teacher}/{visibility} 的源包张量不符。")

    expected = inputs.visible_template("fc_only")
    if state.keys() - expected.keys() != reference.HEAD or len(expected) != 120:
        raise ValueError("FC-only 须公开 20 个卷积和 100 个 BN 张量，隐藏完整分类头。")
    ablation.save_bundle(inputs.bundle_path(teacher, "fc_only"), teacher, "fc_only", inputs.FORMAT, expected,
                         model, digest, images, probabilities)
    print(f"{teacher}/fc_only 公开 {len(expected)} 个状态张量、"
          f"{sum(value.numel() for value in expected.values()):,} 个状态元素。", flush=True)
    return images


def main() -> None:
    torch.set_num_threads(4)
    images = None
    for teacher in inputs.TEACHERS:
        images = prepare_teacher(teacher, images)


if __name__ == "__main__":
    main()
