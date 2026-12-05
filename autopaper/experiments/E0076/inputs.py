"""读取 E7 指定可见性下玩家 B 的发布包。"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor

from autopaper.experiments.E0072.inputs import visible_template as reference_template
from autopaper.experiments.E0074.inputs import validate_bundle

HERE = Path(__file__).resolve().parent
RELEASE = HERE / "release"
TEACHERS = ("E7",)
VISIBILITIES = ("blackbox", "bnfc")
FORMAT = "E0076_cifar100_ce_v1"


def bundle_path(teacher: str, visibility: str) -> Path:
    """定位对应条件的独立发布文件。"""
    if teacher not in TEACHERS or visibility not in VISIBILITIES:
        raise ValueError(f"未知 E0076 条件：{teacher}/{visibility}")
    return RELEASE / f"{teacher}_{visibility}.pth"


def visible_template(visibility: str) -> dict[str, Tensor]:
    """用公开结构确定可见张量的键、形状和精度。"""
    if visibility not in VISIBILITIES:
        raise ValueError(f"未知 E0076 可见性：{visibility}")
    return reference_template(visibility)


def load_bundle(teacher: str, visibility: str) -> dict:
    """在 CPU 仅读取并核验对应条件的发布文件。"""
    bundle = torch.load(bundle_path(teacher, visibility), map_location="cpu", weights_only=True)
    validate_bundle(bundle, teacher, visibility, FORMAT, visible_template(visibility))
    return bundle
