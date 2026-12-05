"""读取 E0075 的单个可见性条件；沿用 E0072 已核验的三种发布包。"""

from pathlib import Path

import torch

from autopaper.experiments.E0072 import inputs as reference
from autopaper.experiments.E0074.inputs import validate_bundle

HERE = Path(__file__).resolve().parent
RELEASE = HERE / "release"
TEACHERS = reference.TEACHERS
VISIBILITIES = ("blackbox", "fc_only", "bnfc", "top10")
FORMAT = "E0075_cifar100_fc_only_v1"


def visible_template(visibility: str) -> dict:
    """FC-only 公开全部卷积及全部 BN 状态。"""
    if visibility == "fc_only":
        return reference.visible_template("top10") | reference.visible_template("bnfc")
    return reference.visible_template(visibility)


def bundle_path(teacher: str, visibility: str) -> Path:
    if teacher not in TEACHERS or visibility not in VISIBILITIES:
        raise ValueError(f"未知 E0075 条件：{teacher}/{visibility}")
    if visibility == "fc_only":
        return RELEASE / f"{teacher}_fc_only.pth"
    return reference.bundle_path(teacher, visibility)


def load_bundle(teacher: str, visibility: str) -> dict:
    """按条件仅打开原包或一个 FC-only 包。"""
    path = bundle_path(teacher, visibility)
    if visibility != "fc_only":
        return reference.load_bundle(teacher, visibility)
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    validate_bundle(bundle, teacher, visibility, FORMAT, visible_template(visibility))
    return bundle
