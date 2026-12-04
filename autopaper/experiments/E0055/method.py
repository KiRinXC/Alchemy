"""匹配全局有效位移范数并对称调整前后卷积的位移分配。"""

import math

from torch import Tensor

from autopaper.experiments.E0046.method import interpolate_convolutions
from autopaper.experiments.E0052.method import CENTER
from autopaper.src.inputs import CandidateInputs

ANGLE = 0.15


def combine(inputs: CandidateInputs, *, direction: int) -> tuple[dict[str, Tensor], dict]:
    """仅沿两源位移调整可见卷积，保持公共边界和无效外围。"""
    midpoint, _ = interpolate_convolutions(inputs)
    groups = {"earlier": [], "later": []}
    for name, tensor in midpoint.items():
        if tensor.ndim != 4:
            continue
        late = name.startswith("layer4.") and tensor.shape[-2:] == (3, 3)
        index = CENTER if late else (...,)
        public, task = inputs.public_state[name][index], inputs.task_parameters[name][index]
        groups["later" if late else "earlier"].append((name, index, public, task.double() - public.double()))
    if (len(groups["earlier"]), len(groups["later"])) != (6, 3):
        raise ValueError("当前分组要求六个完整卷积和三个 stage4 中心卷积。")

    energy = {group: sum(float(delta.square().sum()) for _, _, _, delta in layers)
              for group, layers in groups.items()}
    earlier, later = energy["earlier"], energy["later"]
    total = earlier + later
    diagnostics = {
        "direction": "earlier" if direction > 0 else "later",
        "target_angle_radians": ANGLE,
        "source_energy": energy,
        "later_source_energy_fraction": later / total if total else None,
        "layers": {group: sorted(name for name, _, _, _ in layers) for group, layers in groups.items()},
    }
    if min(earlier, later) <= 1e-24 * total:
        return midpoint, {**diagnostics, "skip_reason": "degenerate_group_energy"}

    cosine, sine = math.cos(ANGLE), direction * math.sin(ANGLE)
    coefficients = {
        "earlier": 0.5 * (cosine + sine * math.sqrt(later / earlier)),
        "later": 0.5 * (cosine - sine * math.sqrt(earlier / later)),
    }
    norm_sq, dot = 0.0, 0.0
    for group, layers in groups.items():
        for name, index, public, delta in layers:
            target = midpoint[name][index]
            target.copy_((public.double() + coefficients[group] * delta).to(target.dtype))
            update = target.double() - public.double()
            norm_sq += float(update.square().sum())
            dot += float((update * delta).sum())
    relative_norm = math.sqrt(norm_sq / total)
    alignment = dot / math.sqrt(norm_sq * total)
    return midpoint, {
        **diagnostics, "skip_reason": None, "coefficients": coefficients,
        "exported_relative_norm": relative_norm,
        "exported_angle_radians": math.acos(max(-1.0, min(1.0, alignment))),
    }


def combine_earlier(inputs: CandidateInputs) -> tuple[dict[str, Tensor], dict]:
    """把更多有效位移分配给前部完整卷积。"""
    return combine(inputs, direction=1)


def combine_later(inputs: CandidateInputs) -> tuple[dict[str, Tensor], dict]:
    """把更多有效位移分配给后部三个中心卷积。"""
    return combine(inputs, direction=-1)


CONSTRUCTORS = {"C_earlier": combine_earlier, "C_later": combine_later}
