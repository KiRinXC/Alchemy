"""从 E0057 等范数真配构造分别导出卷积和 BN 仿射。"""

from torch import Tensor

from autopaper.experiments.E0046.method import interpolate_convolutions
from autopaper.experiments.E0057.method import combine_query
from autopaper.src.inputs import CandidateInputs


def combine(inputs: CandidateInputs, *, family: str) -> tuple[dict[str, Tensor], dict]:
    """只在指定参数族使用 E0057 真配初值，其余采用 I_conv。"""
    midpoint, _ = interpolate_convolutions(inputs)
    fitted, diagnostics = combine_query(inputs)
    dimensions = {"conv": 4, "bn": 1}
    selected = {name: value for name, value in fitted.items() if value.ndim == dimensions[family]}
    norms = diagnostics.get("offsets_by_family_norm")
    return midpoint | selected, {
        "anchor": "I_conv", "source": "E0057.combine_query", "retained_family": family,
        "retained_tensors": len(selected),
        "retained_offset_norm": norms[family]["exported"]["query"] if norms else 0.0,
    }


def combine_query_conv(inputs: CandidateInputs) -> tuple[dict[str, Tensor], dict]:
    """只保留真配构造的九个卷积。"""
    return combine(inputs, family="conv")


def combine_query_affine(inputs: CandidateInputs) -> tuple[dict[str, Tensor], dict]:
    """只保留真配构造的二十个 BN 模块的仿射。"""
    return combine(inputs, family="bn")


CONSTRUCTORS = {"C_query_conv": combine_query_conv, "C_query_affine": combine_query_affine}
