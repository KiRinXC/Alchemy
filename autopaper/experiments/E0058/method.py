"""组合可见卷积的等权插值和公共 BN 仿射。"""

from torch import Tensor

from autopaper.experiments.E0046.method import interpolate_convolutions
from autopaper.src.inputs import CandidateInputs


def interpolate_with_public_affine(inputs: CandidateInputs) -> tuple[dict[str, Tensor], dict]:
    """保留 I_conv 的卷积，只将可见 BN 仿射换回公共值。"""
    parameters, diagnostics = interpolate_convolutions(inputs)
    for name, value in parameters.items():
        # 当前可见参数由四维卷积和一维 BN 仿射组成。
        if value.ndim == 1:
            parameters[name] = inputs.public_state[name]
    return parameters, {**diagnostics, "bn_affine_source": "public"}


CONSTRUCTORS = {"I_conv_public_affine": interpolate_with_public_affine}
