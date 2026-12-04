"""对可见 BN1–Conv2 的两源仿射半径做联合尺度对齐。"""

import torch
from torch import Tensor

from autopaper.experiments.E0046.method import interpolate_all
from autopaper.src.inputs import CandidateInputs


def align_channels(
    public_affine: Tensor, task_affine: Tensor, public_weight: Tensor, task_weight: Tensor,
    midpoint_affine: Tensor, midpoint_weight: Tensor,
) -> tuple[Tensor, Tensor, dict]:
    """仅在有效且不同的仿射通道合并归一化后的两源卷积。"""
    public, task = public_affine.double(), task_affine.double()
    r_public, r_task = public.norm(dim=0), task.norm(dim=0)
    r_midpoint = ((public + task) / 2).norm(dim=0)
    scale_floor = 1e-12 * torch.maximum(r_public, r_task).clamp_min(1)
    eligible = (r_public > scale_floor) & (r_task > scale_floor) & (r_midpoint > scale_floor)
    distinct = (public != task).any(dim=0)
    candidates = torch.where(eligible & distinct)[0]
    q = (public[:, candidates] / r_public[candidates] + task[:, candidates] / r_task[candidates]) / 2
    r_q = q.norm(dim=0)
    usable = r_q > 1e-12
    active = candidates[usable]
    affine = midpoint_affine.clone()
    weight = midpoint_weight.clone()
    radii_ratio = r_task[r_public > scale_floor] / r_public[r_public > scale_floor]
    max_coefficient_sum = 1.0 if active.numel() < midpoint_affine.shape[1] else 0.0
    if active.numel():
        scale = r_q[usable] / r_midpoint[active]
        affine[:, active] = (q[:, usable] / scale).to(affine.dtype)
        public_coefficient = 0.5 * scale * r_public[active]
        task_coefficient = 0.5 * scale * r_task[active]
        weight[:, active] = (
            public_weight[:, active].double() * public_coefficient[None, :, None, None]
            + task_weight[:, active].double() * task_coefficient[None, :, None, None]
        ).to(weight.dtype)
        max_coefficient_sum = max(max_coefficient_sum, float((public_coefficient + task_coefficient).max()))
    radius_deviation = (affine.double().norm(dim=0) - r_midpoint).abs()
    diagnostics = {
        "channels": midpoint_affine.shape[1],
        "active_channels": active.numel(),
        "same_affine_channels": int((~distinct).sum()),
        "degenerate_distinct_channels": int(distinct.sum()) - active.numel(),
        "task_to_public_radius_p05_p50_p95": (
            torch.quantile(radii_ratio, radii_ratio.new_tensor([0.05, 0.5, 0.95])).tolist()
            if radii_ratio.numel() else None
        ),
        "affine_radius_max_abs_deviation": float(radius_deviation.max()),
        "max_effective_coefficient_sum": max_coefficient_sum,
    }
    return affine, weight, diagnostics


def combine(inputs: CandidateInputs, *, component: str) -> tuple[dict[str, Tensor], dict]:
    """从全参数等权初值构造联合方案或单分量对照。"""
    parameters, _ = interpolate_all(inputs)
    convolution_names = sorted(name for name in parameters if name.endswith(".conv2.weight"))
    if len(convolution_names) != 3:
        raise ValueError("当前协议要求恰好三个可见残差块 Conv2。")
    diagnostics = {}
    for name in convolution_names:
        block = name.removesuffix(".conv2.weight")
        gamma, beta = f"{block}.bn1.weight", f"{block}.bn1.bias"
        if not {gamma, beta} <= parameters.keys():
            raise ValueError(f"Conv2 对应的 BN1 仿射必须全部可见：{block}")
        public, task = inputs.public_state, inputs.task_parameters
        affine, weight, diagnostics[name] = align_channels(
            torch.stack((public[gamma], public[beta])), torch.stack((task[gamma], task[beta])),
            public[name], task[name], torch.stack((parameters[gamma], parameters[beta])), parameters[name],
        )
        if component in {"joint", "affine"}:
            parameters[gamma], parameters[beta] = affine.unbind()
        if component in {"joint", "conv"}:
            parameters[name] = weight
    return parameters, {"component": component, "convolutions": diagnostics}


def combine_joint(inputs: CandidateInputs) -> tuple[dict[str, Tensor], dict]:
    """写回对齐后的 BN1 仿射和 Conv2。"""
    return combine(inputs, component="joint")


def combine_conv(inputs: CandidateInputs) -> tuple[dict[str, Tensor], dict]:
    """只写回对齐后的 Conv2。"""
    return combine(inputs, component="conv")


def combine_affine(inputs: CandidateInputs) -> tuple[dict[str, Tensor], dict]:
    """只写回对齐后的 BN1 仿射。"""
    return combine(inputs, component="affine")


def replace_visible(inputs: CandidateInputs) -> tuple[dict[str, Tensor], dict]:
    """直接替换全部可见参数。"""
    return inputs.task_parameters, {"source": "task"}


CONSTRUCTORS = {
    "C_joint": combine_joint,
    "C_conv": combine_conv,
    "C_affine": combine_affine,
    "H": replace_visible,
}
