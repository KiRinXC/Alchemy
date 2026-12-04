"""保留任务状态和任务仿射半径，只写回两源仿射角平分方向。"""

import torch
from torch import Tensor

from autopaper.src.inputs import CandidateInputs

LAYERS = ("layer3.1.bn1", "layer4.0.bn1", "layer4.1.bn1")


def align_affine(public: Tensor, task: Tensor) -> tuple[Tensor, dict]:
    """以两源单位方向的平均重定向任务仿射，退化通道保留任务值。"""
    p, a = public.double(), task.double()
    r_public, r_task = p.norm(dim=0), a.norm(dim=0)
    r_midpoint = ((p + a) / 2).norm(dim=0)
    # 沿用 E0048 的相对半径阈值及单位方向阈值。
    scale_floor = 1e-12 * torch.maximum(r_public, r_task).clamp_min(1)
    distinct = (public != task).any(dim=0)
    eligible = (r_public > scale_floor) & (r_task > scale_floor) & (r_midpoint > scale_floor)
    candidates = torch.where(distinct & eligible)[0]
    q = (p[:, candidates] / r_public[candidates] + a[:, candidates] / r_task[candidates]) / 2
    q_radius = q.norm(dim=0)
    usable = q_radius > 1e-12
    active = candidates[usable]
    affine = task.clone()
    affine[:, active] = (q[:, usable] * (r_task[active] / q_radius[usable])).to(task.dtype)

    changed = (affine != task).any(dim=0)
    after, before = affine[:, changed].double(), a[:, changed]
    task_radius = r_task[changed]
    relative_radius_error = (after.norm(dim=0) - task_radius).abs() / task_radius
    cross = (before[0] * after[1] - before[1] * after[0]).abs()
    angles = torch.atan2(cross, (before * after).sum(dim=0))
    return affine, {
        "channels": task.shape[1],
        "active_channels": active.numel(),
        "changed_channels": angles.numel(),
        "degenerate_distinct_channels": int(distinct.sum()) - active.numel(),
        "max_relative_error_to_task_radius": float(relative_radius_error.max()) if angles.numel() else 0.0,
        "median_angle_to_task_radians": float(angles.quantile(0.5)) if angles.numel() else None,
        "p90_angle_to_task_radians": float(angles.quantile(0.9)) if angles.numel() else None,
    }


def combine_h_angle(inputs: CandidateInputs) -> tuple[dict[str, Tensor], dict]:
    """从直接替换 H 导出初始化，只移动三个可见 BN1 的仿射角。"""
    parameters = dict(inputs.task_parameters)
    diagnostics = {}
    for name in LAYERS:
        gamma, beta = f"{name}.weight", f"{name}.bias"
        if not {gamma, beta} <= parameters.keys():
            raise ValueError(f"角平分方向要求可见的 BN1 仿射：{name}")
        public, task = (torch.stack((state[gamma], state[beta]))
                        for state in (inputs.public_state, parameters))
        affine, diagnostics[name] = align_affine(public, task)
        parameters[gamma], parameters[beta] = affine.unbind()
    return parameters, {"background": "H", "affine_radius": "H", "bn1": diagnostics}


CONSTRUCTORS = {"C_H_angle": combine_h_angle}
