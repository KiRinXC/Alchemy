"""保持 BN1 仿射半径，对照经验门控角与关于原角的反射。"""

from functools import partial

import torch
from torch import Tensor
from torchvision.models import resnet18

from autopaper.experiments.E0048.method import combine_affine
from autopaper.src.inputs import CLASS_COUNT, CandidateInputs
from models.build import ResNet
from randomness import preserve_rng_state

LAYERS = ("layer3.1.bn1", "layer4.0.bn1", "layer4.1.bn1")


@torch.no_grad()
def collect_normalized_inputs(inputs: CandidateInputs, start: dict[str, Tensor]) -> dict[str, Tensor]:
    """按发布批次收集目标 BN 的未仿射标准化输入。"""
    with preserve_rng_state():
        model = ResNet(resnet18(weights=None, num_classes=CLASS_COUNT))
    model.load_state_dict(inputs.public_state | start, strict=True)
    model.train()
    samples = {name: [] for name in LAYERS}

    def collect(name, module, arguments):
        values = arguments[0].double()
        variance, mean = torch.var_mean(values, dim=(0, 2, 3), unbiased=False, keepdim=True)
        normalized = (values - mean) * (variance + module.eps).rsqrt()
        samples[name].append(normalized.movedim(1, 0).flatten(1))

    hooks = [model.get_submodule(name).register_forward_pre_hook(partial(collect, name)) for name in LAYERS]
    try:
        for images in inputs.images.split(64):
            model.features(images)
    finally:
        for hook in hooks:
            hook.remove()
    return {name: torch.cat(rows, dim=1).contiguous() for name, rows in samples.items()}


def comparable_channels(public: Tensor, task: Tensor, start: Tensor) -> Tensor:
    """选择仿射源不同、斜率同号且尺度有效的通道。"""
    p, a = public.double(), task.double()
    r_public, r_task = p.norm(dim=0), a.norm(dim=0)
    r_midpoint = ((p + a) / 2).norm(dim=0)
    scale_floor = 1e-12 * torch.maximum(r_public, r_task).clamp_min(1)
    finite = public.isfinite().all(dim=0) & task.isfinite().all(dim=0) & start.isfinite().all(dim=0)
    # 沿用 E0048 的半径和单位方向阈值，排除其回退到算术中点的通道。
    valid = (r_public > scale_floor) & (r_task > scale_floor) & (r_midpoint > scale_floor)
    q = (p / r_public.clamp_min(1e-12) + a / r_task.clamp_min(1e-12)) / 2
    valid &= (q.norm(dim=0) > 1e-12) & (start.double().norm(dim=0) > 0)
    common_sign = (public[0].sign() == task[0].sign()) & (public[0] != 0)
    return finite & valid & common_sign & (public != task).any(dim=0)


def match_threshold(sorted_x: Tensor, low: Tensor, high: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """定位平均计数附近的排序间隙，并列时取较大可达计数。"""
    c_low = torch.searchsorted(sorted_x, low[:, None], right=True).squeeze(1)
    c_high = torch.searchsorted(sorted_x, high[:, None], right=True).squeeze(1)
    eligible = c_low != c_high
    total = c_low + c_high
    count = (total + 1) // 2
    n = sorted_x.shape[1]
    row = torch.arange(len(count), device=count.device)
    pivot = sorted_x[row, (count - 1).clamp(0, n - 1)]
    left = torch.searchsorted(sorted_x, pivot[:, None]).squeeze(1)
    right = torch.searchsorted(sorted_x, pivot[:, None], right=True).squeeze(1)
    count = torch.where((2 * left - total).abs() < (2 * right - total).abs(), left, right)
    lower = sorted_x[row, (count - 1).clamp(0, n - 1)]
    upper = sorted_x[row, count.clamp(0, n - 1)]
    midpoint = (lower + upper) / 2
    midpoint = torch.where(count == 0, low, torch.where(count == n, high, midpoint))
    return midpoint.clamp(min=low, max=high), eligible, c_low, c_high


def angle(direction: Tensor, affine: Tensor) -> Tensor:
    """测量两仿射向量的绝对夹角。"""
    cross = (direction[0] * affine[1] - direction[1] * affine[0]).abs()
    return torch.atan2(cross, (direction * affine).sum(dim=0))


def align_gates(z: Tensor | None, public: Tensor, task: Tensor, start: Tensor) -> tuple[dict[str, Tensor], dict]:
    """用固定的标准化输入计算经验门控匹配和等角反射。"""
    indices = torch.where(comparable_channels(public, task, start))[0]
    outputs = {group: start.clone() for group in ("gate", "reflected")}
    diagnostics = {
        "channels": start.shape[1], "comparable_channels": indices.numel(),
        "distinct_count_channels": 0, "changed_channels": {"gate": 0, "reflected": 0},
        "gate_fraction_mean_abs_error": None, "max_radius_error": 0.0,
        "max_angle_match_error_radians": 0.0, "median_angle_radians": None,
        "p90_angle_radians": None, "max_angle_radians": None,
        "channels_at_least_0_05_radians": 0, "channels_at_least_0_1_radians": 0,
    }
    if not indices.numel():
        return outputs, diagnostics
    if z is None:
        raise ValueError("可比通道缺少未仿射输入。")

    samples = z[indices]
    p, a, affine = (value[:, indices].double() for value in (public, task, start))
    sign = p[0].sign()
    sorted_x = (sign[:, None] * samples).sort(dim=1).values
    p_threshold, a_threshold = -p[1] / p[0].abs(), -a[1] / a[0].abs()
    low, high = torch.minimum(p_threshold, a_threshold), torch.maximum(p_threshold, a_threshold)
    threshold, eligible, low_count, high_count = match_threshold(sorted_x, low, high)
    radius = affine.norm(dim=0)
    middle = affine / radius
    direction = torch.stack((sign, -threshold)) / torch.hypot(torch.ones_like(threshold), threshold)
    reflected = 2 * (direction * middle).sum(dim=0) * middle - direction
    diagnostics["distinct_count_channels"] = int(eligible.sum())
    for group, candidate in (("gate", direction), ("reflected", reflected)):
        values = (candidate * radius).to(start.dtype)
        outputs[group][:, indices[eligible]] = values[:, eligible]
        diagnostics["changed_channels"][group] = int((outputs[group] != start).any(dim=0).sum())

    target = 1 - (low_count + high_count).double() / (2 * z.shape[1])
    diagnostics["gate_fraction_mean_abs_error"] = {}
    for group, output in {"affine_start": start, **outputs}.items():
        gamma, beta = output[:, indices].double()
        rate = ((gamma[:, None] * samples + beta[:, None]) > 0).double().mean(dim=1)
        diagnostics["gate_fraction_mean_abs_error"][group] = float((rate - target).abs().mean())

    gate, reflected = (output[:, indices].double() for output in outputs.values())
    gate_angle, reflected_angle = angle(affine, gate), angle(affine, reflected)
    diagnostics["max_radius_error"] = float(
        torch.maximum((gate.norm(dim=0) - radius).abs(), (reflected.norm(dim=0) - radius).abs()).max()
    )
    diagnostics["max_angle_match_error_radians"] = float((gate_angle - reflected_angle).abs().max())
    if eligible.any():
        changed_angles = gate_angle[eligible]
        diagnostics.update(
            median_angle_radians=float(changed_angles.quantile(0.5)),
            p90_angle_radians=float(changed_angles.quantile(0.9)),
            max_angle_radians=float(changed_angles.max()),
            channels_at_least_0_05_radians=int((changed_angles >= 0.05).sum()),
            channels_at_least_0_1_radians=int((changed_angles >= 0.1).sum()),
        )
    return outputs, diagnostics


def combine(inputs: CandidateInputs, *, group: str) -> tuple[dict[str, Tensor], dict]:
    """只导出三个可见 BN1 层的仿射角调整。"""
    start, _ = combine_affine(inputs)
    sources = {}
    for name in LAYERS:
        gamma, beta = f"{name}.weight", f"{name}.bias"
        if not {gamma, beta} <= start.keys():
            raise ValueError(f"门控匹配需要可见的 BN 仿射：{name}")
        sources[name] = tuple(torch.stack((state[gamma], state[beta]))
                              for state in (inputs.public_state, inputs.task_parameters, start))
    active = any(comparable_channels(*values).any() for values in sources.values())
    z = collect_normalized_inputs(inputs, start) if active else {}
    diagnostics = {}
    for name, values in sources.items():
        outputs, diagnostics[name] = align_gates(z.get(name), *values)
        start[f"{name}.weight"], start[f"{name}.bias"] = outputs[group].unbind()
    return start, {"group": group, "bn1": diagnostics}


def combine_gate(inputs: CandidateInputs) -> tuple[dict[str, Tensor], dict]:
    """写回经验门控匹配的仿射角。"""
    return combine(inputs, group="gate")


def combine_reflected(inputs: CandidateInputs) -> tuple[dict[str, Tensor], dict]:
    """写回关于 E0048 仿射方向的等角反射。"""
    return combine(inputs, group="reflected")


CONSTRUCTORS = {"C_gate": combine_gate, "C_reflected": combine_reflected}
