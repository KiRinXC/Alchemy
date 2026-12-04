"""用跨半样本一致的交叉协方差方向旋转两个中心卷积位移。"""

from functools import partial
import math

import torch
from torch import Tensor
from torchvision.models import resnet18

from autopaper.experiments.E0046.method import interpolate_convolutions
from autopaper.src.inputs import CLASS_COUNT, QUERY_COUNT, CandidateInputs
from config import load_config
from models.build import ResNet
from randomness import numpy_generator, preserve_rng_state

LAYERS = ("layer4.1.conv1.weight", "layer4.1.conv2.weight")
RANK = 16
ANGLE = 0.15
SPLIT_SEED = 4701
CENTER = (slice(None), slice(None), 1, 1)


@torch.no_grad()
def collect_features(inputs: CandidateInputs, midpoint: dict[str, Tensor]) -> dict[str, Tensor]:
    """按发布顺序使用训练态 BN 收集两个卷积的逐图输入。"""
    with preserve_rng_state():
        model = ResNet(resnet18(weights=None, num_classes=CLASS_COUNT))
    model.load_state_dict(inputs.public_state | midpoint, strict=True)
    model.train()
    features = {name: [] for name in LAYERS}

    def collect(name, module, arguments):
        tensor = arguments[0]
        if tensor.shape != (tensor.shape[0], 512, 1, 1) or module.kernel_size != (3, 3):
            raise ValueError(f"中心核组合要求原生 512×1×1 输入和 3×3 卷积：{name}，{tuple(tensor.shape)}")
        features[name].append(tensor[:, :, 0, 0].double())

    hooks = [
        model.get_submodule(name.removesuffix(".weight")).register_forward_pre_hook(partial(collect, name))
        for name in LAYERS
    ]
    try:
        for images in inputs.images.split(64):
            model.features(images)
    finally:
        for hook in hooks:
            hook.remove()
    result = {name: torch.cat(parts) for name, parts in features.items()}
    if any(tensor.shape != (QUERY_COUNT, 512) for tensor in result.values()):
        raise ValueError("卷积输入必须与全部发布查询逐图对齐。")
    return result


def half_moments(features: Tensor, probabilities: Tensor, halves: tuple[Tensor, ...]) -> tuple:
    """计算两半内中心化的真实与循环错配交叉协方差。"""
    paired, mismatched = [], []
    for indices in halves:
        x, q = features[indices], probabilities[indices].double()
        x, q = x - x.mean(dim=0), q - q.mean(dim=0)
        paired.append(x.T @ q / (len(indices) - 1))
        mismatched.append(x.T @ q.roll(1, dims=0) / (len(indices) - 1))
    return paired, mismatched


def overlap(left: Tensor, right: Tensor) -> float:
    """返回单位化的子空间投影重叠。"""
    return float((left.T @ right).square().sum() / RANK)


def cross_half_basis(moments: list[Tensor], true_moments: list[Tensor]) -> tuple[Tensor | None, dict]:
    """用两半交叉谱取正方向，并核对半内 SVD 在对侧的保留能量。"""
    first, second = moments
    product = first @ second.T
    eigenvalues, eigenvectors = torch.linalg.eigh((product + product.T) / 2)
    threshold = torch.finfo(eigenvalues.dtype).eps * len(eigenvalues) * eigenvalues.abs().max()
    positive = int((eigenvalues > threshold).sum())
    individual = [torch.linalg.svd(moment, full_matrices=False).U[:, :RANK] for moment in moments]
    retained = []
    for basis, moment in zip(individual, reversed(true_moments)):
        total = float(moment.square().sum())
        retained.append(float((basis.T @ moment).square().sum()) / total if total else None)
    basis = eigenvectors[:, -RANK:] if positive >= RANK else None
    return basis, {
        "positive_directions": positive,
        "half_basis_overlap": overlap(*individual),
        "opposite_true_covariance_retained_fraction": retained,
    }


def rotation(delta: Tensor, basis: Tensor) -> Tensor | None:
    """旋转位移方向，同时匹配等权插值的位移范数。"""
    norm = delta.norm()
    projected = (delta @ basis) @ basis.T
    orthogonal = projected - (projected * delta).sum() / norm.square() * delta
    orthogonal_norm = orthogonal.norm()
    if orthogonal_norm <= 1e-10 * norm:
        return None
    return (math.cos(ANGLE) * delta + math.sin(ANGLE) * norm / orthogonal_norm * orthogonal) / 2


def measure_update(update: Tensor, delta: Tensor) -> dict:
    """测量写回原生精度后的位移范数比例和转角。"""
    norm, delta_norm = float(update.norm()), float(delta.norm())
    cosine = float((update * delta).sum()) / (norm * delta_norm) if norm and delta_norm else None
    return {
        "relative_norm": norm / delta_norm if delta_norm else None,
        "angle_radians": math.acos(max(-1.0, min(1.0, cosine))) if cosine is not None else None,
    }


def layer_updates(delta: Tensor, features: Tensor, inputs: CandidateInputs, halves: tuple[Tensor, ...]) -> tuple[dict, dict]:
    """并行核对两种组别，任一方向退化时共享等权初值。"""
    paired_moments, mismatched_moments = half_moments(features, inputs.probabilities, halves)
    bases, projections, diagnostics = {}, {}, {}
    skip_reason = None
    for group, moments in (("paired", paired_moments), ("mismatched", mismatched_moments)):
        basis, diagnostics[group] = cross_half_basis(moments, paired_moments)
        if basis is None:
            skip_reason = skip_reason or f"{group}_insufficient_positive_directions"
            continue
        bases[group] = basis
        projections[group] = rotation(delta, basis)
        if projections[group] is None:
            skip_reason = skip_reason or f"{group}_near_zero_orthogonal_displacement"
    diagnostics["paired_mismatched_overlap"] = (
        overlap(bases["paired"], bases["mismatched"]) if len(bases) == 2 else None
    )
    diagnostics["skip_reason"] = skip_reason
    return ({} if skip_reason else projections), diagnostics


def combine(inputs: CandidateInputs, *, group: str) -> tuple[dict[str, Tensor], dict]:
    """只在两个已知中心核写回配对或错配方向的等幅旋转。"""
    if any(name not in inputs.task_parameters for name in LAYERS):
        raise ValueError("所选两个中心卷积核必须都属于可见参数。")
    midpoint, _ = interpolate_convolutions(inputs)
    deltas = {
        name: inputs.task_parameters[name][CENTER].double() - inputs.public_state[name][CENTER].double()
        for name in LAYERS
    }
    active = {name for name, delta in deltas.items() if delta.norm() > 0}
    features = collect_features(inputs, midpoint) if active else {}
    order = torch.as_tensor(numpy_generator(load_config(seed=SPLIT_SEED)).permutation(QUERY_COUNT))
    halves = order.chunk(2)
    diagnostics = {}
    for name, delta in deltas.items():
        public_center = inputs.public_state[name][CENTER]
        center = midpoint[name][CENTER]
        if name in active:
            updates, row = layer_updates(delta, features[name], inputs, halves)
            row["feature_shape"] = list(features[name].shape)
            if updates:
                center.copy_((public_center.double() + updates[group]).to(center.dtype))
        else:
            row = {"skip_reason": "zero_center_displacement"}
        row["exported_center"] = measure_update(center.double() - public_center.double(), delta)
        diagnostics[name] = row
    return midpoint, {"group": group, "split_seed": SPLIT_SEED, "rank": RANK,
                      "target_angle_radians": ANGLE, "convolutions": diagnostics}


def combine_paired(inputs: CandidateInputs) -> tuple[dict[str, Tensor], dict]:
    """使用真实图像与概率的配对方向。"""
    return combine(inputs, group="paired")


def combine_mismatched(inputs: CandidateInputs) -> tuple[dict[str, Tensor], dict]:
    """使用半内循环错配的概率方向。"""
    return combine(inputs, group="mismatched")


CONSTRUCTORS = {"C_paired": combine_paired, "C_mismatched": combine_mismatched}
