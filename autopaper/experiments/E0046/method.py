"""按卷积微调位移的输出子空间重新分配插值强度。"""

from functools import partial

import torch
from torch.nn import functional as F
from torchvision.models import resnet18

from autopaper.src.inputs import CLASS_COUNT, CandidateInputs
from models.build import ResNet
from randomness import preserve_rng_state


def interpolate(inputs: CandidateInputs, *, include_affine: bool) -> tuple[dict, dict]:
    """构造等权插值，任选是否同时插值 BN 仿射。"""
    parameters = {
        name: torch.lerp(inputs.public_state[name], task, 0.5)
        if include_affine or task.ndim == 4 else task
        for name, task in inputs.task_parameters.items()
    }
    return parameters, {"interpolation": 0.5, "interpolate_bn_affine": include_affine}


@torch.no_grad()
def response_grams(inputs: CandidateInputs, midpoint: dict, deltas: dict) -> dict:
    """在卷积插值的原生前向上累计每批中心化的微调位移响应。"""
    with preserve_rng_state():
        model = ResNet(resnet18(weights=None, num_classes=CLASS_COUNT))
    model.load_state_dict(inputs.public_state | midpoint, strict=True)
    model.train()
    grams = {name: torch.zeros(delta.shape[0], delta.shape[0], dtype=torch.float64)
             for name, delta in deltas.items()}

    def collect(name, module, arguments):
        if module.groups != 1:
            raise ValueError(f"当前输出投影要求普通卷积：{name}")
        delta = deltas[name].to(module.weight.dtype)
        response = F.conv2d(arguments[0], delta, stride=module.stride,
                            padding=module.padding, dilation=module.dilation)
        rows = response.movedim(1, -1).reshape(-1, delta.shape[0]).double()
        rows -= rows.mean(dim=0)
        grams[name].addmm_(rows.T, rows)

    hooks = [model.get_submodule(name.removesuffix(".weight")).register_forward_pre_hook(partial(collect, name))
             for name in deltas]
    try:
        for images in inputs.images.split(64):
            model.features(images)
    finally:
        for hook in hooks:
            hook.remove()
    return grams


def leading_directions(gram: torch.Tensor, rank: int) -> torch.Tensor:
    """返回最大特征值对应的正交输出方向。"""
    return torch.linalg.eigh(gram).eigenvectors[:, -rank:]


def captured_fraction(gram: torch.Tensor, basis: torch.Tensor) -> float:
    """计算子空间捕获的 Gram 能量比例。"""
    return float(torch.sum(basis * (gram @ basis)) / torch.trace(gram))


def combine(inputs: CandidateInputs, *, use_responses: bool) -> tuple[dict, dict]:
    """优先保留选定输出方向的位移，与卷积等权插值逐层匹配范数。"""
    parameters, _ = interpolate(inputs, include_affine=False)
    deltas = {name: task.double() - inputs.public_state[name].double()
              for name, task in inputs.task_parameters.items()
              if task.ndim == 4 and not torch.equal(task, inputs.public_state[name])}
    grams = response_grams(inputs, parameters, deltas) if use_responses and deltas else {}
    layers = {}
    for name, delta in deltas.items():
        matrix = delta.flatten(1)
        rank = max(1, matrix.shape[0] // 4)
        weight_gram = matrix @ matrix.T
        weight_basis = leading_directions(weight_gram, rank)
        response_gram = grams.get(name)
        has_response = response_gram is not None and float(torch.trace(response_gram)) > 0
        basis = leading_directions(response_gram, rank) if has_response else weight_basis
        projected = basis @ (basis.T @ matrix)
        relative_strength = 0.5 * matrix.norm() / (matrix + projected).norm()
        update = (relative_strength * (matrix + projected)).reshape_as(delta)
        public = inputs.public_state[name]
        parameters[name] = (public.double() + update).to(public.dtype)
        row = {"rank": rank, "output_channels": matrix.shape[0],
               "base_coefficient": float(relative_strength),
               "projected_weight_fraction": captured_fraction(weight_gram, basis)}
        if has_response:
            row.update(subspace_overlap=float((basis.T @ weight_basis).square().sum() / rank),
                       projected_response_fraction=captured_fraction(response_gram, basis),
                       weight_basis_response_fraction=captured_fraction(response_gram, weight_basis),
                       response_effective_rank=float(torch.trace(response_gram).square() / response_gram.square().sum()))
        layers[name] = row
    return parameters, {"metric": "response" if use_responses else "weight", "convolutions": layers}


def interpolate_all(inputs: CandidateInputs) -> tuple[dict, dict]:
    """将全部可见参数作为等权插值参照。"""
    return interpolate(inputs, include_affine=True)


def interpolate_convolutions(inputs: CandidateInputs) -> tuple[dict, dict]:
    """将卷积等权插值，BN 仿射直接替换。"""
    return interpolate(inputs, include_affine=False)


def combine_by_response(inputs: CandidateInputs) -> tuple[dict, dict]:
    """使用成对微调位移在实际图像上的响应谱。"""
    return combine(inputs, use_responses=True)


def combine_by_weight(inputs: CandidateInputs) -> tuple[dict, dict]:
    """使用成对微调位移自身的权重谱。"""
    return combine(inputs, use_responses=False)


CONSTRUCTORS = {"I": interpolate_all, "I_conv": interpolate_convolutions,
                "C_response": combine_by_response, "C_weight": combine_by_weight}
