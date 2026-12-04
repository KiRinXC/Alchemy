"""通用岭回归、中心化损失和 BatchNorm 统计诊断。"""

import math
from collections.abc import Iterable
from functools import partial

import torch
from torch import Tensor, nn
from torch.nn.modules.batchnorm import _BatchNorm


def _check_matrix_pair(left: Tensor, right: Tensor) -> None:
    """校验两组实浮点矩阵的样本轴与设备。"""
    if left.ndim != 2 or right.ndim != 2 or not left.numel() or not right.numel():
        raise ValueError("输入必须是非空二维矩阵。")
    if left.shape[0] != right.shape[0] or left.device != right.device:
        raise ValueError("输入的样本数和设备必须相同。")
    if not left.is_floating_point() or not right.is_floating_point():
        raise ValueError("输入必须使用浮点类型。")


def _check_epsilon(eps: float) -> None:
    """限制概率下界的取值。"""
    if not math.isfinite(eps) or not 0 < eps <= 1:
        raise ValueError("eps 必须位于 (0, 1]。")


def _center_rows(values: Tensor) -> Tensor:
    """减去每个样本的类别均值。"""
    return values - values.mean(dim=1, keepdim=True)


@torch.no_grad()
def solve_fc_ridge(
    features: Tensor, probs_A: Tensor, lam: float = 10.0, eps: float = 1e-8
) -> tuple[Tensor, Tensor]:
    """以双精度拟合中心化对数概率，按线性层顺序返回权重和截距。"""
    _check_matrix_pair(features, probs_A)
    _check_epsilon(eps)
    if not math.isfinite(lam) or lam <= 0:
        raise ValueError("lam 必须是有限正数。")

    features64 = features.to(torch.float64)
    probabilities = probs_A.to(torch.float64)
    if not torch.isfinite(features64).all():
        raise ValueError("特征必须全部有限。")
    if not ((probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError("概率必须位于 [0, 1]。")
    tolerance = max(1e-6, torch.finfo(probs_A.dtype).eps)
    if not ((probabilities.sum(dim=1) - 1).abs() <= tolerance).all():
        raise ValueError("每个样本的概率和必须为 1。")

    target = _center_rows(probabilities.clamp_min(eps).log())
    design = torch.cat((features64, features64.new_ones((features.shape[0], 1))), dim=1)
    system = design.T @ design
    # 使用残差平方和，正则项不除以样本数。
    penalties = features64.new_full((design.shape[1],), lam)
    penalties[-1] = 1e-6
    system.diagonal().add_(penalties)
    coefficients = torch.linalg.solve(system, design.T @ target).to(features.dtype)
    if not torch.isfinite(coefficients).all():
        raise ValueError("岭回归系数无法用输入特征的浮点类型表示。")
    return coefficients[:-1].T.contiguous(), coefficients[-1].clone()


def centered_logp_mse(
    logits: Tensor, probabilities: Tensor, eps: float | None = 1e-8
) -> Tensor:
    """计算去除样本类别均值后的均方误差。

    概率值应在训练前校验。eps 为 None 时要求概率严格为正。
    """
    _check_matrix_pair(logits, probabilities)
    if logits.shape != probabilities.shape:
        raise ValueError("logits 与概率矩阵的形状必须相同。")
    dtype = torch.promote_types(logits.dtype, probabilities.dtype)
    dtype = torch.promote_types(dtype, torch.float32)
    if eps is not None:
        _check_epsilon(eps)
        if eps < torch.finfo(dtype).tiny:
            dtype = torch.float64
    probabilities = probabilities.to(dtype)
    if eps is not None:
        probabilities = probabilities.clamp_min(eps)
    residual = _center_rows(logits.to(dtype)) - _center_rows(probabilities.log())
    return residual.square().mean()


@torch.no_grad()
def pre_bn_moment_mse(model: nn.Module, batches: Iterable[Tensor]) -> dict[str, dict[str, float | int]]:
    """逐层比较实测输入矩与同层运行统计量，要求模型处于评估模式。"""
    if model.training:
        raise ValueError("模型必须处于评估模式。")
    layers = {name: layer for name, layer in model.named_modules() if isinstance(layer, _BatchNorm)}
    for name, layer in layers.items():
        if layer.training or layer.running_mean is None or layer.running_var is None:
            raise ValueError(f"BatchNorm 层 {name!r} 必须处于评估模式且具有运行统计量。")

    moments: dict[str, tuple[int, Tensor, Tensor]] = {}

    def record(name: str, layer: _BatchNorm, inputs: tuple[Tensor, ...], kwargs: dict) -> None:
        if layer.training:
            raise ValueError(f"BatchNorm 层 {name!r} 必须处于评估模式。")
        values = (inputs[0] if inputs else kwargs["input"]).to(torch.float64)
        axes = (0, *range(2, values.ndim))
        batch_count = math.prod(values.shape[axis] for axis in axes)
        if batch_count == 0:
            return
        variance, mean = torch.var_mean(values, dim=axes, correction=0)
        squared_deviations = variance * batch_count
        count = batch_count
        if name in moments:
            previous_count, previous_mean, previous_deviations = moments[name]
            count += previous_count
            delta = mean - previous_mean
            squared_deviations += previous_deviations + delta.square() * (
                previous_count * batch_count / count
            )
            mean = previous_mean + delta * (batch_count / count)
        moments[name] = count, mean, squared_deviations

    hooks = []
    try:
        for name, layer in layers.items():
            hooks.append(layer.register_forward_pre_hook(partial(record, name), with_kwargs=True))
        for inputs in batches:
            model(inputs)
    finally:
        for hook in hooks:
            hook.remove()

    report = {}
    for name, (count, mean, squared_deviations) in moments.items():
        layer = layers[name]
        report[name] = {
            "count": count,
            "mean_mse": (mean - layer.running_mean).square().mean().item(),
            "var_mse": (squared_deviations / count - layer.running_var).square().mean().item(),
        }
    return report
