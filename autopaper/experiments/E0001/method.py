"""从合法查询提取固定特征，求解原生分类头并观测条件最优残差。"""

from __future__ import annotations

import copy
import math

import torch
from torch import nn

from autopaper.src.inputs import HEAD
from randomness import preserve_rng_state

HEAD_L2 = 1e-3
HEAD_SOLVER = {
    "lr": 1.0,
    "max_iter": 40,
    "max_eval": 50,
    "history_size": 20,
    "tolerance_grad": 1e-7,
    "tolerance_change": 1e-9,
    "line_search_fn": "strong_wolfe",
}
DIAGNOSTIC_EPOCHS = (1, 20, 60, 100)


@torch.no_grad()
def extract_features(model, batches, device) -> tuple[torch.Tensor, torch.Tensor]:
    """使用各批的 BN 统计提取池化特征，退出时恢复原模式与缓冲区。"""
    modes = [(module, module.training) for module in model.modules()]
    buffers = [(buffer, buffer.clone()) for buffer in model.buffers()]
    feature_parts, targets = [], []
    try:
        model.train()
        for images, probabilities in batches:
            spatial = model.features(images.to(device, non_blocking=True))
            feature_parts.append(torch.flatten(model.avgpool(spatial), 1))
            targets.append(probabilities.to(device, non_blocking=True))
    finally:
        for buffer, saved in buffers:
            buffer.copy_(saved)
        for module, was_training in modes:
            module.training = was_training
    return torch.cat(feature_parts), torch.cat(targets)


def soften_probabilities(probabilities: torch.Tensor, temperature: float) -> torch.Tensor:
    """按温度重加权缓存的完整概率。"""
    if temperature == 1.0:
        return probabilities
    return torch.softmax(probabilities.clamp_min(1e-30).log() / temperature, dim=1)


def scaled_soft_ce(logits: torch.Tensor, targets: torch.Tensor, temperature: float) -> torch.Tensor:
    """计算已重加权目标的软交叉熵，保留温度平方的梯度尺度。"""
    if temperature == 1.0:
        return -(targets * nn.functional.log_softmax(logits, dim=1)).sum(dim=1).mean()
    log_probabilities = nn.functional.log_softmax(logits / temperature, dim=1)
    return -(targets * log_probabilities).sum(dim=1).mean() * temperature**2


def head_objective(head, features, targets, temperature: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    ce = scaled_soft_ce(head(features), targets, temperature)
    squared_norm = head.weight.square().sum() + head.bias.square().sum()
    return ce, ce + (HEAD_L2 / 2) * squared_norm


def head_metrics(head, features, targets, temperature: float) -> dict:
    ce, objective = head_objective(head, features, targets, temperature)
    gradients = torch.autograd.grad(objective, tuple(head.parameters()))
    values = {
        "ce": ce.item(),
        "objective": objective.item(),
        "gradient_norm": sum(gradient.square().sum() for gradient in gradients).sqrt().item(),
        "head_norm": (head.weight.square().sum() + head.bias.square().sum()).sqrt().item(),
    }
    if not all(math.isfinite(value) for value in values.values()):
        raise FloatingPointError("条件头求解含非有限目标、梯度或参数。")
    return values


def fit_head(model, batches, device, *, apply: bool, temperature: float = 1.0) -> dict:
    """从当前头热启动条件求解，仅在指定时将结果写入原生头。"""
    with preserve_rng_state(), torch.enable_grad():
        features, probabilities = extract_features(model, batches, device)
        targets = soften_probabilities(probabilities, temperature)
        head = copy.deepcopy(model.last_linear).requires_grad_(True)
        optimizer = torch.optim.LBFGS(head.parameters(), **HEAD_SOLVER)
        before = head_metrics(head, features, targets, temperature)
        closure_calls = 0

        def closure():
            nonlocal closure_calls
            closure_calls += 1
            optimizer.zero_grad(set_to_none=True)
            _, objective = head_objective(head, features, targets, temperature)
            if not torch.isfinite(objective):
                raise FloatingPointError("条件头求解出现非有限目标。")
            objective.backward()
            return objective

        optimizer.step(closure)
        after = head_metrics(head, features, targets, temperature)
        with torch.no_grad():
            change = sum((fitted - original).square().sum() for fitted, original in
                         zip(head.parameters(), model.last_linear.parameters())).sqrt().item()
            if apply:
                model.last_linear.load_state_dict(head.state_dict(), strict=True)
        return {"before": before, "after": after, "objective_drop": before["objective"] - after["objective"],
                "head_change_norm": change, "closure_calls": closure_calls}


@torch.no_grad()
def backbone_relative_change(model, source_state: dict) -> float:
    """测量主干 Parameters 相对构造前 H 或 P 来源的整体变化。"""
    squared_delta, squared_source = 0, 0
    for name, param in model.named_parameters():
        if name not in HEAD:
            source = source_state[name].to(param.device, non_blocking=True)
            squared_delta = squared_delta + (param - source).square().sum()
            squared_source = squared_source + source.square().sum()
    return (squared_delta / squared_source.clamp_min(1e-12)).sqrt().item()
