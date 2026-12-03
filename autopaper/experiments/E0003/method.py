"""对合法可见参数应用固定中心的 L² 或逐坐标混合。"""

from __future__ import annotations

import hashlib

import torch
from torch.func import functional_call

from autopaper.experiments.E0001.method import scaled_soft_ce, soften_probabilities

TEMPERATURE = 4.0
ANCHOR_STRENGTH = 0.05
MIX_PROBABILITY = 0.5


def derive_mask_seed(b_seed: int) -> int:
    """派生独立于全局 RNG 和数据迭代器的掩码种子。"""
    key = f"alchemy/autopaper/E0003/mixconnect/{b_seed}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big")


def visible_centers(model, visible_state: dict) -> dict:
    """按原生注册顺序复制合法可见状态，供整个训练期共用。"""
    parameters = dict(model.named_parameters())
    if not visible_state or not visible_state.keys() <= parameters.keys():
        raise ValueError("固定中心必须对应合法可见参数。")
    return {name: visible_state[name].detach().to(parameter, copy=True)
            for name, parameter in parameters.items() if name in visible_state}


def mixed_forward(model, parameters: dict, centers: dict, images, generator, probability: float):
    """仅替换本次前向的可见参数，保留原生参数的梯度和 BN 更新。"""
    if probability == 0.0:
        return model(images)
    mixed = {}
    for name, center in centers.items():
        parameter = parameters[name]
        mask = torch.rand(parameter.shape, device=parameter.device, dtype=torch.float32, generator=generator)
        keep = mask.ge(probability)
        mixed[name] = center + (keep / (1 - probability)) * (parameter - center)
    return functional_call(model, mixed, (images,))


def squared_distance(parameters: dict, centers: dict) -> torch.Tensor:
    return sum((parameters[name] - center).square().sum() for name, center in centers.items())


@torch.no_grad()
def relative_displacement(model, centers: dict) -> float:
    """计算可见参数与其固定中心的相对 L² 距离。"""
    size = sum(center.square().sum() for center in centers.values())
    return (squared_distance(dict(model.named_parameters()), centers) / size.clamp_min(1e-12)).sqrt().item()


def train_epoch(model, loader, optimizer, device, centers: dict, *, anchor_strength: float = 0.0,
                mask_generator=None, mix_probability: float = 0.0) -> tuple[float, float, int]:
    """按 E0002 的 T4 批次目标训练，分别记录数据损失和中心罚项。"""
    model.train()
    parameters = dict(model.named_parameters())
    total_ce, total_penalty, samples, steps = 0.0, 0.0, 0, 0
    for images, probabilities in loader:
        images = images.to(device, non_blocking=True)
        targets = soften_probabilities(probabilities.to(device, non_blocking=True), TEMPERATURE)
        optimizer.zero_grad(set_to_none=True)
        logits = mixed_forward(model, parameters, centers, images, mask_generator, mix_probability)
        ce = scaled_soft_ce(logits, targets, TEMPERATURE)
        penalty = (anchor_strength / 2) * squared_distance(parameters, centers) if anchor_strength else None
        objective = ce if penalty is None else ce + penalty
        if not torch.isfinite(objective):
            raise FloatingPointError("训练目标包含非有限值。")
        objective.backward()
        optimizer.step()
        total_ce += ce.item() * len(images)
        if penalty is not None:
            total_penalty += penalty.item() * len(images)
        samples += len(images)
        steps += 1
    return total_ce / samples, total_penalty / samples, steps
