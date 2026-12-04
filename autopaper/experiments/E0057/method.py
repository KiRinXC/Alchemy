"""用临时岭读出拟合可见模块的两源位移系数。"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.func import functional_call
from torch.nn import functional as F
from torchvision.models import resnet18

from autopaper.experiments.E0046.method import interpolate_convolutions
from autopaper.experiments.E0052.method import CENTER
from autopaper.src.inputs import CLASS_COUNT, QUERY_COUNT, CandidateInputs
from config import load_config
from models.build import ResNet
from randomness import numpy_generator, preserve_rng_state

SPLIT_SEED = 5701
STEPS = 20
BATCH_SIZE = 48
ROLL = 137
OFFSET_LIMIT = 0.35
TEMPERATURE = 4.0


class PooledFeatures(nn.Module):
    """仅计算原生分类头之前的池化特征。"""

    def __init__(self, model: ResNet):
        super().__init__()
        self.model = model

    def forward(self, images: Tensor) -> Tensor:
        return self.model.avgpool(self.model.features(images)).flatten(1)


@dataclass(frozen=True)
class Displacement:
    """一个可见张量及其共享模块系数的索引。"""

    name: str
    group: int
    family: str
    direction: Tensor


def displacements(midpoint: dict[str, Tensor], inputs: CandidateInputs) -> list[Displacement]:
    """构造可见源方向，末阶段三层的外围位移设为零。"""
    groups = {}
    entries = []
    for name, anchor in sorted(midpoint.items()):
        family = "conv" if anchor.ndim == 4 else "bn"
        module = name.rsplit(".", 1)[0]
        group = groups.setdefault(module, len(groups))
        delta = inputs.task_parameters[name] - inputs.public_state[name]
        if family == "conv" and name.startswith("layer4.") and delta.shape[-2:] == (3, 3):
            center = torch.zeros_like(delta)
            center[CENTER] = delta[CENTER]
            delta = center
        entries.append(Displacement(name, group, family, delta))
    if (len({entry.group for entry in entries if entry.family == "conv"}),
        len({entry.group for entry in entries if entry.family == "bn"})) != (9, 20):
        raise ValueError("临时读出要求九个可见卷积和二十个可见 BN 模块。")
    for module in {entry.name.rsplit(".", 1)[0] for entry in entries if entry.family == "bn"}:
        if not {f"{module}.weight", f"{module}.bias"} <= midpoint.keys():
            raise ValueError(f"BN 仿射的权重和偏置必须共用一个系数：{module}")
    return entries


def apply_offsets(midpoint: dict[str, Tensor], entries: list[Displacement], offsets: Tensor) -> dict[str, Tensor]:
    """从 I_conv 沿源方向写入模块系数变化。"""
    return {entry.name: midpoint[entry.name] + offsets[entry.group] * entry.direction for entry in entries}


def centered_targets(probabilities: Tensor) -> Tensor:
    """以中心化 log 概率作为临时岭读出的响应。"""
    targets = probabilities.clamp_min(1e-35).log()
    return targets - targets.mean(dim=1, keepdim=True)


def readout(features: Tensor, targets: Tensor) -> tuple[Tensor, Tensor]:
    """沿用 E0018 的双空间 ridge 和均值截距。"""
    mean, target_mean = features.mean(dim=0), targets.mean(dim=0)
    centered = features - mean
    gram = centered @ centered.T
    penalty = 0.15 * gram.diagonal().mean().clamp_min(1e-7)
    weights = centered.T @ torch.linalg.solve(gram + penalty * torch.eye(len(gram), dtype=gram.dtype),
                                               targets - target_mean)
    return weights, target_mean - mean @ weights


def objective(logits: Tensor, probabilities: Tensor) -> Tensor:
    """计算 E0018 温度四的软标签 KL，并乘温度平方。"""
    target = (centered_targets(probabilities) / TEMPERATURE).softmax(dim=1)
    return F.kl_div(F.log_softmax(logits / TEMPERATURE, dim=1), target, reduction="batchmean") * TEMPERATURE**2


def feature_rows(probe: PooledFeatures, parameters: dict[str, Tensor], images: Tensor) -> Tensor:
    return functional_call(probe, {f"model.{name}": value for name, value in parameters.items()}, (images,))


def fit_offsets(
    probe: PooledFeatures, midpoint: dict[str, Tensor], entries: list[Displacement],
    images: Tensor, probabilities: Tensor,
) -> tuple[Tensor, list[float]]:
    """用独立的支持批和评分批更新系数，结束后丢弃临时读出。"""
    raw = torch.zeros(1 + max(entry.group for entry in entries), requires_grad=True)
    optimizer = torch.optim.Adam([raw], lr=0.08)
    positions = torch.arange(2 * BATCH_SIZE)
    losses = []
    for step in range(STEPS):
        support, score = ((positions + step * BATCH_SIZE) % len(images)).split(BATCH_SIZE)
        optimizer.zero_grad(set_to_none=True)
        bounded = raw.tanh()
        parameters = apply_offsets(midpoint, entries, OFFSET_LIMIT * bounded)
        a = feature_rows(probe, parameters, images[support])
        b = feature_rows(probe, parameters, images[score])
        weights, bias = readout(a, centered_targets(probabilities[support]))
        loss = objective(b @ weights + bias, probabilities[score]) + 0.02 * bounded.square().mean()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return OFFSET_LIMIT * raw.detach().tanh(), [losses[0], losses[-1]]


def match_families(entries: list[Displacement], offsets: dict[str, Tensor]) -> tuple[dict, dict]:
    """对两种构造按族匹配实际参数位移范数，只允许收缩。"""
    scaled = {group: value.clone() for group, value in offsets.items()}
    norms = {}
    for family in ("conv", "bn"):
        members = [entry for entry in entries if entry.family == family]
        ids = sorted({entry.group for entry in members})
        energy = torch.zeros_like(next(iter(offsets.values())), dtype=torch.float64)
        for entry in members:
            energy[entry.group] += entry.direction.double().square().sum()
        before = {group: float((energy * value.double().square()).sum().sqrt()) for group, value in offsets.items()}
        target = min(before.values())
        for group, value in scaled.items():
            if before[group]:
                value[ids] *= target / before[group]
        norms[family] = {"unmatched": before, "matched_target": target}
    return scaled, norms


@torch.no_grad()
def held_score(probe: PooledFeatures, parameters: dict, inputs: CandidateInputs, fit: Tensor, held: Tensor) -> float:
    """在真实配对的构造池训练单个读出，再一次性评估留出池。"""
    a, b = (torch.cat([feature_rows(probe, parameters, inputs.images[batch]) for batch in indices.split(64)])
            for indices in (fit, held))
    weights, bias = readout(a, centered_targets(inputs.probabilities[fit]))
    return float(objective(b @ weights + bias, inputs.probabilities[held]))


def combine(inputs: CandidateInputs, *, group: str) -> tuple[dict[str, Tensor], dict]:
    """分别拟合真配和错配系数，等范数后导出指定可见参数。"""
    midpoint, _ = interpolate_convolutions(inputs)
    entries = displacements(midpoint, inputs)
    shared = {
        "group": group, "anchor": "I_conv", "split_seed": SPLIT_SEED, "rolled_rows": ROLL,
        "construction_images": 400, "held_images": 100, "steps": STEPS, "inner_batch_size": BATCH_SIZE,
        "coefficient_groups": 29, "temperature": TEMPERATURE, "readout_source": "E0018",
    }
    if not any(entry.direction.any() for entry in entries):
        return midpoint, {**shared, "skip_reason": "identical_effective_sources"}
    with preserve_rng_state():
        model = ResNet(resnet18(weights=None, num_classes=CLASS_COUNT))
    model.load_state_dict(inputs.public_state | midpoint, strict=True)
    probe = PooledFeatures(model).requires_grad_(False).train()
    for module in probe.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.track_running_stats = False
    order = torch.as_tensor(numpy_generator(load_config(seed=SPLIT_SEED)).permutation(QUERY_COUNT))
    fit, held = order[:400], order[400:]
    images, probabilities = inputs.images[fit], inputs.probabilities[fit]
    offsets, losses = {}, {}
    with torch.enable_grad():
        for label, labels in (("query", probabilities), ("rolled", probabilities.roll(ROLL, dims=0))):
            offsets[label], losses[label] = fit_offsets(probe, midpoint, entries, images, labels)
    scaled, norms = match_families(entries, offsets)
    raw_states = {label: apply_offsets(midpoint, entries, values) for label, values in offsets.items()}
    states = {label: apply_offsets(midpoint, entries, values) for label, values in scaled.items()}
    for family, info in norms.items():
        info["exported"] = {
            label: sum(float((state[entry.name].double() - midpoint[entry.name].double()).square().sum())
                       for entry in entries if entry.family == family) ** 0.5
            for label, state in states.items()
        }
    return states[group], {
        **shared, "offsets_by_family_norm": norms, "optimization_loss_first_and_last": losses,
        "held_kl_scaled": {
            "I_conv": held_score(probe, midpoint, inputs, fit, held),
            "unmatched": {label: held_score(probe, state, inputs, fit, held) for label, state in raw_states.items()},
            "matched": {label: held_score(probe, state, inputs, fit, held) for label, state in states.items()},
        },
    }


def combine_query(inputs: CandidateInputs) -> tuple[dict[str, Tensor], dict]:
    """使用真实配对的查询概率优化模块系数。"""
    return combine(inputs, group="query")


def combine_rolled(inputs: CandidateInputs) -> tuple[dict[str, Tensor], dict]:
    """在构造池循环移位概率并匹配导出位移范数。"""
    return combine(inputs, group="rolled")


CONSTRUCTORS = {"C_query": combine_query, "C_rolled": combine_rolled}
