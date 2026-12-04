"""按两源预测敏感度重分配可见卷积位移，并匹配错配对照的幅度。"""

from copy import deepcopy

import torch
from torch import Tensor
from torch.nn.functional import log_softmax
from torchvision.models import resnet18

from autopaper.experiments.E0001.method import soften_probabilities
from autopaper.experiments.E0046.method import interpolate_convolutions
from autopaper.src.inputs import CLASS_COUNT, QUERY_COUNT, CandidateInputs
from config import load_config
from models.build import ResNet
from randomness import numpy_generator, preserve_rng_state, torch_generator

SPLIT_SEED = 5201
PROBE_SEED = 5202
PERMUTATION_SEED = 5203
PROBES = 3
TEMPERATURE = 4.0
CENTER = (slice(None), slice(None), 1, 1)


def make_models(inputs: CandidateInputs, midpoint: dict[str, Tensor], names: list[str]) -> tuple:
    """两模型仅改变允许使用的卷积来源，共用任务 BN 仿射和公共其余状态。"""
    with preserve_rng_state():
        public = ResNet(resnet18(weights=None, num_classes=CLASS_COUNT))
    task = deepcopy(public)
    for model, source in ((public, inputs.public_state), (task, inputs.task_parameters)):
        shared = inputs.public_state | midpoint
        model.load_state_dict(shared | {name: source[name] for name in names}, strict=True)
        model.requires_grad_(False)
        model.train()
        for name in names:
            model.get_parameter(name).requires_grad_(True)
    return public, task


def estimate(inputs: CandidateInputs, midpoint: dict[str, Tensor], names: list[str]) -> list:
    """用共同的随机符号累计两半中两源的每输出通道平方梯度。"""
    models = make_models(inputs, midpoint, names)
    parameters = [tuple(model.get_parameter(name) for name in names) for model in models]
    halves = numpy_generator(load_config(seed=SPLIT_SEED)).permutation(QUERY_COUNT).reshape(2, -1)
    generator = torch_generator(load_config(seed=PROBE_SEED))
    estimates = []
    for half in halves:
        accumulators = [[torch.zeros(weight.shape[0], dtype=torch.float64) for weight in group]
                        for group in parameters]
        for batch in torch.as_tensor(half).split(64):
            images = inputs.images[batch]
            probabilities = soften_probabilities(inputs.probabilities[batch], TEMPERATURE).sqrt()
            signs = torch.randint(0, 2, (PROBES, len(batch), CLASS_COUNT), generator=generator) * 2 - 1
            for model, weights, totals in zip(models, parameters, accumulators):
                features = log_softmax(model(images) / TEMPERATURE, dim=1) * probabilities
                for index, sign in enumerate(signs):
                    gradients = torch.autograd.grad((features * sign).sum(), weights, retain_graph=index < PROBES - 1)
                    for total, gradient in zip(totals, gradients):
                        total += gradient.double().square().flatten(1).mean(dim=1)
        estimates.append(tuple({name: total / (len(half) * PROBES) for name, total in zip(names, totals)}
                               for totals in accumulators))
    return estimates


def coefficients(public: Tensor, task: Tensor) -> Tensor:
    """由稳定项和两源敏感度得到每个输出通道的偏好。"""
    total = public + task
    delta = 0.05 * total.mean()
    if delta == 0:
        return torch.full_like(total, 0.5)
    return (task + delta) / (total + 2 * delta)


def derangement(size: int, generator: torch.Generator) -> Tensor:
    """随机排序后沿整个环移位，确保每个通道都更换来源。"""
    if size < 2:
        raise ValueError("通道错配至少需要两个输出通道。")
    order = torch.randperm(size, generator=generator)
    sources = torch.empty_like(order)
    sources[order] = order.roll(1)
    return sources


def centered_ranks(values: Tensor) -> Tensor:
    """并列值共享平均秩。"""
    sorted_values, order = values.sort()
    _, counts = sorted_values.unique_consecutive(return_counts=True)
    ranks = (counts.cumsum(0) - (counts - 1) / 2).repeat_interleave(counts).to(values.dtype)
    return ranks[order.argsort()] - ranks.mean()


def rank_correlation(left: Tensor, right: Tensor) -> float | None:
    """计算两半通道偏好的 Spearman 相关。"""
    x, y = centered_ranks(left), centered_ranks(right)
    scale = x.norm() * y.norm()
    return float((x @ y) / scale) if scale else None


def matched_update(delta: Tensor, source_coefficients: Tensor) -> tuple[Tensor, Tensor]:
    """将有效位置的位移范数配到等权插值。"""
    shape = (-1,) + (1,) * (delta.ndim - 1)
    update = delta * source_coefficients.reshape(shape)
    norm = update.norm()
    effective = source_coefficients * (0.5 * delta.norm() / norm) if norm else torch.full_like(source_coefficients, 0.5)
    return delta * effective.reshape(shape), effective


def combine(inputs: CandidateInputs, *, group: str) -> tuple[dict[str, Tensor], dict]:
    """重新分配可见卷积位移并保留 I_conv 的其余初值。"""
    midpoint, _ = interpolate_convolutions(inputs)
    names = sorted(name for name, tensor in midpoint.items() if tensor.ndim == 4)
    shared = {"group": group, "split_seed": SPLIT_SEED, "probe_seed": PROBE_SEED,
              "permutation_seed": PERMUTATION_SEED, "probes": PROBES, "temperature": TEMPERATURE}
    if all(torch.equal(inputs.public_state[name], inputs.task_parameters[name]) for name in names):
        return midpoint, {**shared, "skip_reason": "identical_convolutions"}
    with torch.enable_grad():
        (public_left, task_left), (public_right, task_right) = estimate(inputs, midpoint, names)
    generator = torch_generator(load_config(seed=PERMUTATION_SEED))
    diagnostics = {}
    for name in names:
        public = inputs.public_state[name]
        task = inputs.task_parameters[name]
        center_only = name.startswith("layer4.") and public.shape[-2:] == (3, 3)
        target = midpoint[name][CENTER] if center_only else midpoint[name]
        start = public[CENTER] if center_only else public
        end = task[CENTER] if center_only else task
        delta = end.double() - start.double()
        a = coefficients((public_left[name] + public_right[name]) / 2, (task_left[name] + task_right[name]) / 2)
        order = derangement(len(a), generator)
        fitted, control = matched_update(delta, a), matched_update(delta, a[order])
        exported = [(start.double() + update).to(target.dtype) for update, _ in (fitted, control)]
        target.copy_(exported[0 if group == "sensitivity" else 1])
        base_norm = float(delta.norm())
        diagnostics[name] = {
            "effective_positions": "center" if center_only else "full",
            "raw_coefficient_p05_p50_p95": a.quantile(a.new_tensor([0.05, 0.5, 0.95])).tolist(),
            "split_rank_correlation": rank_correlation(coefficients(public_left[name], task_left[name]),
                                                        coefficients(public_right[name], task_right[name])),
            "exported_relative_norm": {
                label: float((state.double() - start.double()).norm()) / base_norm if base_norm else None
                for label, state in zip(("sensitivity", "permuted"), exported)
            },
            "effective_coefficient_range": {
                label: [float(value.min()), float(value.max())]
                for label, (_, value) in zip(("sensitivity", "permuted"), (fitted, control))
            },
            "exported_group_difference_to_task_delta": (
                float((exported[0].double() - exported[1].double()).norm()) / base_norm if base_norm else None
            ),
        }
    return midpoint, {**shared, "convolutions": diagnostics}


def combine_sensitivity(inputs: CandidateInputs) -> tuple[dict[str, Tensor], dict]:
    """将各通道偏好用于本通道。"""
    return combine(inputs, group="sensitivity")


def combine_permuted(inputs: CandidateInputs) -> tuple[dict[str, Tensor], dict]:
    """将各通道偏好整环错配并匹配同层位移范数。"""
    return combine(inputs, group="permuted")


CONSTRUCTORS = {"C_sensitivity": combine_sensitivity, "C_permuted": combine_permuted}
