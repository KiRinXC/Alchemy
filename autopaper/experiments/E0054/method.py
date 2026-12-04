"""按一次 SGD 后的留出软标签方向重分配可见卷积位移。"""

import torch
from torch import Tensor
from torch.func import functional_call
from torchvision.models import resnet18

from autopaper.experiments.E0001.method import scaled_soft_ce, soften_probabilities
from autopaper.experiments.E0046.method import interpolate_convolutions
from autopaper.experiments.E0052.method import CENTER, centered_ranks, derangement, matched_update, rank_correlation
from autopaper.src.inputs import CLASS_COUNT, QUERY_COUNT, CandidateInputs
from config import load_config
from models.build import ResNet
from randomness import numpy_generator, preserve_rng_state, torch_generator

SPLIT_SEED = 5401
PERMUTATION_SEED = 5402
TEMPERATURE = 4.0
LR = 0.1
WEIGHT_DECAY = 5e-4


def one_step_gradients(loss, initial: tuple[Tensor, ...], support: Tensor, held: Tensor) -> tuple:
    """返回真实首步链式梯度、无首步梯度及适配点梯度。"""
    support_gradients = torch.autograd.grad(loss(initial, support), initial, create_graph=True)
    updated = tuple((parameter - LR * (gradient + WEIGHT_DECAY * parameter)).detach().requires_grad_()
                    for parameter, gradient in zip(initial, support_gradients))
    held_gradients = torch.autograd.grad(loss(updated, held), updated)
    hessian_product = torch.autograd.grad(support_gradients, initial, grad_outputs=held_gradients)
    meta = tuple((1 - LR * WEIGHT_DECAY) * gradient - LR * product
                 for gradient, product in zip(held_gradients, hessian_product))
    start = torch.autograd.grad(loss(initial, held), initial)
    return meta, start, held_gradients


def row_projection(gradient: Tensor, delta: Tensor) -> Tensor:
    """将负梯度投影到各输出通道的两源位移单位方向。"""
    rows = delta.flatten(1)
    norms = rows.norm(dim=1)
    denominator = torch.where(norms > 0, norms, 1.0)
    return -(gradient.double().flatten(1) * rows).sum(dim=1) / denominator


def estimate(
    inputs: CandidateInputs, midpoint: dict[str, Tensor], deltas: dict[str, Tensor],
) -> tuple[dict, dict]:
    """从共同初值计算双向的支持批与留出批，并按留出样本数累计投影。"""
    with preserve_rng_state():
        model = ResNet(resnet18(weights=None, num_classes=CLASS_COUNT))
    model.load_state_dict(inputs.public_state | midpoint, strict=True)
    model.train()
    names, initial = zip(*model.named_parameters())
    buffers = {name: inputs.public_state[name] for name, _ in model.named_buffers()}
    targets = soften_probabilities(inputs.probabilities, TEMPERATURE)

    def loss(parameters, batch):
        state = dict(zip(names, parameters)) | {name: value.clone() for name, value in buffers.items()}
        logits = functional_call(model, state, (inputs.images[batch],), strict=True)
        return scaled_soft_ce(logits, targets[batch], TEMPERATURE)

    estimates = {key: {name: torch.zeros(delta.shape[0], dtype=torch.float64) for name, delta in deltas.items()}
                 for key in ("meta", "start")}
    hessian_ratios = []
    halves = numpy_generator(load_config(seed=SPLIT_SEED)).permutation(QUERY_COUNT).reshape(2, -1)
    batches = [torch.as_tensor(half).split(64) for half in halves]
    for support_batches, held_batches in (tuple(batches), tuple(reversed(batches))):
        for support, held in zip(support_batches, held_batches):
            meta, start, updated = one_step_gradients(loss, initial, support, held)
            for name, meta_gradient, start_gradient, updated_gradient in zip(names, meta, start, updated):
                if name not in deltas:
                    continue
                delta = deltas[name]
                if delta.ndim == 2:
                    meta_gradient = meta_gradient[CENTER]
                    start_gradient = start_gradient[CENTER]
                    updated_gradient = updated_gradient[CENTER]
                estimates["meta"][name] += row_projection(meta_gradient, delta) * len(held)
                estimates["start"][name] += row_projection(start_gradient, delta) * len(held)
                norm = updated_gradient.norm()
                if norm:
                    hessian_adjustment = meta_gradient - (1 - LR * WEIGHT_DECAY) * updated_gradient
                    hessian_ratios.append(float(hessian_adjustment.norm() / norm))
    for scores in estimates.values():
        for value in scores.values():
            value.div_(QUERY_COUNT)
    diagnostics = {
        "support_held_pairs": 2 * len(batches[0]),
        "exact_hessian_correction_to_updated_gradient_range": [min(hessian_ratios), max(hessian_ratios)]
        if hessian_ratios else None,
    }
    return estimates, diagnostics


def ranked_coefficients(scores: Tensor) -> Tensor:
    """把输出通道秩单调映射到 0.25 和 0.75 之间，并列取平均。"""
    return 0.5 + centered_ranks(scores) / (2 * (len(scores) - 1))


def combine(inputs: CandidateInputs, *, group: str) -> tuple[dict[str, Tensor], dict]:
    """仅导出根据留出方向重分配的可见卷积初值。"""
    midpoint, _ = interpolate_convolutions(inputs)
    deltas, slices = {}, {}
    for name, tensor in sorted(midpoint.items()):
        if tensor.ndim != 4:
            continue
        index = CENTER if name.startswith("layer4.") and tensor.shape[-2:] == (3, 3) else (...,)
        public, task = inputs.public_state[name][index], inputs.task_parameters[name][index]
        deltas[name] = task.double() - public.double()
        slices[name] = index
    shared = {"group": group, "split_seed": SPLIT_SEED, "permutation_seed": PERMUTATION_SEED,
              "temperature": TEMPERATURE, "inner_lr": LR, "inner_weight_decay": WEIGHT_DECAY,
              "inner_initial_momentum": 0.0, "anchor": "I_conv"}
    if not any(delta.any() for delta in deltas.values()):
        return midpoint, {**shared, "skip_reason": "identical_effective_convolutions"}
    with torch.enable_grad():
        estimates, inner = estimate(inputs, midpoint, deltas)
    generator = torch_generator(load_config(seed=PERMUTATION_SEED))
    diagnostics = {}
    for name, delta in deltas.items():
        start = inputs.public_state[name][slices[name]]
        target = midpoint[name][slices[name]]
        meta_scores, start_scores = estimates["meta"][name], estimates["start"][name]
        meta = ranked_coefficients(meta_scores)
        order = derangement(len(meta), generator)
        coefficients = {"meta": meta, "start": ranked_coefficients(start_scores), "permuted": meta[order]}
        exported = {}
        for label, weights in coefficients.items():
            update, _ = matched_update(delta, weights)
            exported[label] = (start.double() + update).to(target.dtype)
        target.copy_(exported[group])
        norm = float(delta.norm())
        diagnostics[name] = {
            "effective_positions": "center" if slices[name] == CENTER else "full",
            "meta_start_rank_correlation": rank_correlation(meta_scores, start_scores),
            "exported_relative_norm": {
                label: float((value.double() - start.double()).norm()) / norm if norm else None
                for label, value in exported.items()
            },
            "exported_meta_difference_to_task_delta": {
                label: float((exported["meta"].double() - exported[label].double()).norm()) / norm if norm else None
                for label in ("start", "permuted")
            },
        }
    return midpoint, {**shared, **inner, "convolutions": diagnostics}


def combine_meta(inputs: CandidateInputs) -> tuple[dict[str, Tensor], dict]:
    """用真实首步 SGD 的留出梯度决定通道偏好。"""
    return combine(inputs, group="meta")


def combine_start(inputs: CandidateInputs) -> tuple[dict[str, Tensor], dict]:
    """用相同留出样本在初值处的梯度对照。"""
    return combine(inputs, group="start")


def combine_permuted(inputs: CandidateInputs) -> tuple[dict[str, Tensor], dict]:
    """将首步留出梯度的通道偏好整环错配。"""
    return combine(inputs, group="permuted")


CONSTRUCTORS = {"C_meta": combine_meta, "C_start": combine_start, "C_permuted": combine_permuted}
