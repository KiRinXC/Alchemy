"""交叉两个同支持的任务通道重排，拆分生产端与消费端的影响。"""

from copy import deepcopy

import torch
from torch import Tensor
from torchvision.models import resnet18

from autopaper.experiments.E0046.method import interpolate_convolutions
from autopaper.experiments.E0056.method import (
    AFFINE,
    BLOCK,
    CONVOLUTIONS,
    SHUFFLE_SEED,
    SPLIT_SEED,
    collect_correlations,
    make_endpoints,
    merge_convolutions,
    permute_block,
    prefix,
    select_swaps,
    shuffled_swaps,
)
from autopaper.src.inputs import CLASS_COUNT, QUERY_COUNT, CandidateInputs
from config import load_config
from models.build import ResNet
from randomness import numpy_generator, preserve_rng_state

SECOND_SEED = 5901
CONSUMER = "conv2.weight"


def second_shuffle(matched: Tensor) -> Tensor:
    """在同一移动支持上用独立随机流共轭配对。"""
    indices = torch.arange(len(matched))
    moved = indices[matched != indices]
    q = indices.clone()
    generator = numpy_generator(load_config(seed=SECOND_SEED))
    q[moved] = torch.as_tensor(generator.permutation(moved.numpy()))
    return q.argsort()[matched[q]]


def cross(producer: dict[str, Tensor], consumer: dict[str, Tensor]) -> dict[str, Tensor]:
    """保留生产者的 Conv1 与 BN1，替换消费侧 Conv2。"""
    return producer | {CONSUMER: consumer[CONSUMER]}


@torch.no_grad()
def held_task_errors(inputs: CandidateInputs, model: ResNet, task, permutations: dict[str, Tensor]) -> dict:
    """用独立留出图像测量训练态原任务块对两类交叉的响应。"""
    state = task.state_dict()
    states = {label: permute_block(state, order) for label, order in permutations.items()}
    variants = states | {
        "first_second": cross(states["first"], states["second"]),
        "second_first": cross(states["second"], states["first"]),
    }
    blocks = {}
    for label, changed in variants.items():
        block = deepcopy(task)
        block.load_state_dict(state | changed, strict=True)
        blocks[label] = block.train()
    task.train()
    held = numpy_generator(load_config(seed=SPLIT_SEED)).permutation(QUERY_COUNT)[400:]
    diagonal_error = {"first": 0.0, "second": 0.0}
    errors = {label: [] for label in ("first_second", "second_first")}
    opposing_error = 0.0
    for images in inputs.images[held].split(64):
        x = prefix(model, images)
        reference = task(x)
        predictions = {label: block(x) for label, block in blocks.items()}
        for label in diagonal_error:
            diagonal_error[label] = max(diagonal_error[label], float((predictions[label] - reference).abs().max()))
        for label, parts in errors.items():
            residual = (predictions[label].double() - reference.double()).flatten(1).square().sum(dim=1)
            denominator = reference.double().flatten(1).square().sum(dim=1)
            valid = denominator > 0
            parts.append(residual[valid] / denominator[valid])
        opposing_error = max(opposing_error, float((predictions["first_second"] - predictions["second_first"]).abs().max()))
    return {
        "held_raw_task_diagonal_max_abs_error": diagonal_error,
        "held_raw_task_antidiagonal_mean_relative_squared_error": {
            label: float(torch.cat(parts).mean()) if any(part.numel() for part in parts) else None
            for label, parts in errors.items()
        },
        "held_raw_task_antidiagonal_max_abs_difference": opposing_error,
    }


def combinations(inputs: CandidateInputs) -> tuple[dict, dict]:
    """构造两个对角和两个反对角，向运行入口只提供新增三组。"""
    midpoint, _ = interpolate_convolutions(inputs)
    with preserve_rng_state():
        model = ResNet(resnet18(weights=None, num_classes=CLASS_COUNT))
    endpoints = make_endpoints(inputs, model)
    metadata = {
        "anchor": "I_conv", "block": BLOCK, "split_seed": SPLIT_SEED,
        "first_shuffle_seed": SHUFFLE_SEED, "second_shuffle_seed": SECOND_SEED,
        "modified_parameters": [f"{BLOCK}.{name}" for name in CONVOLUTIONS + AFFINE],
        "initial_buffers": "public", "endpoints_bn": "train", "held_images": 100,
    }
    if all(torch.equal(value, inputs.public_state[name]) for name, value in inputs.task_parameters.items()):
        return {"fallback": midpoint}, {**metadata, "skip_reason": "identical_sources"}
    model.load_state_dict(inputs.public_state | midpoint, strict=True)
    model.train()
    correlations = collect_correlations(inputs, model, endpoints)
    matched = select_swaps(*correlations[:2])
    indices = torch.arange(len(matched))
    moved = matched != indices
    if not moved.any():
        return {"fallback": midpoint}, {**metadata, "skip_reason": "no_consistent_swaps"}
    first, second = shuffled_swaps(matched), second_shuffle(matched)
    if not torch.equal(first != indices, moved) or not torch.equal(second != indices, moved):
        raise ValueError("两套任务重排必须保持同一移动支持。")
    permutations = {"first": first, "second": second}
    outputs, norms = merge_convolutions(inputs, endpoints[1].state_dict(), permutations)
    if not outputs:
        return {"fallback": midpoint}, {**metadata, "skip_reason": "degenerate_permuted_displacement"}
    diagnostics = held_task_errors(inputs, model, endpoints[1], permutations)
    variants = outputs | {
        "first_second": cross(outputs["first"], outputs["second"]),
        "second_first": cross(outputs["second"], outputs["first"]),
    }
    return {
        label: midpoint | {f"{BLOCK}.{name}": value for name, value in state.items()}
        for label, state in variants.items()
    }, {
        **metadata, **diagnostics, "moved_channels": int(moved.sum()),
        "permutations_differing_channels": int((first != second).sum()),
        "diagonal_convolution_norms": norms,
    }


def combine(inputs: CandidateInputs, *, group: str) -> tuple[dict[str, Tensor], dict]:
    """取指定的生产者与消费者组合。"""
    states, diagnostics = combinations(inputs)
    return states["fallback" if "fallback" in states else group], {**diagnostics, "group": group}


def combine_coherent_second(inputs: CandidateInputs) -> tuple[dict[str, Tensor], dict]:
    """生产与消费端均取第二套任务重排。"""
    return combine(inputs, group="second")


def combine_first_second(inputs: CandidateInputs) -> tuple[dict[str, Tensor], dict]:
    """以第一套重排为生产端、第二套为消费端。"""
    return combine(inputs, group="first_second")


def combine_second_first(inputs: CandidateInputs) -> tuple[dict[str, Tensor], dict]:
    """以第二套重排为生产端、第一套为消费端。"""
    return combine(inputs, group="second_first")


CONSTRUCTORS = {
    "C_coherent_second": combine_coherent_second,
    "C_first_second": combine_first_second,
    "C_second_first": combine_second_first,
}
