"""匹配完整可见残差块内部通道，再合并公共与任务卷积。"""

from copy import deepcopy

import torch
from torch import Tensor
from torchvision.models import resnet18

from autopaper.experiments.E0046.method import interpolate_convolutions
from autopaper.src.inputs import CLASS_COUNT, QUERY_COUNT, CandidateInputs
from config import load_config
from models.build import ResNet
from randomness import numpy_generator, preserve_rng_state

BLOCK = "layer3.1"
SPLIT_SEED = 5601
SHUFFLE_SEED = 5602
MIN_GAIN = 0.05
CONVOLUTIONS = ("conv1.weight", "conv2.weight")
AFFINE = ("bn1.weight", "bn1.bias")


def make_endpoints(inputs: CandidateInputs, model: ResNet) -> tuple:
    """核对完整可见块，由公共缓冲构造两个局部端点。"""
    block = model.get_submodule(BLOCK)
    names = {name for name, _ in block.named_parameters()}
    missing = {f"{BLOCK}.{name}" for name in names} - inputs.task_parameters.keys()
    if missing:
        raise ValueError(f"端点需要整个残差块的可见参数，缺少 {sorted(missing)}")
    public = {name: inputs.public_state[f"{BLOCK}.{name}"] for name in block.state_dict()}
    task = public | {name: inputs.task_parameters[f"{BLOCK}.{name}"] for name in names}
    endpoints = deepcopy(block), deepcopy(block)
    for endpoint, state in zip(endpoints, (public, task)):
        endpoint.load_state_dict(state, strict=True)
        endpoint.train()
    return endpoints


def prefix(model: ResNet, images: Tensor) -> Tensor:
    """在共同锚点取得目标残差块输入。"""
    x = model.maxpool(model.relu(model.bn1(model.conv1(images))))
    return model.layer3[0](model.layer2(model.layer1(x)))


def channel_correlation(public: Tensor, task: Tensor) -> Tensor:
    """以图像和空间位置为成对观测计算通道相关。"""
    p, a = public - public.mean(dim=0), task - task.mean(dim=0)
    denominator = p.norm(dim=0)[:, None] * a.norm(dim=0)[None, :]
    numerators = p.T @ a
    return torch.where(denominator > 0, numerators / denominator.clamp_min(1e-30), 0.0)


@torch.no_grad()
def collect_correlations(inputs: CandidateInputs, model: ResNet, endpoints: tuple) -> list[Tensor]:
    """先按固定索引拆分三折，再独立使用训练态 BN 提取相关。"""
    order = numpy_generator(load_config(seed=SPLIT_SEED)).permutation(QUERY_COUNT)
    correlations = []
    for fold in (order[:200], order[200:400], order[400:]):
        samples = [[], []]
        for images in inputs.images[fold].split(64):
            x = prefix(model, images)
            for block, values in zip(endpoints, samples):
                feature = block.relu(block.bn1(block.conv1(x)))
                values.append(feature.movedim(1, -1).reshape(-1, feature.shape[1]).double())
        correlations.append(channel_correlation(*(torch.cat(values) for values in samples)))
    return correlations


def select_swaps(first: Tensor, second: Tensor) -> Tensor:
    """按两折及两个方向的最小增益贪心选不交叉的交换。"""
    gain = torch.minimum(first - first.diag()[:, None], second - second.diag()[:, None])
    min_gain = torch.minimum(gain, gain.T)
    candidates = torch.nonzero(torch.triu(min_gain >= MIN_GAIN, diagonal=1)).tolist()
    candidates.sort(key=lambda item: -float(min_gain[item[0], item[1]]))
    permutation = torch.arange(len(first))
    used = set()
    for i, j in candidates:
        if i not in used and j not in used:
            permutation[i], permutation[j] = j, i
            used.update((i, j))
    return permutation


def shuffled_swaps(permutation: Tensor) -> Tensor:
    """在移动支持内共轭变换交换，保持不动通道及循环长度。"""
    indices = torch.arange(len(permutation))
    moved = indices[permutation != indices]
    q = indices.clone()
    generator = numpy_generator(load_config(seed=SHUFFLE_SEED))
    q[moved] = torch.as_tensor(generator.permutation(moved.numpy()))
    return q.argsort()[permutation[q]]


def permute_block(state: dict[str, Tensor], permutation: Tensor) -> dict[str, Tensor]:
    """同步重排 Conv1 输出、BN1 仿射及 Conv2 输入。"""
    return {
        "conv1.weight": state["conv1.weight"][permutation],
        "bn1.weight": state["bn1.weight"][permutation],
        "bn1.bias": state["bn1.bias"][permutation],
        "conv2.weight": state["conv2.weight"][:, permutation],
    }


def correlation_gain(correlation: Tensor, permutation: Tensor, moved: Tensor) -> float:
    """汇总移动通道相对同编号相关的平均增益。"""
    return float((correlation[moved, permutation[moved]] - correlation[moved, moved]).mean())


def merge_convolutions(inputs: CandidateInputs, task: dict, permutations: dict) -> tuple[dict, dict]:
    """给重排卷积匹配原两源位移的等权范数。"""
    outputs, norms = {}, {}
    for group, permutation in permutations.items():
        result = permute_block(task, permutation)
        norms[group] = {}
        for name in CONVOLUTIONS:
            public = inputs.public_state[f"{BLOCK}.{name}"]
            original_norm = (task[name].double() - public.double()).norm()
            delta = result[name].double() - public.double()
            permuted_norm = delta.norm()
            if permuted_norm == 0 and original_norm > 0:
                return {}, {}
            scale = 0.5 * original_norm / permuted_norm if permuted_norm else 0.0
            result[name] = (public.double() + scale * delta).to(public.dtype)
            norms[group][name] = {
                "original_source_norm": float(original_norm),
                "exported_norm": float((result[name].double() - public.double()).norm()),
            }
        outputs[group] = result
    return outputs, norms


def combine(inputs: CandidateInputs, *, group: str) -> tuple[dict[str, Tensor], dict]:
    """只合并目标块的两层卷积与中间仿射，其他参数沿用 I_conv。"""
    midpoint, _ = interpolate_convolutions(inputs)
    with preserve_rng_state():
        model = ResNet(resnet18(weights=None, num_classes=CLASS_COUNT))
    endpoints = make_endpoints(inputs, model)
    shared = {
        "group": group, "block": BLOCK, "anchor": "I_conv", "split_seed": SPLIT_SEED,
        "shuffle_seed": SHUFFLE_SEED, "min_swap_gain": MIN_GAIN, "fold_sizes": [200, 200, 100],
        "modified_parameters": [f"{BLOCK}.{name}" for name in CONVOLUTIONS + AFFINE],
        "initial_buffers": "public", "correlation_bn": "train", "endpoints": ["public", "visible_task"],
    }
    if all(torch.equal(value, inputs.public_state[name]) for name, value in inputs.task_parameters.items()):
        return midpoint, {**shared, "moved_channels": 0, "skip_reason": "identical_sources"}
    model.load_state_dict(inputs.public_state | midpoint, strict=True)
    model.train()
    correlations = collect_correlations(inputs, model, endpoints)
    matched = select_swaps(*correlations[:2])
    rows = torch.arange(len(matched))
    moved = rows[matched != rows]
    if not moved.numel():
        return midpoint, {**shared, "moved_channels": 0, "skip_reason": "no_consistent_swaps"}
    shuffled = shuffled_swaps(matched)
    permutations = {"matched": matched, "shuffled": shuffled}
    outputs, norms = merge_convolutions(inputs, endpoints[1].state_dict(), permutations)
    if not outputs:
        return midpoint, {**shared, "moved_channels": moved.numel(), "skip_reason": "degenerate_permuted_displacement"}
    state = midpoint | {f"{BLOCK}.{name}": value for name, value in outputs[group].items()}
    return state, {
        **shared, "moved_channels": moved.numel(), "permutations_differing_channels": int((matched != shuffled).sum()),
        "fit_correlation_gains": {
            label: [correlation_gain(correlation, permutation, moved) for correlation in correlations[:2]]
            for label, permutation in permutations.items()
        },
        "held_correlation_gains": {
            label: correlation_gain(correlations[2], permutation, moved) for label, permutation in permutations.items()
        },
        "convolution_norms": norms,
    }


def combine_matched(inputs: CandidateInputs) -> tuple[dict[str, Tensor], dict]:
    """使用两折一致的跨源通道交换。"""
    return combine(inputs, group="matched")


def combine_shuffled(inputs: CandidateInputs) -> tuple[dict[str, Tensor], dict]:
    """使用相同移动支持和循环长度的错配交换。"""
    return combine(inputs, group="shuffled")


CONSTRUCTORS = {"C_matched": combine_matched, "C_shuffled": combine_shuffled}
