"""用完整可见残差块的两源响应拟合最后一层卷积中心。"""

from copy import deepcopy

import torch
from torch import Tensor
from torchvision.models import resnet18

from autopaper.experiments.E0048.method import combine_affine
from autopaper.src.inputs import CLASS_COUNT, QUERY_COUNT, CandidateInputs
from config import load_config
from models.build import ResNet
from randomness import numpy_generator, preserve_rng_state

BLOCK = "layer4.1"
WEIGHT = f"{BLOCK}.conv2.weight"
CENTER = (slice(None), slice(None), 1, 1)
SPLIT_SEED = 5101
RIDGE = 0.1
Batch = tuple[Tensor, Tensor, Tensor]


def make_endpoints(inputs: CandidateInputs, model: ResNet) -> tuple:
    """用原生块核对可见边界，并以公共缓冲区创建两个局部端点。"""
    anchor = model.get_submodule(BLOCK)
    names = {name for name, _ in anchor.named_parameters()}
    missing = {f"{BLOCK}.{name}" for name in names} - inputs.task_parameters.keys()
    if missing:
        raise ValueError(f"端点要求整个残差块参数可见，缺少 {sorted(missing)}")
    public_state = {name: inputs.public_state[f"{BLOCK}.{name}"] for name in anchor.state_dict()}
    task_state = public_state | {name: inputs.task_parameters[f"{BLOCK}.{name}"] for name in names}
    endpoints = (deepcopy(anchor), deepcopy(anchor))
    for block, state in zip(endpoints, (public_state, task_state)):
        block.load_state_dict(state, strict=True)
        block.train()
    return endpoints


def block_rows(block, x: Tensor) -> tuple[Tensor, Tensor]:
    """执行残差分支至 Conv2，返回卷积输入和 BN2 前响应。"""
    features = block.relu(block.bn1(block.conv1(x)))
    response = block.conv2(features)
    return features[:, :, 0, 0].double(), response[:, :, 0, 0].double()


@torch.no_grad()
def capture_batches(inputs: CandidateInputs, model: ResNet, endpoints: tuple) -> list[Batch]:
    """先拆查询再批内中心化，使用同一锚点块输入评估各端点。"""
    halves = numpy_generator(load_config(seed=SPLIT_SEED)).permutation(QUERY_COUNT).reshape(2, -1)
    anchor = model.get_submodule(BLOCK)
    captured = []
    for half in halves:
        batches = []
        for images in inputs.images[half].split(64):
            block_input = model.maxpool(model.relu(model.bn1(model.conv1(images))))
            block_input = model.layer3(model.layer2(model.layer1(block_input)))
            block_input = model.layer4[0](block_input)
            if block_input.shape[1:] != (512, 1, 1) or anchor.conv2.kernel_size != (3, 3):
                raise ValueError(f"当前拟合要求原生 512×1×1 块输入和 3×3 Conv2：{block_input.shape}")
            features, response = block_rows(anchor, block_input)
            _, public = block_rows(endpoints[0], block_input)
            _, task = block_rows(endpoints[1], block_input)
            residual = (public + task) / 2 - response
            features -= features.mean(dim=0)
            residual -= residual.mean(dim=0)
            batches.append((features, residual, residual.roll(1, dims=0)))
        captured.append(tuple(torch.cat(parts) for parts in zip(*batches)))
    return captured


def fit_pair(rows: Batch) -> tuple[Tensor, Tensor, float, str | None]:
    """同一对偶 Gram 求两组修正，将错配修正范数配到真实修正。"""
    features, residual, shifted = rows
    gram = features @ features.T
    trace = gram.trace()
    zero = torch.zeros((features.shape[1], residual.shape[1]), dtype=features.dtype)
    if trace == 0:
        return zero, zero, 0.0, "zero_feature_gram"
    effective_rank = float(trace.square() / gram.square().sum())
    reg = RIDGE * trace / len(features)
    gram.diagonal().add_(reg)
    coefficients = torch.linalg.solve(gram, torch.cat((residual, shifted), dim=1))
    fitted, control = (features.T @ coefficients).chunk(2, dim=1)
    fit_norm, control_norm = fitted.norm(), control.norm()
    if fit_norm == 0 or control_norm <= 1e-12 * fit_norm:
        return zero, zero, effective_rank, "zero_or_near_zero_update"
    return fitted, control * (fit_norm / control_norm), effective_rank, None


def score(rows: Batch, update: Tensor) -> float | None:
    """计算相对零修正的留出残差平方误差。"""
    features, residual, _ = rows
    baseline = float(residual.square().sum())
    return float((features @ update - residual).square().sum()) / baseline if baseline else None


def combine(inputs: CandidateInputs, *, group: str) -> tuple[dict[str, Tensor], dict]:
    """只把双半响应拟合的修正写入锚点 Conv2 中心。"""
    anchor_state, _ = combine_affine(inputs)
    with preserve_rng_state():
        model = ResNet(resnet18(weights=None, num_classes=CLASS_COUNT))
    endpoints = make_endpoints(inputs, model)
    details = {
        "group": group, "anchor": "E0048/C_affine", "block": BLOCK, "ridge": RIDGE,
        "split_seed": SPLIT_SEED, "endpoint_sources": {
            "prefix_parameters": "C_affine", "local_parameters": ["public", "visible_task"],
            "initial_buffers": "public", "batch_normalization": "train",
            "inputs": "published_images", "modified_state": f"{WEIGHT}[:,:,1,1]",
        },
    }
    if all(torch.equal(value, inputs.public_state[name]) for name, value in inputs.task_parameters.items()):
        return anchor_state, {**details, "skip_reason": "identical_sources"}
    model.load_state_dict(inputs.public_state | anchor_state, strict=True)
    model.train()
    halves = capture_batches(inputs, model, endpoints)
    folds = []
    for fitted_rows, held_rows in zip(halves, reversed(halves)):
        fit, control, rank, reason = fit_pair(fitted_rows)
        folds.append({
            "fit_relative_squared_error": score(held_rows, fit),
            "shifted_relative_squared_error": score(held_rows, control),
            "fit_norm": float(fit.norm()), "shifted_norm": float(control.norm()),
            "gram_effective_rank": rank, "skip_reason": reason,
        })
    full = tuple(torch.cat(parts) for parts in zip(*halves))
    fit, control, rank, reason = fit_pair(full)
    center = anchor_state[WEIGHT][CENTER]
    stored = [(center.double() + update.T).to(center.dtype) for update in (fit, control)]
    exported = [float((value.double() - center.double()).norm()) for value in stored]
    task_delta = inputs.task_parameters[WEIGHT][CENTER].double() - inputs.public_state[WEIGHT][CENTER].double()
    task_norm = float(task_delta.norm())
    center.copy_(stored[0 if group == "fit" else 1])
    return anchor_state, {
        **details, "folds": folds, "skip_reason": reason, "gram_effective_rank": rank,
        "exported_update_norm": dict(zip(("fit", "shifted"), exported)),
        "exported_update_to_task_delta": {
            name: norm / task_norm if task_norm else None for name, norm in zip(("fit", "shifted"), exported)
        },
    }


def combine_fit(inputs: CandidateInputs) -> tuple[dict[str, Tensor], dict]:
    """拟合同图的两源平均局部响应。"""
    return combine(inputs, group="fit")


def combine_shifted(inputs: CandidateInputs) -> tuple[dict[str, Tensor], dict]:
    """拟合批内错配响应并匹配同图修正范数。"""
    return combine(inputs, group="shifted")


CONSTRUCTORS = {"C_fit": combine_fit, "C_shifted": combine_shifted}
