"""固定查询划分、原生特征读出与留出评分。"""

import math
from pathlib import Path

import torch
from torch import nn
from torch.nn.functional import linear

from autopaper.src.combination_training import AUTOPAPER, ROOT, exp03
from autopaper.src.inputs import QUERY_COUNT, load_inputs
from autopaper.src.query_metrics import centered_logp_mse, solve_fc_ridge
from config import load_config
from randomness import torch_generator

EPS = 1e-8
RIDGE_GRID = (0.1, 1.0, 10.0, 100.0)
SEEDS = (42, 1, 2)
FIT_COUNT = 400
STEPS = 800
BATCH_SIZE = 64


def split_indices():
    """复用 E0062 的固定 400/100 划分。"""
    split = torch.randperm(QUERY_COUNT, generator=torch_generator(load_config(seed=42)))
    return split[:FIT_COUNT], split[FIT_COUNT:]


def prepare_inputs(b_seed: int, bundle: Path | None = None):
    """只读取公共模型及经验证的查询发布包。"""
    config = load_config(seed=b_seed, b_ratio="0.01")
    settings = exp03.read_settings(ROOT / "exp/03_topk/config.toml")
    torch.set_num_threads(settings["cpu_threads"])
    model = exp03.build_public(settings, config)
    if bundle is None:
        bundle = AUTOPAPER / f"inputs/top12_b_seed_{b_seed}.pth"
    inputs = load_inputs(bundle, model, b_seed=b_seed)
    if any(not torch.equal(inputs.public_state[name], value) for name, value in model.state_dict().items()):
        raise ValueError("发布包公共张量与同种子公共模型不一致。")
    return config, model, inputs


def convolution_names(model, inputs):
    """确认真实可见与受保护卷积的分区。"""
    conv = {f"{name}.weight" for name, module in model.named_modules() if isinstance(module, nn.Conv2d)}
    visible = conv & inputs.task_parameters.keys()
    unknown = conv & set(inputs.protected)
    if (len(visible), len(unknown)) != (9, 11) or visible | unknown != conv:
        raise ValueError("卷积分区须包含 9 个可见卷积与 11 个未知卷积。")
    return visible, unknown


def batches_for(config, fit):
    """沿用 E0062 的逐轮打乱及尾批顺序。"""
    generator = torch_generator(config)
    batches = []
    while len(batches) < STEPS:
        order = torch.randperm(len(fit), generator=generator)
        batches.extend(fit[order].split(BATCH_SIZE))
    return batches[:STEPS]


def _metrics(logits, probabilities):
    mse = centered_logp_mse(logits, probabilities, eps=EPS).item()
    if not math.isfinite(mse):
        raise FloatingPointError("留出中心化 MSE 为非有限值。")
    agreement = (logits.argmax(1) == probabilities.argmax(1)).sum().item()
    return {"mse": mse, "agreement_pct": 100 * agreement / len(probabilities)}


@torch.no_grad()
def measure(model, x_val, p_val):
    """在评估模式下计算留出误差，并恢复各层原先的模式。"""
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        device = model.last_linear.weight.device
        logits = torch.cat([model(batch.to(device)) for batch in x_val.split(BATCH_SIZE)])
        return _metrics(logits, p_val.to(device))
    finally:
        for module, training in modes:
            module.training = training


@torch.no_grad()
def select_ridge(model, x_fit, p_fit, x_val, p_val):
    """用拟合集池化特征拟合读出，以留出误差选择岭系数。"""
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        head = model.last_linear
        device = head.weight.device

        def feature_matrix(images):
            return torch.cat([
                model.avgpool(model.features(batch.to(device))).flatten(1)
                for batch in images.split(BATCH_SIZE)
            ])

        fit = feature_matrix(x_fit)
        val = feature_matrix(x_val)
        if fit.shape[1] != 512 or val.shape[1] != 512:
            raise ValueError("原生池化特征须为 512 维。")
        p_fit, p_val = p_fit.to(device), p_val.to(device)
        grid = []
        best = None
        for lam in RIDGE_GRID:
            weight, bias = solve_fc_ridge(fit, p_fit, lam=lam, eps=EPS)
            result = {"lambda": lam, **_metrics(linear(val, weight, bias), p_val)}
            grid.append(result)
            if best is None or result["mse"] < best["mse"]:
                best = result
                head.weight.copy_(weight)
                head.bias.copy_(bias)
        return {**best, "grid": grid}
    finally:
        for module, training in modes:
            module.training = training
