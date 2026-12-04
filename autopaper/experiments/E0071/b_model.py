"""构建 E0071 的原生 B 与双符号 B，加载固定步数的评估权重。"""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from autopaper.src.combination_training import exp03, state_digest, validate_state
from config import load_config
from models.build import ResNet

SETTINGS = {"model": "resnet18", "dataset": "c100"}
ARCHITECTURES = {"joint": "native_resnet18", "strong": "dual_sign_resnet18"}


class SignedBN(nn.BatchNorm2d):
    """共享标准化过程，每通道学习两个符号相反的仿射分支。"""

    def __init__(self, public, alignment):
        super().__init__(public.num_features, eps=public.eps, momentum=public.momentum, affine=False)
        self.running_mean.copy_(public.running_mean)
        self.running_var.copy_(public.running_var)
        self.num_batches_tracked.copy_(public.num_batches_tracked)
        magnitude = public.weight.detach().abs().clamp_min(0.05)
        raw = magnitude + torch.log(-torch.expm1(-magnitude))
        self.raw_positive = nn.Parameter(raw.clone())
        self.raw_negative = nn.Parameter(raw.clone())
        self.bias_positive = nn.Parameter(public.bias.detach().clone())
        self.bias_negative = nn.Parameter(public.bias.detach().clone())
        self.gate = nn.Parameter(2 * alignment * public.weight.detach().sign())

    def forward(self, inputs, temperature):
        normalized = super().forward(inputs)
        positive = F.softplus(self.raw_positive)[None, :, None, None] * normalized
        negative = -F.softplus(self.raw_negative)[None, :, None, None] * normalized
        return (positive + self.bias_positive[None, :, None, None],
                negative + self.bias_negative[None, :, None, None],
                torch.sigmoid(self.gate / temperature)[None, :, None, None])


def activate(branches, slope, identity=0):
    positive, negative, gate = branches
    return (gate * F.leaky_relu(positive + identity, negative_slope=slope)
            + (1 - gate) * F.leaky_relu(negative + identity, negative_slope=slope))


class SignedBlock(nn.Module):
    """保留残差相加顺序，投影捷径处按两个门的乘积混合。"""

    def __init__(self, block, make_norm, prefix):
        super().__init__()
        self.conv1 = block.conv1
        self.bn1 = make_norm(block.bn1, prefix + ".conv1.weight")
        self.conv2 = block.conv2
        self.bn2 = make_norm(block.bn2, prefix + ".conv2.weight")
        self.downsample = None
        if block.downsample is not None:
            self.downsample = nn.Sequential(
                block.downsample[0],
                make_norm(block.downsample[1], prefix + ".downsample.0.weight"),
            )

    def forward(self, inputs, temperature, slope):
        hidden = activate(self.bn1(self.conv1(inputs), temperature), slope)
        main = self.bn2(self.conv2(hidden), temperature)
        if self.downsample is None:
            return activate(main, slope, inputs)
        positive, negative, gate = self.downsample[1](self.downsample[0](inputs), temperature)
        return gate * activate(main, slope, positive) + (1 - gate) * activate(main, slope, negative)


class SignedResNet(ResNet):
    """保留原生卷积名称、池化和分类头，替换激活及 BN 仿射路径。"""

    def __init__(self, public, make_norm):
        nn.Module.__init__(self)
        self.conv1 = public.conv1
        self.bn1 = make_norm(public.bn1, "conv1.weight")
        self.maxpool = public.maxpool
        self.avgpool = public.avgpool
        self.last_linear = public.last_linear
        for stage in ("layer1", "layer2", "layer3", "layer4"):
            blocks = getattr(public, stage)
            setattr(self, stage, nn.ModuleList(
                SignedBlock(block, make_norm, f"{stage}.{index}") for index, block in enumerate(blocks)
            ))
        self.temperature = 1.0
        self.slope = 0.2

    def features(self, inputs):
        x = self.maxpool(activate(self.bn1(self.conv1(inputs), self.temperature), self.slope))
        for stage in (self.layer1, self.layer2, self.layer3, self.layer4):
            for block in stage:
                x = block(x, self.temperature, self.slope)
        return x


def convolution_weights(model):
    return {name + ".weight": layer.weight for name, layer in model.named_modules()
            if isinstance(layer, nn.Conv2d)}


def set_activation(model, step):
    """第 1 至 600 步覆盖退火的两个端点。"""
    if isinstance(model, SignedResNet):
        fraction = min(max(step - 1, 0), 599) / 599
        model.temperature = 1.0 - 0.75 * fraction
        model.slope = 0.2 * (1.0 - fraction)


def build_student(group, b_seed, released=None):
    """公开初始化模型。已训练状态重建时可省略发布卷积。"""
    if group not in ARCHITECTURES:
        raise ValueError(f"未知训练组：{group}")
    public = exp03.build_public(SETTINGS, load_config(seed=b_seed))
    convolutions = convolution_weights(public)
    if len(convolutions) != 20:
        raise ValueError("预期 20 个公开卷积。")
    if released is not None:
        validate_state(released, convolutions)

    def make_norm(bn, conv):
        weight = convolutions[conv].detach().flatten(1)
        alignment = (weight.new_zeros(weight.shape[0]) if released is None else
                     F.cosine_similarity(weight, released[conv].flatten(1), dim=1).clamp(-1, 1))
        return SignedBN(bn, alignment)

    model = SignedResNet(public, make_norm) if group == "strong" else public
    if released is not None:
        with torch.no_grad():
            for name, weight in convolution_weights(model).items():
                weight.copy_(released[name])
    return model.eval()


def load_checkpoint(path: Path):
    """核对固定步训练权重，返回 CPU 评估模型与检查点。"""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    signature = saved["signature"]
    group = signature["group"]
    endpoints = {"joint": (800,), "strong": (800, 1000)}
    if (signature["architecture"] != ARCHITECTURES[group]
            or saved["step"] not in endpoints[group]
            or signature["b_seed"] not in (42, 1, 2)):
        raise ValueError("B 检查点的模型或步数与协议不符。")
    model = build_student(group, signature["b_seed"])
    state = saved["state_dict"]
    validate_state(state, model.state_dict())
    if state_digest(state) != saved["state_sha256"]:
        raise ValueError("B 检查点的张量摘要不符。")
    model.load_state_dict(state, strict=True)
    set_activation(model, saved["step"])
    return model, saved
