"""E0071 的 ResNet18、官方训练数据与无状态 BN 前向。"""

from __future__ import annotations

import pickle
from pathlib import Path

import torch
from torch import Tensor, nn
from torchvision.models import resnet18

from models.build import ResNet
from randomness import preserve_rng_state

ROOT = Path(__file__).resolve().parents[3]
TRAIN_PATH = ROOT / "dataset/raw/c100/cifar-100-python/train"
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2023, 0.1994, 0.2010)


def make_model() -> ResNet:
    """构造与既有权重匹配的 CPU 模型，不加载任何权重。"""
    with preserve_rng_state(), torch.device("cpu"):
        return ResNet(resnet18(weights=None, num_classes=100))


def load_train() -> tuple[Tensor, Tensor]:
    """仅打开 CIFAR-100 官方训练文件，返回 CPU NCHW 图片和细分类标签。"""
    with TRAIN_PATH.open("rb") as stream:
        data = pickle.load(stream, encoding="latin1")
    images = torch.from_numpy(data["data"]).reshape(-1, 3, 32, 32)
    labels = torch.tensor(data["fine_labels"], dtype=torch.long)
    if images.shape != (50_000, 3, 32, 32) or images.dtype != torch.uint8 or labels.shape != (50_000,):
        raise ValueError("CIFAR-100 官方训练文件的样本数或格式不符。")
    return images, labels


def normalization(device: torch.device) -> tuple[Tensor, Tensor]:
    """预先构造归一化常量以供训练批次共享。"""
    return tuple(torch.tensor(values, device=device, dtype=torch.float32).view(1, 3, 1, 1)
                 for values in (MEAN, STD))


def normalize(inputs: Tensor, constants: tuple[Tensor, Tensor] | None = None) -> Tensor:
    """将 uint8 图片缩放到 [0, 1]，再执行 CIFAR 归一化。"""
    mean, std = normalization(inputs.device) if constants is None else constants
    return inputs.to(torch.float32).div_(255).sub_(mean).div_(std)


class StrippedModel(nn.Module):
    """共用卷积和分类头，BN 只使用当前批次统计。"""

    def __init__(self, model: ResNet) -> None:
        super().__init__()
        # 新建计算拓扑，直接注册共享模块，不读入原 BN 的参数和缓冲区。
        graph = make_model()
        for name, module in model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                self._replace(graph, name, module)
            elif isinstance(module, nn.BatchNorm2d):
                bare_bn = nn.BatchNorm2d(module.num_features, eps=module.eps, affine=False, track_running_stats=False)
                self._replace(graph, name, bare_bn)
        self.graph = graph
        self.train()

    @staticmethod
    def _replace(graph: ResNet, name: str, module: nn.Module) -> None:
        parent, _, child = name.rpartition(".")
        setattr(graph.get_submodule(parent), child, module)

    def forward(self, inputs: Tensor) -> tuple[Tensor, Tensor]:
        pooled = self.graph.features(inputs).mean(dim=(-2, -1))
        return pooled, self.graph.last_linear(pooled)
