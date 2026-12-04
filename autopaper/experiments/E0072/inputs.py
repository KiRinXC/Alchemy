"""读取 E0072 单个条件的 B 合法输入。"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import torch
from torch import Tensor, nn
from torchvision.models import resnet18

from models.build import ResNet

RELEASE = Path(__file__).resolve().parent / "release"
TEACHERS = ("old", "new")
VISIBILITIES = ("blackbox", "top10", "bnfc")
FORMAT = "E0072_cifar100_visibility_v1"
HEAD = {"last_linear.weight", "last_linear.bias"}
TOP10 = HEAD | {
    "layer1.0.conv1.weight", "layer1.0.conv2.weight", "layer1.1.conv1.weight",
    "layer1.1.conv2.weight", "layer2.0.conv1.weight", "layer2.0.conv2.weight",
    "layer2.1.conv1.weight", "layer2.1.conv2.weight", "layer3.0.conv1.weight",
}
DIGEST_KEYS = {"teacher_sha256", "images_sha256", "probabilities_sha256", "visible_sha256"}


def state_digest(state: dict[str, Tensor]) -> str:
    """按张量键、精度、形状和连续字节计算稳定摘要。"""
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(json.dumps((name, str(tensor.dtype), list(tensor.shape))).encode())
        array = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        digest.update(memoryview(array))
    return digest.hexdigest()


def visible_template(visibility: str) -> dict[str, Tensor]:
    """根据公开模型结构给出允许张量的键、形状和精度。"""
    if visibility not in VISIBILITIES:
        raise ValueError(f"未知可见性：{visibility}")
    if visibility == "blackbox":
        return {}
    with torch.device("meta"):
        model = ResNet(resnet18(weights=None, num_classes=100))
    state = model.state_dict()
    if visibility == "top10":
        return {name: value for name, value in state.items() if name not in TOP10}
    return {f"{name}.weight": state[f"{name}.weight"] for name, module in model.named_modules()
            if isinstance(module, nn.Conv2d)}


def bundle_path(teacher: str, visibility: str) -> Path:
    if teacher not in TEACHERS or visibility not in VISIBILITIES:
        raise ValueError(f"未知 E0072 条件：{teacher}/{visibility}")
    return RELEASE / f"{teacher}_{visibility}.pth"


def validate_bundle(bundle: dict, teacher: str, visibility: str) -> None:
    """核验字段白名单、模型形状、查询概率和各张量独立存储。"""
    if type(bundle) is not dict or bundle.keys() != {"visible_state", "images", "probabilities", "metadata"}:
        raise ValueError("E0072 发布字段不符合白名单。")
    metadata = bundle["metadata"]
    if (type(metadata) is not dict or metadata.keys() != DIGEST_KEYS | {"format", "teacher", "visibility"}
            or (metadata["format"], metadata["teacher"], metadata["visibility"]) != (FORMAT, teacher, visibility)
            or any(type(metadata[key]) is not str or not re.fullmatch("[0-9a-f]{64}", metadata[key])
                   for key in DIGEST_KEYS)):
        raise ValueError("E0072 元数据不符合当前条件。")

    visible = bundle["visible_state"]
    expected = visible_template(visibility)
    if type(visible) is not dict or visible.keys() != expected.keys():
        raise ValueError("A 状态的可见张量键不符合当前掩码。")
    specifications = {key: (value.shape, value.dtype) for key, value in expected.items()}
    specifications.update(images=((500, 3, 32, 32), torch.float32), probabilities=((500, 100), torch.float32))
    tensors = visible | {"images": bundle["images"], "probabilities": bundle["probabilities"]}
    pointers = set()
    for name, tensor in tensors.items():
        if (type(tensor) is not Tensor or tensor.device.type != "cpu"
                or tensor.layout != torch.strided or (tensor.shape, tensor.dtype) != specifications[name]
                or tensor.requires_grad or not torch.isfinite(tensor).all()):
            raise ValueError(f"E0072 张量的设备、形状、精度或数值不符：{name}")
        storage = tensor.untyped_storage()
        if (not tensor.is_contiguous() or tensor.storage_offset() != 0
                or storage.nbytes() != tensor.numel() * tensor.element_size()
                or storage.data_ptr() in pointers):
            raise ValueError(f"E0072 张量含额外存储或存储别名：{name}")
        pointers.add(storage.data_ptr())

    probabilities = bundle["probabilities"]
    if ((probabilities <= 0).any()
            or not torch.allclose(probabilities.double().sum(1), torch.ones(500, dtype=torch.double),
                                  atol=1e-6, rtol=0)):
        raise ValueError("缓存的完整类别概率必须为严格正的分布。")
    for name, state in (("visible", visible), ("images", {"images": bundle["images"]}),
                        ("probabilities", {"probabilities": probabilities})):
        if metadata[f"{name}_sha256"] != state_digest(state):
            raise ValueError(f"E0072 张量摘要不匹配：{name}")


def load_bundle(teacher: str, visibility: str) -> dict:
    """在 CPU 仅读取并核验当前条件的一个发布包。"""
    bundle = torch.load(bundle_path(teacher, visibility), map_location="cpu", weights_only=True)
    validate_bundle(bundle, teacher, visibility)
    return bundle
