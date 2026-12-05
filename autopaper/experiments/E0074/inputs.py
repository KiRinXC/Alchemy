"""读取 E0074 当前 A 与可见性条件对应的 B 发布包。"""

from __future__ import annotations

import re
from pathlib import Path

import torch
from torch import Tensor

from autopaper.experiments.E0072.inputs import DIGEST_KEYS, state_digest, visible_template

HERE = Path(__file__).resolve().parent
TEACHERS = tuple(f"E{index}" for index in range(7))
VISIBILITIES = ("blackbox", "bnfc")
FORMAT = "E0074_cifar100_ablation_v1"
RELEASE = HERE / "release"


def bundle_path(teacher: str, visibility: str) -> Path:
    if teacher not in TEACHERS or visibility not in VISIBILITIES:
        raise ValueError(f"未知 E0074 条件：{teacher}/{visibility}")
    return RELEASE / f"{teacher}_{visibility}.pth"


def validate_bundle(bundle: dict, teacher: str, visibility: str, scheme: str,
                    expected: dict[str, Tensor]) -> None:
    """核验可见张量白名单、查询严格正概率和各张量独立储存。"""
    if type(bundle) is not dict or bundle.keys() != {"visible_state", "images", "probabilities", "metadata"}:
        raise ValueError("发布字段不符合白名单。")
    metadata = bundle["metadata"]
    if (type(metadata) is not dict or metadata.keys() != DIGEST_KEYS | {"format", "teacher", "visibility"}
            or (metadata["format"], metadata["teacher"], metadata["visibility"]) != (scheme, teacher, visibility)
            or any(type(metadata[key]) is not str or not re.fullmatch("[0-9a-f]{64}", metadata[key])
                   for key in DIGEST_KEYS)):
        raise ValueError("发布元数据不符合当前条件。")

    visible = bundle["visible_state"]
    if type(visible) is not dict or visible.keys() != expected.keys():
        raise ValueError("可见张量不符合当前遮罩。")
    specifications = {key: (value.shape, value.dtype) for key, value in expected.items()}
    specifications.update(images=((500, 3, 32, 32), torch.float32), probabilities=((500, 100), torch.float32))
    tensors = visible | {"images": bundle["images"], "probabilities": bundle["probabilities"]}
    pointers = set()
    for name, tensor in tensors.items():
        if (type(tensor) is not Tensor or tensor.device.type != "cpu"
                or tensor.layout != torch.strided or (tensor.shape, tensor.dtype) != specifications[name]
                or tensor.requires_grad or not torch.isfinite(tensor).all()):
            raise ValueError(f"发布张量的设备、形状、精度或数值不符：{name}")
        storage = tensor.untyped_storage()
        if (not tensor.is_contiguous() or tensor.storage_offset() != 0
                or storage.nbytes() != tensor.numel() * tensor.element_size()
                or storage.data_ptr() in pointers):
            raise ValueError(f"发布张量含额外储存或存在储存别名：{name}")
        pointers.add(storage.data_ptr())

    probabilities = bundle["probabilities"]
    if ((probabilities <= 0).any()
            or not torch.allclose(probabilities.double().sum(1), torch.ones(500, dtype=torch.double),
                                  atol=1e-6, rtol=0)):
        raise ValueError("每行必须为严格正的完整类别概率分布。")
    for name, state in (("visible", visible), ("images", {"images": bundle["images"]}),
                        ("probabilities", {"probabilities": probabilities})):
        if metadata[f"{name}_sha256"] != state_digest(state):
            raise ValueError(f"张量摘要不匹配：{name}")


def load_bundle(teacher: str, visibility: str) -> dict:
    """在 CPU 只打开指定条件的一个文件。"""
    bundle = torch.load(bundle_path(teacher, visibility), map_location="cpu", weights_only=True)
    validate_bundle(bundle, teacher, visibility, FORMAT, visible_template(visibility))
    return bundle
