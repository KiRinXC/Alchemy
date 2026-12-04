"""E0071 的公开张量格式和固定查询划分。"""

from pathlib import Path
import re

import torch
from torch import nn

from autopaper.experiments.E0071.a_model import make_model
from autopaper.src.combination_training import state_digest, validate_state
from autopaper.src.query_study import split_indices

HERE = Path(__file__).resolve().parent
RELEASE = HERE / "release/bundle.pth"
FORMAT = "E0071_cifar100_frozen_bn_v1"
METADATA_KEYS = {
    "format", "teacher_sha256", "raw_images_sha256", "images_sha256", "probabilities_sha256",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def conv_names(model):
    return tuple(f"{name}.weight" for name, layer in model.named_modules() if isinstance(layer, nn.Conv2d))


def load_release(path=RELEASE):
    """只在 CPU 读取发布包。"""
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    validate_release(bundle)
    return bundle


def validate_release(bundle):
    """校验公开键、张量数值、独立存储与 400/100 划分。"""
    require(type(bundle) is dict and bundle.keys() == {"conv_weights", "images", "probabilities", "metadata"},
            "发布包必须恰好包含四个约定字段。")
    meta = bundle["metadata"]
    require(type(meta) is dict and meta.keys() == METADATA_KEYS and meta["format"] == FORMAT
            and all(type(meta[key]) is str and re.fullmatch("[0-9a-f]{64}", meta[key])
                    for key in METADATA_KEYS - {"format"}), "发布元数据不符合白名单。")
    model = make_model()
    names = conv_names(model)
    state = model.state_dict()
    require(len(names) == 20, "发布模型必须有 20 张卷积权重。")
    validate_state(bundle["conv_weights"], {name: state[name] for name in names})
    images, probabilities = bundle["images"], bundle["probabilities"]
    for name, value, shape in (("images", images, (500, 3, 32, 32)), ("probabilities", probabilities, (500, 100))):
        require(type(value) is torch.Tensor and value.dtype == torch.float32 and value.shape == shape
                and value.layout == torch.strided and bool(torch.isfinite(value).all()),
                f"{name} 的形状、精度或数值不符。")
        require(meta[f"{name}_sha256"] == state_digest({name: value}), f"{name} 指纹不符。")
    tensors = [*bundle["conv_weights"].values(), images, probabilities]
    pointers = set()
    for value in tensors:
        storage = value.untyped_storage()
        require(value.is_contiguous() and value.storage_offset() == 0
                and storage.nbytes() == value.numel() * value.element_size()
                and storage.data_ptr() not in pointers, "公开张量的存储有重叠或含额外字节。")
        pointers.add(storage.data_ptr())
    require(bool((probabilities > 0).all())
            and bool(torch.allclose(probabilities.double().sum(1), torch.ones(500, dtype=torch.float64),
                                    rtol=0, atol=2e-7)), "新 A 标签必须是有限且严格为正的概率分布。")
    fit, hold = split_indices()
    require(fit.shape == (400,) and hold.shape == (100,)
            and torch.equal(torch.cat((fit, hold)).sort().values, torch.arange(500)), "400/100 查询划分失配。")
