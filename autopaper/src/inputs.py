"""加载经可信制备发布的 Top-k 候选输入。"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import torch
from torch import Tensor, nn

MODEL = "resnet18"
DATASET = "c100"
TOP_K = 12
SUPPORTED_TOP_K = (10, TOP_K)
QUERY_COUNT = 500
CLASS_COUNT = 100
HEAD = {"last_linear.weight", "last_linear.bias"}


@dataclass(frozen=True)
class CandidateInputs:
    """候选共享的输入张量，作为只读数据使用。"""

    b_seed: int
    protected: tuple[str, ...]
    public_state: dict[str, Tensor]
    task_parameters: dict[str, Tensor]
    task_buffers: dict[str, Tensor]
    images: Tensor
    probabilities: Tensor

    def initial_state(self) -> dict[str, Tensor]:
        """按当前参数和缓冲区来源构造 Exp03 的直接混合状态。"""
        return self.public_state | self.task_parameters | self.task_buffers

    def with_public_sources(self) -> CandidateInputs:
        """在方法构造前用公共状态替换全部可见任务张量。"""
        return replace(
            self,
            task_parameters={name: self.public_state[name] for name in self.task_parameters},
            task_buffers={name: self.public_state[name] for name in self.task_buffers},
        )


def _validate_state(label: str, state: dict, expected: dict[str, Tensor]) -> None:
    if not isinstance(state, dict) or state.keys() != expected.keys():
        raise ValueError(f"{label}的张量键集合与协议不符。")
    for name, reference in expected.items():
        tensor = state[name]
        if (not isinstance(tensor, Tensor) or tensor.device.type != "cpu"
                or tensor.shape != reference.shape or tensor.dtype != reference.dtype):
            raise ValueError(f"{label}包含形状、精度或设备不符的张量：{name}")


def _validate_query(images: Tensor, probabilities: Tensor) -> None:
    for name, tensor, shape in (
        ("查询图片", images, (QUERY_COUNT, 3, 32, 32)),
        ("查询概率", probabilities, (QUERY_COUNT, CLASS_COUNT)),
    ):
        if (not isinstance(tensor, Tensor) or tensor.device.type != "cpu"
                or tensor.shape != shape or tensor.dtype != torch.float32 or not torch.isfinite(tensor).all()):
            raise ValueError(f"{name}的形状、精度、设备或数值无效。")
    if (probabilities < 0).any() or not torch.allclose(
        probabilities.sum(dim=1), probabilities.new_ones(QUERY_COUNT), atol=1e-6, rtol=0
    ):
        raise ValueError("查询概率每行必须是完整的类别分布。")


def validate_inputs(payload: dict, public_model: nn.Module, *, b_seed: int, top_k: int = TOP_K) -> CandidateInputs:
    """核对发布包的字段、参数和 BN 缓冲区分区及查询配对尺寸。"""
    if type(top_k) is not int or top_k not in SUPPORTED_TOP_K:
        raise ValueError("仅支持 Top-10 与 Top-12 发布包。")
    if not isinstance(payload, dict) or payload.keys() != CandidateInputs.__dataclass_fields__.keys():
        raise ValueError("候选输入包的字段与协议不符。")
    inputs = CandidateInputs(**payload)
    if type(inputs.b_seed) is not int or inputs.b_seed != b_seed:
        raise ValueError("候选输入包的 B 种子与本次运行不符。")

    parameters = dict(public_model.named_parameters())
    buffers = dict(public_model.named_buffers())
    bn_buffers = {
        f"{name}.{key}"
        for name, module in public_model.named_modules()
        if isinstance(module, nn.BatchNorm2d)
        for key in ("running_mean", "running_var", "num_batches_tracked")
    }
    if bn_buffers != buffers.keys():
        raise ValueError("原生模型的缓冲区与协议允许的 BN 缓冲区不符。")
    if not isinstance(inputs.protected, tuple) or not all(isinstance(name, str) for name in inputs.protected):
        raise ValueError("保护集合必须是按作者排序的参数名元组。")
    protected = set(inputs.protected)
    if (len(inputs.protected) != top_k + 1 or len(protected) != top_k + 1
            or not HEAD <= protected <= parameters.keys() or inputs.protected[-1] != "last_linear.bias"):
        raise ValueError(f"保护集合必须覆盖作者 Top-{top_k} 及固定分类头 bias。")

    _validate_state("公共状态", inputs.public_state, public_model.state_dict())
    known = {name: value for name, value in parameters.items() if name not in protected}
    _validate_state("可见任务参数", inputs.task_parameters, known)
    _validate_state("任务 BN 缓冲区", inputs.task_buffers, buffers)
    _validate_query(inputs.images, inputs.probabilities)
    return inputs


def load_inputs(path: Path, public_model: nn.Module, *, b_seed: int = 42, top_k: int = TOP_K) -> CandidateInputs:
    """从发布文件加载候选输入，仅用公共模型核对状态结构。"""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    return validate_inputs(payload, public_model, b_seed=b_seed, top_k=top_k)
