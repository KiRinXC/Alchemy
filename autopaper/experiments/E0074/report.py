"""统一评测七个 A 的原生、剥离和训练集探针结果及其 B。"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(HERE.parents[2]))

from torch import nn

from autopaper.experiments.E0073.report import Evaluation, read_decision, run
from autopaper.experiments.E0074 import inputs, prepare


class LinearProbe(nn.Module):
    """使用已锁定的 E0071 口径双精度线性头读取当前批的剥离特征。"""

    def __init__(self, backbone, saved):
        super().__init__()
        self.backbone = backbone
        for key in ("mean", "scale", "weight", "bias"):
            self.register_buffer(key, saved["state_dict"][key])

    def forward(self, inputs):
        pooled, _ = self.backbone(inputs)
        return ((pooled.double() - self.mean) / self.scale) @ self.weight + self.bias


class StrippedHead(nn.Module):
    """只取保留 A 原分类头的剥离路径输出。"""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, inputs):
        return self.backbone(inputs)[1]


def load_a(teacher, kind):
    if kind == "normal":
        return prepare.load_teacher(teacher)[0]
    _, stripped, probe = prepare.load_evaluation(teacher)
    if kind == "strip":
        return StrippedHead(stripped)
    if kind == "probe":
        return LinearProbe(stripped, probe)
    raise ValueError(f"未知 A 诊断端点：{kind}")


def spec():
    decision = read_decision()
    conditions = tuple((teacher, visibility) for teacher in inputs.TEACHERS for visibility in inputs.VISIBILITIES)
    return Evaluation(HERE, conditions, (decision["step"],), tuple(decision["methods"]), ("normal", "strip", "probe"),
                      prepare.load_teacher, load_a, inputs.load_bundle, inputs.bundle_path, inputs.visible_template,
                      decision)


if __name__ == "__main__":
    raise SystemExit(run(spec))
