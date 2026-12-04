"""叠加门控仿射初值和已知残差块中心核修正。"""

from torch import Tensor

from autopaper.experiments.E0049.method import combine_gate
from autopaper.experiments.E0051.method import CENTER, WEIGHT, combine_fit
from autopaper.src.inputs import CandidateInputs


def combine_stack(inputs: CandidateInputs) -> tuple[dict[str, Tensor], dict]:
    """保留 C_gate 的状态，只替换 C_fit 的卷积中心核。"""
    gate, _ = combine_gate(inputs)
    fit, _ = combine_fit(inputs)
    center = fit[WEIGHT][CENTER]
    correction = center.double() - gate[WEIGHT][CENTER].double()
    combined = gate[WEIGHT].clone()
    combined[CENTER].copy_(center)
    return gate | {WEIGHT: combined}, {
        "background": "E0049.combine_gate",
        "center_source": "E0051.combine_fit",
        "modified_state": f"{WEIGHT}[:,:,1,1]",
        "center_correction_norm": float(correction.norm()),
    }


CONSTRUCTORS = {"C_stack": combine_stack}
