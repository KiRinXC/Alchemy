"""按发布条件构建 E0072 的学生并校验固定步数的端点。"""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from autopaper.experiments.E0071 import b as reference
from autopaper.experiments.E0071 import b_model as reference_model
from autopaper.experiments.E0071.b_model import SignedBN, SignedResNet, convolution_weights, set_activation
from autopaper.src.combination_training import exp03, state_digest, validate_state
from config import load_config

HERE = Path(__file__).resolve().parent
TEACHERS = ("old", "new")
VISIBILITIES = ("blackbox", "top10", "bnfc")
SEEDS = (42, 1, 2)
GROUPS = ("joint_mse", "joint_ce", "strong")
STEPS = {"joint_mse": (800,), "joint_ce": (800,), "strong": (800, 1000)}
ARCHITECTURES = {group: reference_model.ARCHITECTURES["strong" if group == "strong" else "joint"]
                 for group in GROUPS}


def build_student(group, seed, visible):
    """先覆盖合法可见状态，再按各 BN 的可见性设定双符号仿射。"""
    if group not in GROUPS:
        raise ValueError(f"未知训练组：{group}")
    model = exp03.build_public(reference_model.SETTINGS, load_config(seed=seed))
    public = model.state_dict()
    if not visible.keys() <= public.keys():
        raise ValueError("发布包包含模型未定义的状态。")
    validate_state(visible, {name: public[name] for name in visible})

    alignments = {}
    if group == "strong":
        for name, weight in convolution_weights(model).items():
            rows = weight.detach().flatten(1)
            alignments[name] = (F.cosine_similarity(rows, visible[name].flatten(1), dim=1).clamp(-1, 1)
                                if name in visible else rows.new_ones(rows.size(0)))
    model.load_state_dict(public | visible, strict=True)

    if group == "strong":
        published_norms = {id(module) for name, module in model.named_modules()
                           if isinstance(module, nn.BatchNorm2d) and name + ".weight" in visible}

        def make_norm(norm, conv):
            alignment = alignments[conv]
            if id(norm) in published_norms:
                alignment = torch.ones_like(alignment)
            return SignedBN(norm, alignment)

        model = SignedResNet(model, make_norm)
    return model.eval()


def reused_endpoint(teacher, visibility, group):
    return (teacher, visibility) == ("new", "bnfc") and group in ("joint_mse", "strong")


def endpoint_path(teacher, visibility, seed, group, step):
    """定位固定端点；新 A 的 BN+FC 保护组复用 E0071 已完成权重。"""
    if (teacher not in TEACHERS or visibility not in VISIBILITIES or seed not in SEEDS
            or group not in STEPS or step not in STEPS[group]):
        raise ValueError("B 端点条件或步数无效。")
    filename = "frozen.pth" if group == "strong" and step == 800 else "last.pth"
    if reused_endpoint(teacher, visibility, group):
        old_group = "joint" if group == "joint_mse" else "strong"
        return reference.HERE / "results" / f"b_seed_{seed}" / old_group / "weights" / filename
    return HERE / "results" / teacher / visibility / f"b_seed_{seed}" / group / "weights" / filename


def signature_for(teacher, visibility, group, config, images, probabilities, metadata, batches, model):
    return {
        "format_version": 1,
        "teacher": teacher,
        "visibility": visibility,
        "teacher_sha256": metadata["teacher_sha256"],
        "images_sha256": metadata["images_sha256"],
        "probabilities_sha256": metadata["probabilities_sha256"],
        "visible_sha256": metadata["visible_sha256"],
        "query_sha256": state_digest({"images": images, "probabilities": probabilities}),
        "initial_state_sha256": state_digest(model.state_dict()),
        "batch_order_sha256": state_digest({str(step): batch for step, batch in enumerate(batches, 1)}),
        "group": group,
        "architecture": ARCHITECTURES[group],
        "b_seed": config.seed,
        "deterministic": config.deterministic,
        "split_seed": 42,
        "fit_count": 400,
        "holdout_count": 100,
        "batch_size": reference.BATCH_SIZE,
        "loss": "soft_cross_entropy_t1" if group == "joint_ce" else "raw_centered_logp_mse",
        "runner_sha256": exp03.base.digest(HERE / "b.py"),
        "architecture_sha256": exp03.base.digest(HERE / "b_model.py"),
        "reference_runner_sha256": exp03.base.digest(reference.HERE / "b.py"),
        "reference_architecture_sha256": exp03.base.digest(reference.HERE / "b_model.py"),
    }


def conv_snapshot(model):
    return {name: tensor.detach().cpu().clone() for name, tensor in convolution_weights(model).items()}


def check_convolutions(saved, initial, frozen=None):
    """逐位检查冻结卷积，确认解冻后每个卷积均更新。"""
    displacement = reference.convolution_displacement(saved["state_dict"], initial)
    if saved["step"] == 800 and displacement["bitwise_equal_count"] != 20:
        raise ValueError("冻结端点的 20 个卷积未逐位保留初值。")
    if saved["step"] == 1000:
        if frozen is None:
            raise ValueError("验证解冻端点需要冻结端点。")
        displacement = reference.convolution_displacement(saved["state_dict"], frozen)
        if displacement["bitwise_equal_count"]:
            raise ValueError("解冻阶段存在未更新的卷积。")
    return displacement


def load_endpoint(teacher, visibility, seed, group, step):
    """在 CPU 核对发布、初值、批序、权重摘要和端点，返回评估模型。"""
    from autopaper.experiments.E0072.inputs import load_bundle

    path = endpoint_path(teacher, visibility, seed, group, step)
    bundle = load_bundle(teacher, visibility)
    visible = bundle["visible_state"]
    images, probabilities, metadata = (bundle[key] for key in ("images", "probabilities", "metadata"))
    config = load_config(seed=seed, b_ratio="0.01")
    fit, _ = reference.split_indices()
    batches = reference.batches_for(config, fit)[:STEPS[group][-1]]

    if reused_endpoint(teacher, visibility, group):
        legacy = reference.load_release()
        query = {"images": images, "probabilities": probabilities}
        if (metadata["teacher_sha256"] != legacy["metadata"]["teacher_sha256"]
                or state_digest(visible) != state_digest(legacy["conv_weights"])
                or state_digest(query) != state_digest({name: legacy[name] for name in query})):
            raise ValueError("E0072 当前发布张量与 E0071 复用端点的训练输入不同。")
        old_group = "joint" if group == "joint_mse" else "strong"
        model = reference_model.build_student(old_group, seed, legacy["conv_weights"])
        signature = reference.signature_for(old_group, config, legacy, batches, model.state_dict())
    else:
        model = build_student(group, seed, visible)
        signature = signature_for(teacher, visibility, group, config, images,
                                  probabilities, metadata, batches, model)

    saved = reference.read_saved(path, signature, model)
    if saved["step"] != step or saved["history"][-1]["step"] != step:
        raise ValueError("B 权重缺少要求的固定步曲线。")
    if group == "strong":
        initial = conv_snapshot(model)
        frozen = None
        if step == 1000:
            frozen_path = endpoint_path(teacher, visibility, seed, group, 800)
            frozen_saved = reference.read_saved(frozen_path, signature, model)
            if frozen_saved["step"] != 800:
                raise ValueError("双符号冻结端点未达到 800 步。")
            check_convolutions(frozen_saved, initial)
            frozen = {name: frozen_saved["state_dict"][name] for name in initial}
        check_convolutions(saved, initial, frozen)
    model.load_state_dict(saved["state_dict"], strict=True)
    set_activation(model, step)
    return model, saved
