"""只读取本条件的硬类别、图片、固定划分和获准公开的张量。"""

from pathlib import Path

import torch

from autopaper.experiments.E0072.inputs import state_digest, visible_template
from autopaper.src.query_study import split_indices


HERE = Path(__file__).resolve().parent
CONDITIONS = {"T-BB": ("E0", "blackbox"), "T-PUB": ("E0", "top10"),
              "O-BB": ("E6", "blackbox"), "O-PUB": ("E6", "bnfc")}
FORMAT = "E0078_hard_top1_v1"


def bundle_path(condition):
    if condition not in CONDITIONS:
        raise ValueError(f"未知发布条件 {condition}")
    return HERE / "release" / f"{condition}.pth"


def validate_bundle(bundle, condition):
    """检查白名单、划分、存储与摘要，确保硬包只携带许可数据。"""
    teacher, visibility = CONDITIONS[condition]
    keys = {"images", "teacher_class_ids", "fit_positions", "holdout_positions", "visible_state", "metadata"}
    if type(bundle) is not dict or bundle.keys() != keys:
        raise ValueError("硬标签发布字段不符")
    visible = bundle["visible_state"]
    template = visible_template(visibility)
    if type(visible) is not dict or visible.keys() != template.keys():
        raise ValueError("权重范围与原始保护条件不符")
    specs = {k: (t.shape, t.dtype) for k, t in template.items()}
    specs.update(images=((500, 3, 32, 32), torch.float32), teacher_class_ids=((500,), torch.int64),
                 fit_positions=((400,), torch.int64), holdout_positions=((100,), torch.int64))
    tensors = {**visible, **{k: bundle[k] for k in keys - {"metadata", "visible_state"}}}
    pointers = set()
    for k, t in tensors.items():
        if (type(t) is not torch.Tensor or t.device.type != "cpu" or t.layout != torch.strided
                or (t.shape, t.dtype) != specs[k] or not t.is_contiguous() or t.requires_grad
                or t.storage_offset() or not torch.isfinite(t).all()):
            raise ValueError(f"发布张量无效 {k}")
        storage = t.untyped_storage()
        if storage.data_ptr() in pointers or storage.nbytes() != t.element_size() * t.numel():
            raise ValueError(f"发布张量含多余存储 {k}")
        pointers.add(storage.data_ptr())
    ids = bundle["teacher_class_ids"]
    fit, held = split_indices()
    if not (torch.equal(bundle["fit_positions"], fit) and torch.equal(bundle["holdout_positions"], held)
            and bool(((0 <= ids) & (ids < 100)).all())):
        raise ValueError("硬标签或划分无效")
    meta = bundle["metadata"]
    expected = {"format": FORMAT, "condition": condition, "teacher": teacher, "visibility": visibility,
                "images_sha256": state_digest({"images": bundle["images"]}),
                "labels_sha256": state_digest({"teacher_class_ids": ids}), "visible_sha256": state_digest(visible),
                "split_sha256": state_digest({"fit": fit, "held": held})}
    if (type(meta) is not dict or meta.keys() != expected.keys() | {"teacher_sha256"}
            or any(meta[k] != v for k, v in expected.items())
            or type(meta["teacher_sha256"]) is not str or len(meta["teacher_sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in meta["teacher_sha256"])):
        raise ValueError("硬包身份或摘要不一致")


def load_bundle(condition):
    bundle = torch.load(bundle_path(condition), weights_only=True, map_location="cpu")
    validate_bundle(bundle, condition)
    return bundle
