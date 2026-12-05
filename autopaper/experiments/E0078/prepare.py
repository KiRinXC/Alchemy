"""在制备端核对两位教师与授权权重，将已有回答转换成单个类别编号。"""

import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

import tomli
import torch

from autopaper.experiments.E0071.report import save_json
from autopaper.experiments.E0072 import inputs as old_release
from autopaper.experiments.E0072.prepare import check_masks, file_digest
from autopaper.experiments.E0074 import inputs as ablation_release
from autopaper.experiments.E0074.prepare import load_teacher
from autopaper.experiments.E0074.train_a import source_path
from autopaper.experiments.E0078 import inputs
from autopaper.src.query_study import split_indices


def historical_paths(teacher):
    if teacher == "E0":
        return "old", old_release, HERE.parent / "E0073/results"
    if teacher == "E6":
        return "E6", ablation_release, HERE.parent / "E0074/results"
    raise ValueError(f"未知教师 {teacher}")


def emit(condition, bundle):
    """重新载入发布包，检查实际序列化的二进制存储。"""
    path = inputs.bundle_path(condition)
    path.parent.mkdir(parents=True, exist_ok=True)
    inputs.validate_bundle(bundle, condition)
    if path.exists():
        if inputs.load_bundle(condition)["metadata"] != bundle["metadata"]:
            raise ValueError(f"{condition} 当次制备与已有发布不符")
    else:
        with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
        try:
            torch.save(bundle, temporary)
            copy = torch.load(temporary, map_location="cpu", weights_only=True)
            inputs.validate_bundle(copy, condition)
            if copy["metadata"] != bundle["metadata"]:
                raise ValueError("重新载入后摘要发生变化")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    with ZipFile(path) as archive:
        sizes = sorted(member.file_size for member in archive.infolist() if "/data/" in member.filename)
    tensors = list(bundle["visible_state"].values()) + [v for v in bundle.values() if isinstance(v, torch.Tensor)]
    if sizes != sorted(t.element_size() * t.numel() for t in tensors):
        raise ValueError("序列化的文件中有额外存储")
    return file_digest(path)


def main():
    torch.set_num_threads(2)
    with (HERE / "config.toml").open("rb") as stream:
        cfg = tomli.load(stream)
    fit, held = split_indices()
    split_sha = inputs.state_digest({"fit": fit, "held": held})
    last_sources = json.loads((HERE.parent / "E0077/results/official_manifest.json").read_text())["query_sources"]
    idx_path = ROOT / last_sources["training_indices"]
    if (file_digest(idx_path) != last_sources["training_indices_sha256"]
            or split_sha != last_sources["partition_sha256"]):
        raise ValueError("500 张图的身份或原划分不一致")
    release_rows, answers = {}, {}
    images_sha = None
    for teacher, spec in cfg["teachers"].items():
        model, digest = load_teacher(teacher)
        if digest != spec["state_sha256"]:
            raise ValueError(f"{teacher} 与锁定教师不符")
        state = model.state_dict()
        if teacher == "E0":
            check_masks(state)
        alias, loader, source_dir = historical_paths(teacher)
        source_manifest = json.loads((source_dir / "official_manifest.json").read_text())
        source_report = json.loads((source_dir / "official_report.json").read_text())
        row = next(r for r in source_report["results"] if r["name"] == f"a/{alias}/normal")
        if (row["state_sha256"] != digest or row["correct"] != spec["existing_official_correct"]
                or row["total"] != 10000 or source_manifest["query_partition_sha256"] != split_sha):
            raise ValueError(f"{teacher} 历史成绩或划分不符")
        for condition, (owner, visibility) in inputs.CONDITIONS.items():
            if owner != teacher:
                continue
            old = loader.load_bundle(alias, visibility)
            meta, visible = old["metadata"], old["visible_state"]
            ref = source_manifest["bundles"][f"{alias}/{visibility}"]
            original_path = loader.bundle_path(alias, visibility)
            if (meta["teacher_sha256"] != digest or any(meta[k] != ref[k] for k in meta)
                    or file_digest(original_path) != ref["file_sha256"]
                    or any(not torch.equal(tensor, state[name]) for name, tensor in visible.items())
                    or (visibility != "blackbox" and ref["protected_parameters"] != spec["hidden_parameters"])):
                raise ValueError(f"{condition} 发布状态与教师或历史遮罩不同")
            ids = old["probabilities"].argmax(1)
            if images_sha is not None and meta["images_sha256"] != images_sha:
                raise ValueError("四份输入的图片或排列不同")
            images_sha = meta["images_sha256"]
            if teacher in answers and not torch.equal(answers[teacher], ids):
                raise ValueError("同一教师两种可见性的回答不同")
            answers[teacher] = ids
            hard_meta = {"format": inputs.FORMAT, "condition": condition, "teacher": teacher,
                         "visibility": visibility, "teacher_sha256": digest, "images_sha256": images_sha,
                         "labels_sha256": inputs.state_digest({"teacher_class_ids": ids}),
                         "visible_sha256": meta["visible_sha256"], "split_sha256": split_sha}
            hard = {"images": old["images"].clone(), "teacher_class_ids": ids.clone(),
                    "fit_positions": fit.clone(), "holdout_positions": held.clone(),
                    "visible_state": {key: tensor.clone() for key, tensor in visible.items()}, "metadata": hard_meta}
            release_rows[condition] = {
                **hard_meta, "hard_bundle": str(inputs.bundle_path(condition).relative_to(ROOT)),
                "hard_bundle_sha256": emit(condition, hard),
                "source_soft_bundle": str(original_path.relative_to(ROOT)), "source_file_sha256": ref["file_sha256"],
                "source_probability_sha256": meta["probabilities_sha256"],
                "source_checkpoint": str(source_path(teacher).relative_to(ROOT)),
                "a_correct": row["correct"], "a_total": row["total"], "protected_parameters": ref["protected_parameters"],
                "all_native_parameters": ref["all_native_parameters"], "visible_tensor_count": len(visible),
            }
    different = answers["E0"].ne(answers["E6"])
    result = {"experiment": "E0078", "sources": release_rows, "training_indices": str(idx_path.relative_to(ROOT)),
              "training_indices_sha256": file_digest(idx_path), "query_partition_sha256": split_sha,
              "teacher_disagreements": {"total": int(different.sum()), "fit": int(different[fit].sum()),
                                        "holdout": int(different[held].sum())}}
    save_json(HERE / "results/release_sources.json", result)
    print(f"四份硬包制备完成。500 张图中两位教师有 {int(different.sum())} 张回答不同。", flush=True)


if __name__ == "__main__":
    main()
