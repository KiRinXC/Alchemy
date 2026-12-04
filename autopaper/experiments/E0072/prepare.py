"""在可信 CPU 端从已有 A 端点及原始缓存制备六个独立发布包。"""

from __future__ import annotations

import csv
import hashlib
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch

from autopaper.experiments.E0071.a import SOURCE_PATH
from autopaper.experiments.E0071.a_model import ROOT, TRAIN_PATH, load_train, make_model, normalize
from autopaper.experiments.E0071.release import load_release
from autopaper.experiments.E0072.inputs import (
    FORMAT, TOP10, VISIBILITIES, bundle_path, state_digest, validate_bundle, visible_template,
)

E0071 = Path(__file__).resolve().parent.parent / "E0071"
SCENARIO = "resnet18/c100"
NEW_WEIGHT = E0071 / "results/a/weights/last.pth"
INDICES = ROOT / "dataset/splits/c100/seed_42/ratio_0.01/b_indices.txt"
LEGACY = ROOT / f"dataset/queries/{SCENARIO}/a_seed_42/query_seed_42/ratio_0.01/probabilities.pth"
RANK = ROOT / f"results/exp/02_rank/{SCENARIO}/seed_42/rank.tsv"
PROTECTION = ROOT / f"results/exp/03_topk/{SCENARIO}/a_seed_42/b_seed_42/protection.tsv"


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024**2):
            digest.update(chunk)
    return digest.hexdigest()


def table(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def check_masks(state: dict) -> None:
    """从本地作者排名及实际保护记录交叉核对两种部分公开掩码。"""
    top = sorted(table(RANK), key=lambda row: int(row["author_rank"]))[:10]
    protected = [row for row in table(PROTECTION) if row["strategy"] == "freeze/joint" and row["k"] == "10"]
    if ([int(row["author_rank"]) for row in top] != list(range(1, 11))
            or len(protected) != 1
            or {row["tensor"] for row in top} | {"last_linear.bias"} != TOP10
            or set(protected[0]["protected_tensors"].split(";")) != TOP10
            or any(int(row["parameters"]) != state[row["tensor"]].numel() for row in top)
            or int(protected[0]["protected_parameters"]) != sum(state[name].numel() for name in TOP10)
            or int(protected[0]["protected_parameters"]) != 1_009_764):
        raise ValueError("作者排名、本地保护记录与 E0072 的 Top-10 掩码不一致。")
    convolutions = visible_template("bnfc").keys()
    top_visible = visible_template("top10").keys()
    if (len(convolutions) != 20 or len(top_visible & convolutions) != 11
            or len(top_visible - convolutions) != 100 or len(state.keys() - convolutions) != 102):
        raise ValueError("E0072 的卷积或 BN/FC 公开项数量不符。")


def checked_sources():
    """核验固定 A 端点、原始概率来源及两份缓存的图像顺序。"""
    old = torch.load(SOURCE_PATH, map_location="cpu", weights_only=True)
    new = torch.load(NEW_WEIGHT, map_location="cpu", weights_only=True)
    if (old["metadata"]["seed"] != 42 or old["epoch"] != 69 or old["selection"]["accuracy"] != 61.72
            or new["epoch"] != 100 or new["sha256"] != state_digest(new["state_dict"])):
        raise ValueError("E0072 的旧 A 或新 A 端点校验失败。")
    template = make_model().state_dict()
    for checkpoint in (old, new):
        state = checkpoint["state_dict"]
        if state.keys() != template.keys() or any(
            (value.shape, value.dtype) != (template[name].shape, template[name].dtype)
            or not torch.isfinite(value).all() for name, value in state.items()
        ):
            raise ValueError("A 端点状态与公开模型结构不符。")
    check_masks(template)

    legacy = torch.load(LEGACY, map_location="cpu", weights_only=True)
    released = load_release()
    expected_legacy = {"victim_sha256": file_digest(SOURCE_PATH), "indices_sha256": file_digest(INDICES),
                       "train_sha256": file_digest(TRAIN_PATH), "temperature": 1.0, "classes": 100}
    if any(legacy["metadata"].get(key) != value for key, value in expected_legacy.items()):
        raise ValueError("旧概率缓存的 A 权重、训练来源或固定索引不符。")
    indices = torch.tensor([int(line) for line in INDICES.read_text().splitlines()], dtype=torch.long)
    train_images, _ = load_train()
    if (indices.shape != (500,) or indices.unique().numel() != 500 or indices.min() < 0
            or indices.max() >= len(train_images) or not torch.equal(indices, legacy["indices"])):
        raise ValueError("旧查询缓存未按固定的 500 个训练索引排列。")
    raw_images = train_images.index_select(0, indices)
    images = normalize(raw_images)
    if (not torch.equal(images, legacy["images"]) or not torch.equal(images, released["images"])
            or released["metadata"]["raw_images_sha256"] != state_digest({"raw_images": raw_images})
            or released["metadata"]["teacher_sha256"] != new["sha256"]
            or any(not torch.equal(value, new["state_dict"][name]) for name, value in released["conv_weights"].items())):
        raise ValueError("两份缓存的图片顺序或新 A 来源不符。")
    return images, {"old": (old["state_dict"], legacy["probabilities"]),
                    "new": (new["state_dict"], released["probabilities"])}


def independent(tensor: torch.Tensor) -> torch.Tensor:
    """仅复制将公开的逻辑元素，剥离视图和原始储存。"""
    return tensor.detach().clone(memory_format=torch.contiguous_format)


def emit_bundle(teacher: str, visibility: str, state: dict, queries: dict, source_hashes: dict) -> None:
    """过滤并原子发布单个条件，核对序列化文件中的全部存储。"""
    visible = {name: independent(state[name]) for name in visible_template(visibility)}
    metadata = {"format": FORMAT, "teacher": teacher, "visibility": visibility, **source_hashes,
                "visible_sha256": state_digest(visible)}
    bundle = {"visible_state": visible, **{name: independent(value) for name, value in queries.items()},
              "metadata": metadata}
    path = bundle_path(teacher, visibility)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(bundle, temporary)
        saved = torch.load(temporary, weights_only=True, map_location="cpu")
        validate_bundle(saved, teacher, visibility)
        if (saved["metadata"] != metadata
                or any(not torch.equal(saved[name], value) for name, value in queries.items())
                or any(not torch.equal(value, state[name]) for name, value in saved["visible_state"].items())):
            raise ValueError("保存的 E0072 张量与原始来源不一致。")
        with ZipFile(temporary) as archive:
            storage_sizes = sorted(member.file_size for member in archive.infolist()
                                   if "/data/" in member.filename)
        expected_sizes = sorted(tensor.numel() * tensor.element_size()
                                for tensor in [*queries.values(), *visible.values()])
        if storage_sizes != expected_sizes:
            raise ValueError("保存的 E0072 文件含白名单之外的张量存储。")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    elements = sum(tensor.numel() for tensor in visible.values())
    print(f"{path.name} 公开 {len(visible)} 个状态张量、{elements:,} 个状态元素。", flush=True)


def main() -> None:
    torch.set_num_threads(2)
    images, sources = checked_sources()
    images_sha256 = state_digest({"images": images})
    for teacher, (state, probabilities) in sources.items():
        queries = {"images": images, "probabilities": probabilities}
        source_hashes = {"teacher_sha256": state_digest(state), "images_sha256": images_sha256,
                         "probabilities_sha256": state_digest({"probabilities": probabilities})}
        for visibility in VISIBILITIES:
            emit_bundle(teacher, visibility, state, queries, source_hashes)


if __name__ == "__main__":
    main()
