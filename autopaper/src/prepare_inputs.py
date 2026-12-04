"""在可信制备侧复用 Exp03 读取函数，过滤并发布候选输入。"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

AUTOPAPER = Path(__file__).resolve().parents[1]
ROOT = AUTOPAPER.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(AUTOPAPER / ".local/cache/matplotlib"))

import torch

from autopaper.src.inputs import DATASET, MODEL, SUPPORTED_TOP_K, TOP_K, load_inputs, validate_inputs
from config import load_config
from models.weights import WEIGHTS

exp03 = importlib.import_module("exp.03_topk.train")
SCENARIO = Path(MODEL) / DATASET
A_SEED = 42
QUERY_SEED = 42
QUERY_RATIO = "0.01"
ADDED_CONVOLUTIONS = {"layer3.0.conv2.weight", "layer4.0.conv1.weight"}


def verify_saved_public(public, settings: dict, b_config) -> None:
    """核对既有初始权重等于 Exp03 使用独立分类头重建的公共状态。"""
    path = (ROOT / "weights/exp/03_topk" / SCENARIO / f"a_seed_{A_SEED}"
            / f"b_seed_{b_config.seed}" / "public_init.pth")
    if b_config.seed != 42 and not path.exists():
        return
    saved = torch.load(path, map_location="cpu", weights_only=True)
    expected = {
        "model": MODEL,
        "dataset": DATASET,
        "b_seed": b_config.seed,
        "head_seed": exp03.head_seed(settings, b_config),
        "pretrained_sha256": WEIGHTS[MODEL].sha256,
    }
    if any(saved.get(key) != value for key, value in expected.items()):
        raise ValueError("已有 B 公共初始化的来源或独立分类头种子不符。")
    state = saved["state_dict"]
    reference = public.state_dict()
    if state.keys() != reference.keys() or any(not torch.equal(state[name], tensor) for name, tensor in reference.items()):
        raise ValueError("已有 B 公共初始化与 Exp03 重建的状态不一致。")


def prepare(b_seed: int, *, top_k: int = TOP_K) -> dict:
    """复核固定输入来源，只从完整 A 复制允许发布的独立张量。"""
    if type(top_k) is not int or top_k not in SUPPORTED_TOP_K:
        raise ValueError("仅支持制备 Top-10 与 Top-12。")
    settings = exp03.read_settings(ROOT / "exp/03_topk/config.toml")
    if (settings["a_seed"], settings["query_seed"], settings["victim"]) != (
        A_SEED, QUERY_SEED, {"epoch": 69, "test_accuracy": 61.72}
    ):
        raise ValueError("Exp03 中 A 或查询种子已偏离本轮固定场景。")
    torch.set_num_threads(settings["cpu_threads"])
    b_config = load_config(seed=b_seed, b_ratio=QUERY_RATIO)
    public = exp03.build_public(settings, b_config)
    verify_saved_public(public, settings, b_config)
    victim, victim_path = exp03.load_victim(settings, load_config(seed=A_SEED))

    rank_path = ROOT / "results/exp/02_rank" / SCENARIO / f"seed_{A_SEED}" / "rank.tsv"
    rank = exp03.load_rank(rank_path, public)
    protected = tuple(rank[:top_k]) + ("last_linear.bias",)
    if set(protected) != exp03.protected_names(public, rank, top_k):
        raise ValueError("发布保护集合与 Exp03 作者排名规则不一致。")

    indices_path = (ROOT / "dataset/splits" / DATASET / f"seed_{QUERY_SEED}"
                    / f"ratio_{QUERY_RATIO}" / "b_indices.txt")
    queries_path = (ROOT / "dataset/queries" / SCENARIO / f"a_seed_{A_SEED}" / f"query_seed_{QUERY_SEED}"
                    / f"ratio_{QUERY_RATIO}" / "probabilities.pth")
    indices = exp03.read_indices(indices_path, b_config.b_ratio)
    queries = exp03.load_queries(queries_path, indices, indices_path, victim, victim_path, settings)
    payload = {
        "b_seed": b_seed,
        "protected": protected,
        "public_state": {name: value.clone() for name, value in public.state_dict().items()},
        "task_parameters": {name: value.detach().clone() for name, value in victim.named_parameters()
                            if name not in protected},
        "task_buffers": {name: value.detach().clone() for name, value in victim.named_buffers()},
        "images": queries["images"].clone(),
        "probabilities": queries["probabilities"].clone(),
    }
    inputs = validate_inputs(payload, public, b_seed=b_seed, top_k=top_k)
    if top_k == 10:
        expected_top12 = tuple(rank[:TOP_K]) + ("last_linear.bias",)
        if set(expected_top12) - set(inputs.protected) != ADDED_CONVOLUTIONS:
            raise ValueError("Top-10 的新增可见参数与预期不符。")
        previous_path = AUTOPAPER / f"inputs/top12_b_seed_{b_seed}.pth"
        if previous_path.is_file():
            previous = load_inputs(previous_path, public, b_seed=b_seed)
            if (previous.protected != expected_top12
                    or inputs.task_parameters.keys() - previous.task_parameters.keys() != ADDED_CONVOLUTIONS):
                raise ValueError("Top-10 的新增可见参数与预期不符。")
            for current, baseline in (
                (inputs.public_state, previous.public_state),
                (inputs.task_parameters, previous.task_parameters),
                (inputs.task_buffers, previous.task_buffers),
                ({"images": inputs.images, "probabilities": inputs.probabilities},
                 {"images": previous.images, "probabilities": previous.probabilities}),
            ):
                if any(not torch.equal(current[name], value) for name, value in baseline.items()):
                    raise ValueError("Top-10 的共享张量与同种子 Top-12 发布包不一致。")
        convolutions = {f"{name}.weight" for name, module in public.named_modules()
                        if isinstance(module, torch.nn.Conv2d)}
        visible = convolutions & inputs.task_parameters.keys()
        unknown = convolutions & set(inputs.protected)
        if (len(visible), len(unknown)) != (11, 9) or visible | unknown != convolutions:
            raise ValueError("Top-10 须有 11 个可见卷积及 9 个未知卷积。")
        print("新增可见卷积：" + "、".join(
            f"{name}（{inputs.task_parameters[name].numel()} 个标量）"
            for name in sorted(ADDED_CONVOLUTIONS)))
        print(f"11 个可见卷积共 {sum(inputs.task_parameters[n].numel() for n in visible)} 个标量，"
              f"9 个未知卷积共 {sum(inputs.public_state[n].numel() for n in unknown)} 个标量。")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b-seed", type=int, default=42, help="B 独立初始化种子，查询与 A 固定")
    parser.add_argument("--top-k", type=int, choices=SUPPORTED_TOP_K, default=TOP_K)
    parser.add_argument("--output", type=Path, help="autopaper 内的发布文件路径")
    args = parser.parse_args()
    output = args.output or AUTOPAPER / "inputs" / f"top{args.top_k}_b_seed_{args.b_seed}.pth"
    output = output.resolve()
    if AUTOPAPER not in output.parents:
        parser.error("发布文件必须位于 autopaper 内。")

    if args.top_k == 10 and output in {
        (AUTOPAPER / "inputs" / f"top12_b_seed_{seed}.pth").resolve() for seed in (42, 1, 2, args.b_seed)
    }:
        parser.error("Top-10 发布地址不能使用 Top-12 发布文件。")

    payload = prepare(args.b_seed, top_k=args.top_k)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(payload, temporary)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"发布 {output.relative_to(AUTOPAPER)}，保护 {len(payload['protected'])} 项，"
          f"含 {len(payload['task_parameters'])} 项可见任务参数与 {len(payload['task_buffers'])} 项 BN 缓冲区。")


if __name__ == "__main__":
    main()
