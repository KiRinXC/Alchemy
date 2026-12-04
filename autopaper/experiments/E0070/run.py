"""按作者 Top-10 过滤发布包构造初值并训练六个全量查询组。"""

import argparse
import fcntl
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parents[2]))

import torch

from autopaper.experiments.E0067 import method as historical_method
from autopaper.experiments.E0067 import run as historical_run
from autopaper.experiments.E0070.construction import RELEASED, construct, stage_sites, validate_constructed
from autopaper.src.combination_training import (
    AUTOPAPER, CACHE, ROOT, BudgetExhausted, exp03, seed_training, state_digest, validate_state,
)
from autopaper.src.full_query_training import GROUPS, base_schedule, snapshot, train_group
from autopaper.src.inputs import DATASET, HEAD, MODEL, QUERY_COUNT, load_inputs
from autopaper.src.query_study import SEEDS
from config import load_config

TOP_K = 10
RECIPES = (*GROUPS, "legacy_t4")
INITIAL_ROLES = ("baseline", "legacy_t4")


def same_state(observed, reference):
    """按参照键逐张量比较来源。"""
    return all(torch.equal(observed[name], tensor) for name, tensor in reference.items())


def source_signature(bundle, template, inputs, config, fit, held, device):
    """核对 Top-10 包与作者排序、归档查询和 Top-12 扰动的配对关系。"""
    seed = config.seed
    rank_file = ROOT / "results/exp/02_rank" / MODEL / DATASET / "seed_42/rank.tsv"
    rank = exp03.load_rank(rank_file, template)
    if (inputs.protected != (*rank[:TOP_K], "last_linear.bias")
            or tuple(rank[TOP_K:12]) != RELEASED):
        raise ValueError("Top-10 保护集合或 Top-12 释放顺序与作者排序不符。")
    stage_sites(template, inputs)

    reference_path = f"{historical_run.HISTORICAL_DIR}/construction/b_seed_{seed}/cuda/H/summary.json"
    endpoint_path = f"{historical_run.HISTORICAL_DIR}/results/b_seed_{seed}/H/sgd/summary.json"
    reference = historical_run.historical_record(reference_path)
    endpoint = historical_run.historical_record(endpoint_path)
    query = {"images": inputs.images, "probabilities": inputs.probabilities}
    query_hash = historical_run.historical_digest(query)
    partition_hash = historical_run.historical_digest({"fit": fit, "held": held})
    views_hash = endpoint["data_schedule"]["reference_draws_sha256"]
    if ((endpoint["status"], endpoint["epochs_completed"], endpoint["optimizer_steps"], endpoint["temperature"])
            != ("complete", 100, 800, 4.0)
            or query_hash != reference["query_sha256"] or partition_hash != reference["partition_sha256"]
            or (len(fit), len(held), len(inputs.images)) != (400, 100, QUERY_COUNT)
            or endpoint["data_schedule"]["construction_state_sha256"] != reference["state_sha256"]):
        raise ValueError("历史查询、400/100 构造划分或完整训练日程不符。")

    paired_bundle = AUTOPAPER / "inputs" / f"top12_b_seed_{seed}.pth"
    paired_hash = exp03.base.digest(paired_bundle)
    if paired_hash != reference["inputs_sha256"]:
        raise ValueError("同种子 Top-12 发布包与历史记录不符。")
    paired = load_inputs(paired_bundle, template, b_seed=seed)
    if (paired.protected != (*rank[:12], "last_linear.bias")
            or not same_state(inputs.public_state, template.state_dict())
            or not same_state(inputs.public_state, paired.public_state)
            or not same_state(inputs.task_parameters, paired.task_parameters)
            or not same_state(inputs.task_buffers, paired.task_buffers)):
        raise ValueError("两套保护设置的公共初值或共享可见状态不符。")

    batches, _, views = base_schedule(config, views_hash)
    batch_order = state_digest({str(step): batch for step, batch in enumerate(batches)})
    paired_summary_path = HERE.parent / "E0067" / "results" / f"b_seed_{seed}" / "baseline/summary.json"
    paired_summary = json.loads(paired_summary_path.read_text())
    if (paired_summary["query_sha256"] != state_digest(query)
            or paired_summary["batch_order_sha256"] != batch_order
            or paired_summary["historical_augmentation_draws_sha256"] != views
            or paired_summary["optimizer_steps"] != 800):
        raise ValueError("Top-10 与同种子 Top-12 的查询、批序或裁剪翻转扰动不符。")

    return {
        "top_k": TOP_K, "protected": inputs.protected, "released": RELEASED, "b_seed": seed,
        "inputs_sha256": exp03.base.digest(bundle), "rank_sha256": exp03.base.digest(rank_file),
        "paired_inputs_sha256": paired_hash, "query_sha256": query_hash, "partition_sha256": partition_hash,
        "historical_commit": historical_run.HISTORICAL_COMMIT, "historical_construction": reference_path,
        "historical_endpoint": endpoint_path, "historical_augmentation_draws_sha256": views,
        "batch_order_sha256": batch_order, "starting_state_sha256": historical_run.historical_digest(inputs.initial_state()),
        "source_sha256": {
            str(path.relative_to(AUTOPAPER)): exp03.base.digest(path) for path in
            (HERE / "run.py", HERE / "construction.py", Path(historical_method.__file__), Path(historical_run.__file__))
        },
        "device": device.type, "torch_version": str(torch.__version__), "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if device.type == "cuda" else None,
        "cpu_threads": torch.get_num_threads(), "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }


def validate_initial_pair(initials, signature, template, inputs):
    """同时核验两类初值的状态摘要、读出和相同骨干。"""
    baseline, legacy = (initials[role] for role in INITIAL_ROLES)
    for role, initial in initials.items():
        state, provenance = initial["state_dict"], initial["provenance"]
        validate_state(state, template.state_dict())
        digest = state_digest(state)
        if (initial["state_sha256"] != digest or initial["initial_sha256"] != digest
                or provenance["signature"] != signature or provenance["initial_role"] != role
                or provenance["query_rows"] != QUERY_COUNT):
            raise ValueError(f"{role} 初值状态、来源或查询覆盖不符。")
    construction = legacy["provenance"]["construction"]
    readout = baseline["provenance"]["readout"]
    validate_constructed(legacy["state_dict"], template, inputs)
    if (baseline["provenance"]["construction"] != construction
            or construction["state_sha256"] != legacy["state_sha256"]
            or construction["stages"]["affine_path"]["state_sha256"] != legacy["state_sha256"]
            or legacy["provenance"]["readout"] is not None
            or (readout["rows"], readout["lambda"], readout["clipped_probability_entries"]) != (500, 100.0, 0)
            or not math.isfinite(readout["fit_mse"])):
        raise ValueError("历史随机头或全量岭回归的构造记录不符。")
    if not same_state(baseline["state_dict"], {name: value for name, value in legacy["state_dict"].items()
                                               if name not in HEAD}):
        raise ValueError("两类初值在分类头外的 120 项张量必须相同。")


def prepare_initial(output, b_seed, device, check_time):
    """同一三段骨干生成独立随机头和全量岭回归头两份初值。"""
    torch.set_num_threads(2)
    config = load_config(seed=b_seed, b_ratio="0.01")
    seed_training(config)
    settings = exp03.read_settings(ROOT / "exp/03_topk/config.toml")
    if (settings["model"], settings["dataset"], settings["a_seed"], settings["query_seed"], settings["victim"]) != (
        MODEL, DATASET, 42, 42, {"epoch": 69, "test_accuracy": 61.72}
    ):
        raise ValueError("Exp03 的固定模型、教师或查询设置不符。")
    template = exp03.build_public(settings, config)
    bundle = AUTOPAPER / "inputs" / f"top{TOP_K}_b_seed_{b_seed}.pth"
    inputs = load_inputs(bundle, template, b_seed=b_seed, top_k=TOP_K)
    fit, held = historical_method.split_indices(inputs, historical_run.CONSTRUCTION_SEED)
    signature = source_signature(bundle, template, inputs, config, fit, held, device)
    paths = {role: output / role / "weights/initial.pth" for role in INITIAL_ROLES}
    existing = {role: torch.load(path, map_location="cpu", weights_only=True)
                for role, path in paths.items() if path.is_file()}
    if len(existing) == len(paths):
        validate_initial_pair(existing, signature, template, inputs)
        return template, config, inputs, existing

    model, original, stages = construct(template, inputs, fit, held, device, check_time)
    readout = historical_run.fit_readout(model, inputs, device, check_time)
    ridge = snapshot(model.state_dict())
    construction = {
        "seed": historical_run.CONSTRUCTION_SEED, "partition_seed": 331,
        "fit_rows": len(fit), "diagnostic_rows": len(held), "tensors": len(original),
        "stages": stages, "state_sha256": stages["affine_path"]["state_sha256"],
    }
    initials = {}
    for role, state, details in (("baseline", ridge, readout), ("legacy_t4", original, None)):
        digest = state_digest(state)
        provenance = {"signature": signature, "query_rows": QUERY_COUNT, "construction": construction,
                      "readout": details, "initial_role": role}
        json.dumps(provenance, allow_nan=False)
        initials[role] = {"state_dict": state, "initial_sha256": digest,
                          "state_sha256": digest, "provenance": provenance}
    validate_initial_pair(initials, signature, template, inputs)
    if existing:
        validate_initial_pair(initials | existing, signature, template, inputs)
    for role, path in paths.items():
        if role not in existing:
            path.parent.mkdir(parents=True, exist_ok=True)
            exp03.base.save_checkpoint(path, initials[role])
    print(f"两类 Top-10 初值已锁定。全量岭回归拟合 MSE={readout['fit_mse']:.6f}。", flush=True)
    return template, config, inputs, initials


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b-seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--group", action="append", choices=RECIPES)
    parser.add_argument("--construct-only", action="store_true")
    parser.add_argument("--max-seconds", type=float, default=1200)
    args = parser.parse_args()
    if not math.isfinite(args.max_seconds) or args.max_seconds <= 0:
        parser.error("墙钟额度必须是有限正数。")
    if args.construct_only and args.group:
        parser.error("仅构造模式不能指定训练组。")

    def check_time():
        if time.monotonic() - started >= args.max_seconds:
            raise BudgetExhausted("达到本次墙钟额度。")

    groups = tuple(dict.fromkeys(args.group)) if args.group else RECIPES
    device = torch.device("cuda")
    output = HERE / "results" / f"b_seed_{args.b_seed}"
    try:
        CACHE.mkdir(parents=True, exist_ok=True)
        with (CACHE / "E0001.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            check_time()
            model, config, inputs, initials = prepare_initial(output, args.b_seed, device, check_time)
            if not args.construct_only:
                for recipe in groups:
                    print(f"E0070 Top-10，B seed {args.b_seed}，{recipe}。", flush=True)
                    initial = initials["legacy_t4" if recipe == "legacy_t4" else "baseline"]
                    train_group(output / recipe, model, config, inputs, initial["state_dict"],
                                initial["provenance"], recipe, device, check_time)
    except (BlockingIOError, BudgetExhausted, KeyboardInterrupt) as error:
        print(f"运行中断。{error}", file=sys.stderr, flush=True)
        return 2
    finally:
        print(f"run_elapsed_seconds={time.monotonic() - started:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
