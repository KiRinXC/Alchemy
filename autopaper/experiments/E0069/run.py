"""从 E0067 的已保存冷初态启动全查询 Mixup 与强增强对照。"""

import argparse
import fcntl
import math
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parents[2]))

import torch

from autopaper.experiments.E0067.run import HISTORICAL_COMMIT, historical_digest
from autopaper.src.combination_training import (
    AUTOPAPER, CACHE, BudgetExhausted, exp03, seed_training, state_digest, validate_state,
)
from autopaper.src.full_query_training import GROUPS, train_group
from autopaper.src.inputs import DATASET, MODEL, QUERY_COUNT, TOP_K, load_inputs
from autopaper.src.query_study import SEEDS
from config import load_config
from models.build import build_model

AUGMENTED_GROUPS = tuple(name for name in GROUPS if name != "baseline")


def load_initial(b_seed, device):
    """用实际发布包和原基线权重摘要核对同种子冷初态。"""
    torch.set_num_threads(2)
    config = load_config(seed=b_seed, b_ratio="0.01")
    seed_training(config)
    model = build_model(MODEL, DATASET, config)
    bundle = AUTOPAPER / "inputs" / f"top{TOP_K}_b_seed_{b_seed}.pth"
    inputs = load_inputs(bundle, model, b_seed=b_seed)
    source = HERE.parent / "E0067" / "results" / f"b_seed_{b_seed}" / "baseline/weights/initial.pth"
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    initial, provenance = checkpoint["state_dict"], checkpoint["provenance"]
    signature = provenance["signature"]
    validate_state(initial, model.state_dict())
    digest = state_digest(initial)
    if (checkpoint["initial_sha256"] != digest or checkpoint["state_sha256"] != digest
            or signature["b_seed"] != b_seed or signature["historical_commit"] != HISTORICAL_COMMIT
            or signature["device"] != device.type or not provenance["construction"]["historical_matches"]
            or provenance["query_rows"] != QUERY_COUNT
            or provenance["readout"]["rows"] != QUERY_COUNT
            or provenance["readout"]["lambda"] != 100.0
            or provenance["readout"]["clipped_probability_entries"] != 0
            or signature["inputs_sha256"] != exp03.base.digest(bundle)
            or signature["starting_state_sha256"] != historical_digest(inputs.initial_state())
            or signature["query_sha256"] != historical_digest({
                "images": inputs.images, "probabilities": inputs.probabilities,
            })):
        raise ValueError(f"E0067 冷初值或对应发布包未通过校验：{source}")
    return model, config, inputs, initial, provenance


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b-seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--group", action="append", choices=AUGMENTED_GROUPS,
                        help="可重复指定增强组，缺省运行全部四组")
    parser.add_argument("--max-seconds", type=float, default=1200)
    args = parser.parse_args()
    if not math.isfinite(args.max_seconds) or args.max_seconds <= 0:
        parser.error("墙钟额度必须是有限正数。")

    def check_time():
        if time.monotonic() - started >= args.max_seconds:
            raise BudgetExhausted("达到本次墙钟额度。")

    groups = tuple(dict.fromkeys(args.group)) if args.group else AUGMENTED_GROUPS
    device = torch.device("cuda")
    output = HERE / "results" / f"b_seed_{args.b_seed}"
    try:
        CACHE.mkdir(parents=True, exist_ok=True)
        with (CACHE / "E0001.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            check_time()
            model, config, inputs, initial, provenance = load_initial(args.b_seed, device)
            for recipe in groups:
                print(f"E0069 B seed {args.b_seed}，{recipe}。", flush=True)
                train_group(output / recipe, model, config, inputs, initial, provenance,
                            recipe, device, check_time)
    except (BlockingIOError, BudgetExhausted, KeyboardInterrupt) as error:
        print(f"运行中断。{error}", file=sys.stderr, flush=True)
        return 2
    finally:
        print(f"run_elapsed_seconds={time.monotonic() - started:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
