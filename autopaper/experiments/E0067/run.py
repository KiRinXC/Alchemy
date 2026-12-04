"""在历史三段构造上用全部 500 张查询图拟合分类头并进行 Joint 训练。"""

import argparse
import fcntl
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from copy import deepcopy

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parents[2]))

import torch

from autopaper.experiments.E0067.method import Displacements, RadialPath, fit_path, paired_bridge, split_indices
from autopaper.src.combination_training import (
    AUTOPAPER, CACHE, ROOT, BudgetExhausted, exp03, seed_training, state_digest, validate_state,
)
from autopaper.src.inputs import DATASET, HEAD, MODEL, QUERY_COUNT, TOP_K, load_inputs
from autopaper.src.query_metrics import solve_fc_ridge
from autopaper.src.query_study import SEEDS
from config import load_config
from models.build import build_model

HISTORICAL_COMMIT = "fd1b733371a72c425b92f549af6cab94ca77cdf8"
HISTORICAL_DIR = "autopaper/experiments/E0018"
CONSTRUCTION_SEED = 42
RIDGE_LAMBDA = 100.0
RIDGE_FLOOR = torch.finfo(torch.float64).tiny


def historical_record(path):
    """只读历史提交中的小型汇总。"""
    data = subprocess.check_output(["git", "show", f"{HISTORICAL_COMMIT}:{path}"], cwd=ROOT)
    return json.loads(data)


def historical_digest(state):
    """保留 E0018 的原始字节哈希格式。"""
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def construct(template, inputs, fit, held, device, reference, check_time):
    model = deepcopy(template)
    model.load_state_dict(inputs.initial_state(), strict=True)
    model.to(device)
    stages = {}
    for name, action, key, count, steps in (
        ("paired_bridge", lambda: paired_bridge(model, template, inputs, fit, check_time),
         "relative_solver_step", 11, 0),
        ("predictive", lambda: fit_path(model, inputs, fit, held, Displacements, check_time),
         "coefficients", 29, 20),
        ("affine_path", lambda: fit_path(model, inputs, fit, held, RadialPath, check_time),
         "coefficients", 20, 20),
    ):
        check_time()
        diagnostic = action()
        if (len(diagnostic[key]), diagnostic["construction_images"], diagnostic["supervised_steps"]) != (
            count, 400, steps
        ):
            raise ValueError(f"{name} 的构造模块数、拟合行数或步数不符。")
        state = {key: tensor.detach().cpu() for key, tensor in model.state_dict().items()}
        observed = historical_digest(state)
        expected = reference["stages"][name]["state_sha256"]
        stages[name] = {**diagnostic, "state_sha256": observed, "historical_state_sha256": expected,
                        "historical_matches": observed == expected}
        print(f"{name} {observed} 历史一致={observed == expected}", flush=True)
        if observed != expected:
            norms = reference["stages"][name]["norms"]
            differences = sorted(
                ((abs(float(tensor.double().norm()) - norms[key]), key) for key, tensor in state.items()),
                reverse=True,
            )
            print(f"{name} 历史张量范数最大绝对差及键名 {differences[:5]}", file=sys.stderr, flush=True)

    validate_state(state, template.state_dict())
    if len(state) != 122 or any(not torch.equal(state[name], inputs.public_state[name]) for name in HEAD):
        raise ValueError("原生 122 张量或历史随机分类头校验失败。")
    if any(not torch.equal(state[name], tensor) for name, tensor in inputs.task_buffers.items()):
        raise ValueError("构造改变了发布 BN 缓冲区。")
    if any(module._forward_hooks or module._forward_pre_hooks for module in model.modules()):
        raise ValueError("构造后仍存在临时前向钩子。")
    if not all(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError("构造后的原生参数必须全部可训练。")
    return model, state, stages


@torch.no_grad()
def fit_readout(model, inputs, device, check_time):
    """按原始查询顺序拟合 λ=100 的中心化对数概率读出。"""
    model.eval()
    probabilities = inputs.probabilities.to(device)
    p64 = probabilities.double()
    if (not torch.isfinite(p64).all() or not (p64 > 0).all() or
            not torch.equal(p64.clamp_min(RIDGE_FLOOR), p64)):
        raise ValueError("岭回归要求严格正的概率，且概率下界不得改变输入。")

    features = []
    for batch in inputs.images.split(64):
        check_time()
        features.append(model.avgpool(model.features(batch.to(device))).flatten(1))
    pooled = torch.cat(features)
    if pooled.shape != (QUERY_COUNT, 512):
        raise ValueError("读出必须使用全部 500 行原生 512 维池化特征。")
    weight, bias = solve_fc_ridge(pooled, probabilities, lam=RIDGE_LAMBDA, eps=RIDGE_FLOOR)
    model.last_linear.weight.copy_(weight)
    model.last_linear.bias.copy_(bias)
    logits = torch.nn.functional.linear(pooled, weight, bias).double()
    logp = p64.log()
    residual = (logits - logits.mean(1, keepdim=True)) - (logp - logp.mean(1, keepdim=True))
    return {
        "lambda": RIDGE_LAMBDA, "lambda_source": "E0063 shared holdout selection",
        "rows": QUERY_COUNT, "feature_width": 512, "bias_penalty": 1e-6,
        "target": "row_centered_raw_log_probability", "clipped_probability_entries": 0,
        "min_probability": float(p64.min()), "fit_mse": float(residual.square().mean()),
    }


def prepare_initial(output, b_seed, device, check_time):
    torch.set_num_threads(2)
    config = load_config(seed=b_seed, b_ratio="0.01")
    seed_training(config)
    template = build_model(MODEL, DATASET, config)
    bundle = AUTOPAPER / "inputs" / f"top{TOP_K}_b_seed_{b_seed}.pth"
    inputs = load_inputs(bundle, template, b_seed=b_seed)
    fit, held = split_indices(inputs, CONSTRUCTION_SEED)
    reference_path = f"{HISTORICAL_DIR}/construction/b_seed_{b_seed}/{device.type}/H/summary.json"
    reference = historical_record(reference_path)
    endpoint_path = f"{HISTORICAL_DIR}/results/b_seed_{b_seed}/H/sgd/summary.json"
    endpoint = historical_record(endpoint_path)
    if (endpoint["status"], endpoint["epochs_completed"], endpoint["optimizer_steps"]) != ("complete", 100, 800):
        raise ValueError("历史训练对照不是完整的 100 轮及 800 步。")
    if device.type == "cuda" and endpoint["data_schedule"]["construction_state_sha256"] != reference["state_sha256"]:
        raise ValueError("历史训练端点与构造记录的初值不符。")

    signature = {
        "historical_commit": HISTORICAL_COMMIT, "historical_construction": reference_path,
        "historical_endpoint": endpoint_path, "historical_final_accuracy": endpoint["final_accuracy"],
        "historical_augmentation_draws_sha256": endpoint["data_schedule"]["reference_draws_sha256"],
        "b_seed": b_seed, "inputs_sha256": exp03.base.digest(bundle),
        "query_sha256": historical_digest({"images": inputs.images, "probabilities": inputs.probabilities}),
        "starting_state_sha256": historical_digest(inputs.initial_state()),
        "partition_sha256": historical_digest({"fit": fit, "held": held}),
        "source_sha256": {name: exp03.base.digest(HERE / name) for name in ("method.py", "run.py")},
        "device": device.type, "torch_version": str(torch.__version__), "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if device.type == "cuda" else None,
        "cpu_threads": torch.get_num_threads(), "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }
    for name in ("inputs_sha256", "query_sha256", "starting_state_sha256", "partition_sha256"):
        if signature[name] != reference[name]:
            raise ValueError(f"历史构造输入校验失败：{name}。")
    if (len(fit), len(held), len(inputs.images)) != (400, 100, QUERY_COUNT):
        raise ValueError("构造必须复用 400/100 的历史划分。")

    path = output / "weights/initial.pth"
    if device.type == "cuda" and path.is_file():
        initial = torch.load(path, map_location="cpu", weights_only=True)
        state, provenance = initial["state_dict"], initial["provenance"]
        validate_state(state, template.state_dict())
        if (state_digest(state) != initial["initial_sha256"] or provenance["signature"] != signature or
                not provenance["construction"]["historical_matches"]):
            raise ValueError(f"保存初值的指纹、输入或历史构造不符：{path}")
        return template, config, inputs, state, provenance

    model, original, stages = construct(template, inputs, fit, held, device, reference, check_time)
    if not all(stage["historical_matches"] for stage in stages.values()):
        raise ValueError(
            f"三段未全部复现历史指纹。当前 torch={signature['torch_version']}、CUDA={signature['cuda_version']}、"
            f"cuDNN={signature['cudnn_version']}。历史 torch={reference['torch_version']}、"
            f"CUDA={reference['cuda_version']}、cuDNN={reference['cudnn_version']}。"
        )
    readout = fit_readout(model, inputs, device, check_time)
    state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    validate_state(state, template.state_dict())
    if any(not torch.equal(state[name], original[name]) for name in state.keys() - HEAD):
        raise ValueError("岭回归改变了分类头之外的历史构造状态。")
    initial_sha256 = state_digest(state)
    provenance = {
        "signature": signature, "query_rows": QUERY_COUNT,
        "construction": {
            "seed": CONSTRUCTION_SEED, "partition_seed": CONSTRUCTION_SEED + 289,
            "fit_rows": len(fit), "diagnostic_rows": len(held), "stages": stages,
            "tensors": len(original), "state_sha256": stages["affine_path"]["state_sha256"],
            "historical_matches": True,
        },
        "readout": readout,
    }
    json.dumps(provenance, allow_nan=False)
    if device.type == "cuda":
        path.parent.mkdir(parents=True, exist_ok=True)
        exp03.base.save_checkpoint(path, {"state_dict": state, "initial_sha256": initial_sha256,
                                         "state_sha256": initial_sha256, "provenance": provenance})
    print(f"500 行岭回归完成，拟合 MSE={readout['fit_mse']:.6f}，初值 {initial_sha256}。", flush=True)
    return template, config, inputs, state, provenance


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b-seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--max-seconds", type=float, default=320)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--construct-only", action="store_true", help="在 CUDA 上保存初值后退出")
    mode.add_argument("--verify-cpu", action="store_true", help="核对 seed 42 的 CPU 历史初值且不保存产物")
    args = parser.parse_args()
    if not math.isfinite(args.max_seconds) or args.max_seconds <= 0:
        parser.error("墙钟额度必须是有限正数。")
    if args.verify_cpu and args.b_seed != 42:
        parser.error("只有 seed 42 存在历史 CPU 指纹。")

    def check_time():
        if time.monotonic() - started >= args.max_seconds:
            raise BudgetExhausted("达到本次墙钟额度。")

    output = HERE / "results" / f"b_seed_{args.b_seed}" / "baseline"
    device = torch.device("cpu" if args.verify_cpu else "cuda")
    try:
        if args.verify_cpu:
            prepare_initial(output, args.b_seed, device, check_time)
        else:
            CACHE.mkdir(parents=True, exist_ok=True)
            with (CACHE / "E0001.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                model, config, inputs, initial, provenance = prepare_initial(output, args.b_seed, device, check_time)
                if not args.construct_only:
                    from autopaper.src.full_query_training import train_group

                    train_group(output, model, config, inputs, initial, provenance, "baseline", device, check_time)
    except (BlockingIOError, BudgetExhausted, KeyboardInterrupt) as error:
        print(f"运行中断。{error}", file=sys.stderr, flush=True)
        return 2
    finally:
        print(f"run_elapsed_seconds={time.monotonic() - started:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
