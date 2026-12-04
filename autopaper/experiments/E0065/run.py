"""使用固定查询划分和冻结 BN 逐段构造 B 的卷积及线性读出。"""

import argparse
import csv
import fcntl
import math
import sys
import time
from functools import partial
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

import numpy as np
import torch
from torch import nn

from autopaper.experiments.E0065.generators import KernelBridge, SpectrumPrior, reference_fields
from autopaper.experiments.E0065.search import CMA
from autopaper.src.combination_training import CACHE, exp03, seed_training, state_digest
from autopaper.src.query_study import (
    EPS, FIT_COUNT, RIDGE_GRID, SEEDS, convolution_names, prepare_inputs, split_indices,
)
from randomness import torch_generator

STAGES = (
    ((1, 0, "bn1"), (1, 0, "bn2"), (1, 1, "bn1"), (1, 1, "bn2"), (2, 0, "downsample.1")),
    ((2, 0, "bn1"), (2, 0, "bn2"), (2, 1, "bn1"), (2, 1, "bn2"), (3, 0, "downsample.1")),
    ((3, 0, "bn1"), (3, 0, "bn2"), (3, 1, "bn1"), (3, 1, "bn2"), (4, 0, "downsample.1")),
    ((4, 0, "bn1"), (4, 0, "bn2"), (4, 1, "bn1"), (4, 1, "bn2")),
)
SITES = tuple(tuple(f"layer{stage}.{block}.{name}" for stage, block, name in sites) for sites in STAGES)
BENCHMARK = HERE / "results"
POPULATION = 8
GENERATIONS = 6
METRIC_FIELDS = ("mean_mse", "var_mse")
ROOT = HERE.parents[2]


def pooled(model, output):
    return model.avgpool(output).flatten(1)


class Readout:
    """同一解算式与正则网格，同时求四份含截距的岭回归。"""

    def __init__(self, probabilities):
        self.probabilities = probabilities
        logp = probabilities.double().clamp_min(EPS).log()
        self.target = logp - logp.mean(1, keepdim=True)
        self.regularizers = torch.tensor(RIDGE_GRID, device=logp.device, dtype=logp.dtype)

    def calculate(self, model, features):
        fit, val = features[:FIT_COUNT], features[FIT_COUNT:]
        design = torch.cat((fit.double(), fit.new_ones((len(fit), 1)).double()), dim=1)
        systems = (design.T @ design).expand(len(RIDGE_GRID), -1, -1).clone()
        diagonal = systems.diagonal(dim1=-2, dim2=-1)
        diagonal[:, :-1].add_(self.regularizers[:, None])
        diagonal[:, -1].add_(1e-6)
        rhs = (design.T @ self.target[:FIT_COUNT]).expand(len(RIDGE_GRID), -1, -1).contiguous()
        factor, _ = torch.linalg.cholesky_ex(systems)
        intermediate = torch.linalg.solve_triangular(factor, rhs, upper=False)
        coefficients = torch.linalg.solve_triangular(factor.mT, intermediate, upper=True)
        coefficients = coefficients.to(features.dtype)
        logits = val @ coefficients[:, :-1] + coefficients[:, -1, None, :]
        centered = logits - logits.mean(-1, keepdim=True)
        mse = (centered - self.target[FIT_COUNT:].to(centered)).square().mean(dim=(1, 2))
        matches = logits.argmax(-1) == self.probabilities[FIT_COUNT:].argmax(-1)
        agreement = matches.float().mean(dim=1) * 100
        fit_logits = fit @ coefficients[:, :-1] + coefficients[:, -1, None, :]
        fit_centered = fit_logits - fit_logits.mean(-1, keepdim=True)
        fit_mse = (fit_centered - self.target[:FIT_COUNT].to(fit_centered)).square().mean(dim=(1, 2))
        stats = torch.stack((mse, agreement, fit_mse), dim=1).tolist()
        if not all(math.isfinite(value) for row in stats for value in row):
            raise FloatingPointError("岭读出的诊断包含非有限值。")
        best = min(range(len(stats)), key=lambda index: stats[index][0])
        model.last_linear.weight.copy_(coefficients[best, :-1].T)
        model.last_linear.bias.copy_(coefficients[best, -1])
        grid = [
            {"lambda": lam, "mse": error, "agreement_pct": rate, "fit_mse": train_error}
            for lam, (error, rate, train_error) in zip(RIDGE_GRID, stats)
        ]
        return {**grid[best], "grid": grid}


def cpu_state(model):
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


def snapshot(model, sites):
    return {name: model.get_submodule(name).weight.clone() for name in sites}


def restore(model, weights):
    for name, weight in weights.items():
        model.get_submodule(name).weight.copy_(weight)


def assert_frozen(model, locked):
    assert not torch.is_grad_enabled()
    assert all(not param.requires_grad and param.grad is None for param in model.parameters())
    assert all(not module.training for module in model.modules())
    state = model.state_dict()
    assert all(torch.equal(state[name], value) for name, value in locked.items())


def record_bn(moments, name, bn, args):
    values = args[0][:FIT_COUNT]
    variance, mean = torch.var_mean(values, dim=(0, 2, 3), correction=0)
    moments[name] = torch.stack(((mean - bn.running_mean).square().mean(),
                                 (variance - bn.running_var).square().mean()))


def layers_after(model, x, start):
    for index in range(start, 5):
        x = getattr(model, f"layer{index}")(x)
    return x


def prefix_for(model, images, stage):
    x = model.maxpool(model.relu(model.bn1(model.conv1(images))))
    for index in range(1, stage):
        x = getattr(model, f"layer{index}")(x)
    return x


class Stage:
    """评价固定前缀下的局部矩，最后一段同时评价岭读出。"""

    def __init__(self, model, images, readout, stage, sites, generator):
        self.model = model
        self.readout = readout
        self.stage = stage
        self.sites = sites
        self.generator = generator
        self.prefix = prefix_for(model, images, stage)
        self.base = snapshot(model, sites)

    def evaluate(self, gene):
        restore(self.model, self.base)
        moments = {}
        gen_hooks = []
        if gene is not None:
            values = torch.as_tensor(gene, dtype=self.prefix.dtype, device=self.prefix.device)
            gen_hooks = self.generator.install(self.model, self.sites, values.reshape(len(self.sites), -1))
        bn_hooks = [
            self.model.get_submodule(name).register_forward_pre_hook(partial(record_bn, moments, name))
            for name in SITES[self.stage - 1]
        ]
        try:
            x = self.prefix if self.stage == 4 else self.prefix[:FIT_COUNT]
            output = getattr(self.model, f"layer{self.stage}")(x)
            if self.stage < 4:
                getattr(self.model, f"layer{self.stage + 1}")[0].downsample(output)
        finally:
            for handle in gen_hooks + bn_hooks:
                handle.remove()
        measurements = torch.stack([moments[name] for name in SITES[self.stage - 1]]).tolist()
        components = {
            name: dict(zip(METRIC_FIELDS, measures))
            for name, measures in zip(SITES[self.stage - 1], measurements)
        }
        weights = [2 if self.stage == 1 and name.endswith("downsample.1") else 1 for name in components]
        bn_loss = sum(weight * sum(measures) for weight, measures in zip(weights, measurements)) / sum(weights)
        probe = self.readout.calculate(self.model, pooled(self.model, output)) if self.stage == 4 else None
        score = bn_loss + (probe["mse"] if probe is not None else 0)
        if not math.isfinite(score):
            raise FloatingPointError(f"S{self.stage} 适应度为非有限值。")
        diagnostics = {}
        if gene is not None:
            keys = ("effective_ridge", "relative_ridge_correction") if isinstance(
                self.generator, KernelBridge
            ) else ("min_variance_gain", "max_variance_gain", "pre_alignment_variance_norm",
                    "running_variance_norm", "max_aligned_variance_error",
                    "aligned_channels_atol_1e-6_rtol_1e-3", "output_channels")
            values = torch.stack([self.generator.diagnostics[name] for name in self.sites]).tolist()
            diagnostics = {name: dict(zip(keys, value)) for name, value in zip(self.sites, values)}
        return {"fitness": score, "bn_loss": bn_loss, "components": components,
                "holdout": probe, "generator_diagnostics": diagnostics}

    def diagnostics(self, result):
        if result["holdout"] is None:
            feats = pooled(self.model, layers_after(self.model, self.prefix, self.stage))
            result["holdout"] = self.readout.calculate(self.model, feats)
        return result


def row_for(stage, generation, role, result, gene):
    row = {
        "stage": stage, "generation": generation, "role": role, "fitness": result["fitness"],
        "bn_loss": result["bn_loss"], "holdout_mse": result["holdout"]["mse"],
        "teacher_agreement_pct": result["holdout"]["agreement_pct"], "lambda": result["holdout"]["lambda"],
        "fit_mse": result["holdout"]["fit_mse"], "gene": None if gene is None else gene.tolist(),
    }
    for name, values in result["components"].items():
        row.update({f"{name}.{key}": value for key, value in values.items()})
    return row


def report(name, stage, label, result):
    components = " ".join(
        f"{layer}=({values['mean_mse']:.6g},{values['var_mse']:.6g})"
        for layer, values in result["components"].items()
    )
    probe = result["holdout"]
    print(f"{name} S{stage} {label} fitness={result['fitness']:.8g} "
          f"holdout_mse={probe['mse']:.8g} agreement={probe['agreement_pct']:.3f}% {components}", flush=True)


def write_history(path, history):
    fields = list(dict.fromkeys(key for row in history for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(history)


def realized_parameters(generator, sites, gene):
    if gene is None:
        return {}
    output = {}
    for name, raw in zip(sites, gene.reshape(len(sites), -1)):
        values = np.tanh(raw)
        if isinstance(generator, KernelBridge):
            temperature, width, ridge, step = values
            output[name] = {
                "temperature": float(np.exp(2 * temperature)), "kernel_width": float(np.exp(2 * width)),
                "ridge_relative": float(0.15 * np.exp(3 * ridge)), "step": float(1 / (1 + np.exp(-2 * step))),
                "fit_patches": FIT_COUNT,
            }
        else:
            g, h, factors = np.split(values, 3)
            output[name] = {"output_gain_coordinates": g.tolist(), "input_gain_coordinates": h.tolist(),
                            "rank_coordinates": factors.tolist()}
    return output


def run_stage(group, stage, model, images, readout, generator, sites, seed, population, generations, check_time):
    check_time()
    probe = Stage(model, images, readout, stage, sites, generator)
    dimensions = len(sites) * generator.width
    cma = CMA(dimensions, population, seed)
    best_gene = None
    baseline = probe.diagnostics(probe.evaluate(None))
    best = baseline
    winner = snapshot(model, sites)
    report(group, stage, "baseline", baseline)
    rows = [row_for(stage, 0, "baseline", baseline, None)]
    zero = np.zeros(dimensions)
    center = probe.diagnostics(probe.evaluate(zero))
    rows.append(row_for(stage, 0, "center", center, zero))
    if center["fitness"] < best["fitness"]:
        best, best_gene, winner = center, zero, snapshot(model, sites)
    rows.append(row_for(stage, 0, "incumbent", best, best_gene))
    report(group, stage, "generation=0 incumbent", best)

    for generation in range(1, generations + 1):
        samples = cma.ask()
        scores = []
        generation_best = None
        for gene in samples:
            check_time()
            result = probe.evaluate(gene)
            scores.append(result["fitness"])
            if generation_best is None or result["fitness"] < generation_best["fitness"]:
                generation_best, generation_gene = result, gene
                generation_weights = snapshot(model, sites)
        cma.tell(samples, scores)
        restore(model, generation_weights)
        probe.diagnostics(generation_best)
        rows.append(row_for(stage, generation, "generation_best", generation_best, generation_gene))
        if generation_best["fitness"] < best["fitness"]:
            best, best_gene, winner = generation_best, generation_gene, generation_weights
        rows.append(row_for(stage, generation, "incumbent", best, best_gene))
        report(group, stage, f"generation={generation} incumbent", best)

    restore(model, winner)
    features = pooled(model, layers_after(model, probe.prefix, stage))
    readout.calculate(model, features)
    report(group, stage, "end", best)
    return rows, {
        "stage": stage, "local_bn": list(SITES[stage - 1]), "sites": list(sites),
        "mutation_evaluations": population * generations, "explicit_evaluations": 2,
        "baseline": baseline, "center": center, "winner": best,
        "winning_gene": None if best_gene is None else best_gene.tolist(),
        "parameters": realized_parameters(generator, sites, best_gene),
    }


def save_checkpoint(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    exp03.base.save_checkpoint(path, payload)


def finish(path, signature, model, stages, history, head, prior):
    state = cpu_state(model)
    final = {
        "signature": signature, "state_dict": state, "state_sha256": state_digest(state),
        "stages": stages, "history": history, "head": head, "prior": prior,
    }
    save_checkpoint(path / "weights/initial.pth", final)
    write_results(path, final)
    return final


def write_results(path, result):
    write_history(path / "history.csv", result["history"])
    exp03.base.save_json(path / "summary.json", {
        "status": "complete", "state_sha256": result["state_sha256"], "head": result["head"],
        "stages": result["stages"], "prior": result["prior"],
        "source": result["signature"].get("source"),
    })


def load_completed(path, signature, model, locked):
    weight_path = path / "weights/initial.pth"
    if not weight_path.is_file():
        return None
    result = torch.load(weight_path, map_location="cpu", weights_only=True)
    if result["signature"] != signature or state_digest(result["state_dict"]) != result["state_sha256"]:
        raise ValueError(f"已完成权重的签名或摘要不符：{weight_path}")
    model.load_state_dict(result["state_dict"])
    assert_frozen(model, locked)
    write_results(path, result)
    return result


def evaluate_model(model, images, readout):
    return readout.calculate(model, pooled(model, model.features(images)))


def run_group(name, path, signature, model, initial, locked, images, readout,
              generator, sites, seed, population, generations, check_time, prior):
    saved = load_completed(path, signature, model, locked)
    if saved is not None:
        return saved
    model.load_state_dict(initial)
    stages, history = [], []
    progress = path / "weights/progress.pth"
    if progress.is_file():
        saved = torch.load(progress, map_location="cpu", weights_only=True)
        if saved["signature"] != signature:
            raise ValueError(f"阶段检查点签名不符：{progress}")
        model.load_state_dict(saved["state_dict"])
        stages, history = saved["stages"], saved["history"]
        if [entry["stage"] for entry in stages] != list(range(1, len(stages) + 1)) or len(stages) > 4:
            raise ValueError(f"阶段检查点记录不完整：{progress}")
        print(f"{name} 从 S{len(stages) + 1} 恢复。", flush=True)
    assert_frozen(model, locked)
    stage_locked = dict(locked)
    for stage, stage_sites in enumerate(sites, 1):
        if stage > len(stages):
            rows, summary = run_stage(name, stage, model, images, readout, generator, stage_sites,
                                      [seed, 6500, 1 if name == "g1" else 2, stage],
                                      population, generations, check_time)
            assert_frozen(model, stage_locked)
            stages.append(summary)
            history.extend(rows)
            save_checkpoint(progress, {"signature": signature, "stages": stages, "history": history,
                                       "state_dict": cpu_state(model)})
            write_history(path / "history.csv", history)
        stage_locked.update({f"{site}.weight": value for site, value in snapshot(model, stage_sites).items()})

    head = evaluate_model(model, images, readout)
    assert_frozen(model, stage_locked)
    final = finish(path, signature, model, stages, history, head, prior)
    progress.unlink(missing_ok=True)
    return final


@torch.no_grad()
def run(seed, population, generations, check_time):
    config, model, inputs = prepare_inputs(seed)
    seen, unknown = convolution_names(model, inputs)
    unknown = {name.removesuffix(".weight") for name in unknown}
    sites = tuple(tuple(name for name in sorted(unknown) if name.startswith(f"layer{stage}."))
                  for stage in range(1, 5))
    if tuple(map(len, sites)) != (4, 4, 2, 1) or unknown != set().union(*sites):
        raise ValueError("未知卷积的分段与协议不符。")
    bn = {name: module for name, module in model.named_modules() if isinstance(module, nn.BatchNorm2d)}
    bn_params = {f"{name}.{key}" for name in bn for key in ("weight", "bias")}
    if len(bn) != 20 or inputs.task_parameters.keys() != bn_params | seen or len(inputs.task_buffers) != 60:
        raise ValueError("发布包应包含九个已知卷积和二十个完整 BN。")
    initial = inputs.initial_state()
    fit, val = split_indices()
    ordered = torch.cat((fit, val))
    query = {"images": inputs.images[ordered], "probabilities": inputs.probabilities[ordered]}
    signature = {
        "b_seed": seed, "population": population, "generations": generations,
        "fit_indices": fit.tolist(), "holdout_indices": val.tolist(),
        "query_sha256": state_digest(query), "initial_sha256": state_digest(initial),
        "code": {str(path.relative_to(ROOT)): exp03.base.digest(path) for path in (
            Path(__file__), HERE / "generators.py", HERE / "search.py",
            ROOT / "autopaper/src/query_study.py",
        )},
    }
    seed_training(config)
    device = torch.device("cuda")
    model.requires_grad_(False).eval().to(device, memory_format=torch.channels_last)
    images = query["images"].to(device, memory_format=torch.channels_last)
    probabilities = query["probabilities"].to(device)
    locked = {name: initial[name].to(device) for name in inputs.task_parameters.keys() | inputs.task_buffers.keys()}
    readout = Readout(probabilities)
    root = BENCHMARK / f"b_seed_{seed}"

    check_time()
    baseline_path = root / "baseline"
    baseline_signature = signature | {"group": "baseline"}
    baseline = load_completed(baseline_path, baseline_signature, model, locked)
    if baseline is None:
        model.load_state_dict(initial)
        baseline_head = evaluate_model(model, images, readout)
        assert_frozen(model, locked)
        baseline = finish(baseline_path, baseline_signature, model, [],
                          [{"role": "unmutated", "holdout_mse": baseline_head["mse"],
                            "teacher_agreement_pct": baseline_head["agreement_pct"],
                            "lambda": baseline_head["lambda"]}], baseline_head, {})
    print(f"b_seed={seed} unmutated_holdout_mse={baseline['head']['mse']:.8g}", flush=True)

    check_time()
    model.load_state_dict(inputs.public_state)
    fields = reference_fields(model, images[:FIT_COUNT], sorted(unknown))
    g1 = KernelBridge(fields, probabilities[:FIT_COUNT])
    g2 = SpectrumPrior(initial, inputs.public_state, sorted(seen), sorted(unknown), torch_generator(config), device)
    priors = {
        "g1": {"public_reference_images": FIT_COUNT, "patches_per_layer": FIT_COUNT,
               "semantic_mixture": 0.6, "kernel_distance_scale": float(g1.kernel_scale)},
        "g2": {"relative_scale_median": float(g2.scale), "unit_spectrum": g2.spectrum.tolist(),
               "visible_convolutions": sorted(seen)},
    }
    results = {}
    for name, generator in (("g1", g1), ("g2", g2)):
        results[name] = run_group(name, root / name, signature | {"group": name}, model, initial, locked,
                                  images, readout, generator, sites, seed, population, generations, check_time,
                                  priors[name])
    best = min(results, key=lambda key: results[key]["head"]["mse"])
    chosen = results[best]
    model.load_state_dict(chosen["state_dict"])
    assert_frozen(model, locked)
    winner_signature = signature | {"group": "winner", "source": best}
    saved = load_completed(root / "winner", winner_signature, model, locked)
    if saved is None:
        finish(root / "winner", winner_signature, model, chosen["stages"], chosen["history"], chosen["head"],
               chosen["prior"] | {"unmutated_head": baseline["head"],
                                  "generator_heads": {key: value["head"] for key, value in results.items()}})
    elif saved["state_sha256"] != chosen["state_sha256"]:
        raise ValueError("胜者权重与所选生成器不符。")
    print(f"b_seed={seed} winner={best} holdout_mse={chosen['head']['mse']:.8g} "
          f"agreement={chosen['head']['agreement_pct']:.3f}%", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b-seed", required=True, type=int, choices=SEEDS)
    parser.add_argument("--max-seconds", type=float, default=9193)
    args = parser.parse_args()
    if not math.isfinite(args.max_seconds) or args.max_seconds <= 0:
        parser.error("墙钟预算须为有限正数。")
    start = time.monotonic()

    def check_time():
        if time.monotonic() - start >= args.max_seconds:
            raise TimeoutError("达到墙钟预算，可从最近完整阶段继续。")

    CACHE.mkdir(parents=True, exist_ok=True)
    try:
        with (CACHE / "E0001.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(args.b_seed, POPULATION, GENERATIONS, check_time)
    except (BlockingIOError, TimeoutError, KeyboardInterrupt) as error:
        print(f"运行中断。{error}", file=sys.stderr, flush=True)
        return 2
    finally:
        print(f"run_elapsed_seconds={time.monotonic() - start:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
