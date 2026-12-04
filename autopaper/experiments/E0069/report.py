"""锁定三项追加实验的固定端点，再统一报告官方测试聚合结果。"""

import argparse
import fcntl
import math
import sys
import time
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parents[2]))

import torch

from autopaper.experiments.E0066.report import (
    TEST_COUNT, checked_counts, json_digest, native_checkpoint, read_json, record, require,
)
from autopaper.experiments.E0067.run import HISTORICAL_COMMIT, HISTORICAL_DIR, historical_digest, historical_record
from autopaper.experiments.E0068.run import INITIAL_SHA256, SOURCE, scored, state_diagnostics
from autopaper.src.combination_training import CACHE, ROOT, exp03, seed_training, state_digest, validate_state
from autopaper.src.full_query_training import (
    BATCH_SIZE, DECAY_AFTER, EMA_DECAY, EPOCHS, GROUPS, MIN_LR, MIXUP_ALPHA, SGD, STEPS,
    base_schedule, learning_rate, mixup_schedule,
)
from autopaper.src.inputs import HEAD, QUERY_COUNT, TOP_K
from autopaper.src.query_study import SEEDS, batches_for, convolution_names, prepare_inputs, split_indices

REPORT = HERE / "results/official_report.json"
PROGRESS = CACHE / "E0069_official_progress.json"


def check_fields(actual, expected, subject):
    for key, value in expected.items():
        require(actual[key] == value, subject, f"{key} 与预定设置不符")


def result_folder(experiment, seed, group):
    return HERE.parent / experiment / "results" / f"b_seed_{seed}" / group


def add_state(rows, states, experiment, seed, group, endpoint, step, digest, path, *, primary=False):
    rows.append(record(experiment, seed, group, endpoint, step, digest) | {"primary": primary})
    states.setdefault(digest, path)


def check_initial(folder, template, inputs, legacy_query, seed):
    path = folder / "weights/initial.pth"
    initial, digest = native_checkpoint(path, template)
    require(initial["initial_sha256"] == initial["state_sha256"] == digest, path, "共享初值指纹不符")
    provenance = initial["provenance"]
    signature, construction, readout = (provenance[name] for name in ("signature", "construction", "readout"))
    historical_path = f"{HISTORICAL_DIR}/construction/b_seed_{seed}/cuda/H/summary.json"
    endpoint_path = f"{HISTORICAL_DIR}/results/b_seed_{seed}/H/sgd/summary.json"
    reference = historical_record(historical_path)
    endpoint = historical_record(endpoint_path)
    check_fields(endpoint, {"status": "complete", "optimizer_steps": STEPS}, endpoint_path)
    require(endpoint["data_schedule"]["construction_state_sha256"] == reference["state_sha256"],
            endpoint_path, "历史端点与构造初值不一致")
    check_fields(signature, {
        "historical_commit": HISTORICAL_COMMIT, "historical_construction": historical_path,
        "historical_endpoint": endpoint_path, "b_seed": seed, "device": "cuda",
        "query_sha256": legacy_query, "starting_state_sha256": historical_digest(inputs.initial_state()),
        "inputs_sha256": exp03.base.digest(HERE.parents[1] / "inputs" / f"top{TOP_K}_b_seed_{seed}.pth"),
        "historical_final_accuracy": endpoint["final_accuracy"],
        "historical_augmentation_draws_sha256": endpoint["data_schedule"]["reference_draws_sha256"],
        "partition_sha256": reference["partition_sha256"],
    }, path)
    check_fields(construction, {
        "partition_seed": 331, "fit_rows": 400, "diagnostic_rows": 100, "tensors": 122,
        "state_sha256": reference["state_sha256"], "historical_matches": True,
    }, path)
    for name, stage in reference["stages"].items():
        digest_ref = stage["state_sha256"]
        check_fields(construction["stages"][name], {
            "state_sha256": digest_ref, "historical_state_sha256": digest_ref, "historical_matches": True,
        }, path)
    # 换回 B 的随机头后再核验原始 122 张量，可独立检查岭解仅改动了头。
    restored = initial["state_dict"] | {name: inputs.public_state[name] for name in HEAD}
    require(historical_digest(restored) == reference["state_sha256"], path, "共享岭解改动了历史主干")
    check_fields(readout, {
        "lambda": 100.0, "rows": QUERY_COUNT, "feature_width": 512,
        "target": "row_centered_raw_log_probability", "clipped_probability_entries": 0,
        "min_probability": float(inputs.probabilities.min()), "bias_penalty": 1e-6,
    }, path)
    require(provenance["query_rows"] == QUERY_COUNT and math.isfinite(readout["fit_mse"]),
            path, "岭解查询覆盖或拟合误差不符")
    return path, digest, signature


def check_full_query(rows, states, config, model, inputs, query):
    seed = config.seed
    template = model.state_dict()
    baseline = result_folder("E0067", seed, "baseline")
    legacy_query = historical_digest({"images": inputs.images, "probabilities": inputs.probabilities})
    path, initial, source = check_initial(baseline, template, inputs, legacy_query, seed)
    add_state(rows, states, "E0067", seed, "baseline", "initial", 0, initial, path)
    batches, _, views = base_schedule(config, source["historical_augmentation_draws_sha256"])
    batch_order = state_digest({str(step): batch for step, batch in enumerate(batches)})
    _, mixup_draws = mixup_schedule(seed, batches)
    initial_fit = None
    for group, (mixup, cosine, augmentation) in GROUPS.items():
        experiment = "E0067" if group == "baseline" else "E0069"
        folder = result_folder(experiment, seed, group)
        last = folder / "weights/last.pth"
        final, online = native_checkpoint(last, template)
        signature, summary = final["signature"], final["summary"]
        primary = "ema" if cosine else "online"
        draws = mixup_draws if mixup else None
        check_fields(signature, {
            "recipe": group, "b_seed": seed, "initial_sha256": initial, "query_sha256": query,
            "batch_order_sha256": batch_order, "augmentation_draws_sha256": views, "mixup_draws_sha256": draws,
            "epochs": EPOCHS, "steps": STEPS, "batch_size": BATCH_SIZE, "optimizer": SGD,
            "loss": "centered_raw_log_probability_mse", "extra_augmentation": augmentation,
            "mixup_alpha": MIXUP_ALPHA if mixup else None, "ema_decay": EMA_DECAY if cosine else None,
            "lr": {"kind": "cosine", "min": MIN_LR} if cosine else {"kind": "step", "decay_after": DECAY_AFTER},
            "device": "cuda", "deterministic": config.deterministic,
        }, last)
        check_fields(final, {"step": STEPS, "initial_sha256": initial, "state_sha256": online}, last)
        check_fields(summary, {
            "status": "complete", "optimizer_steps": STEPS, "epochs_completed": EPOCHS, "query_rows": QUERY_COUNT,
            "initial_sha256": initial, "online_sha256": online, "query_sha256": query,
            "batch_order_sha256": batch_order, "historical_augmentation_draws_sha256": views,
            "mixup_draws_sha256": draws, "primary_endpoint": "weights/ema.pth" if cosine else "weights/last.pth",
        }, last)
        require(read_json(folder / "summary.json") == summary and (folder / "history.csv").is_file(),
                folder, "末步摘要或训练曲线缺失")
        require([(row["epoch"], row["step"], row["lr"]) for row in final["history"]] ==
                [(epoch, epoch * 8, learning_rate(epoch * 8, cosine)) for epoch in range(1, EPOCHS + 1)],
                last, "每轮步数或学习率不符")
        if initial_fit is None:
            initial_fit = summary["initial"]
        require(summary["initial"] == initial_fit, last, "共享初值的查询诊断不一致")
        add_state(rows, states, experiment, seed, group, "online", STEPS, online, last, primary=primary == "online")
        if cosine:
            ema_path = folder / "weights/ema.pth"
            average, ema = native_checkpoint(ema_path, template)
            check_fields(average, {
                "signature": signature, "step": STEPS, "initial_sha256": initial, "state_sha256": ema,
            }, ema_path)
            require(summary["final_sha256"] == ema, ema_path, "EMA 主端点摘要不符")
            require(all(torch.equal(value, final["state_dict"][name])
                        for name, value in average["state_dict"].items() if not value.is_floating_point()),
                    ema_path, "EMA 整数计数与在线端点不同")
            add_state(rows, states, experiment, seed, group, "ema", STEPS, ema, ema_path, primary=True)
        else:
            check_fields(summary, {"final_sha256": online, "final": summary["online_final"]}, last)
    return source["historical_final_accuracy"]


def check_bn(rows, states, config, model, inputs, query):
    folder = result_folder("E0068", config.seed, "bn_train")
    template = model.state_dict()
    initial, digest = native_checkpoint(folder / "weights/initial.pth", template)
    source, source_digest = native_checkpoint(SOURCE, template)
    require(digest == source_digest == INITIAL_SHA256, folder, "初值与 E0064 原始 SGD 不一致")
    fit, held = split_indices()
    batch_order = state_digest({str(step): batch for step, batch in enumerate(batches_for(config, fit))})
    paired = {
        "b_seed": 42, "query_sha256": query, "initial_sha256": digest, "steps": STEPS,
        "batch_sha256": batch_order, "holdout_sha256": state_digest({"holdout": held}),
        "eps": 1e-8, "view_sha256": None, "max_grad_norm": None, "weight_decay": 5e-4,
        "deterministic": config.deterministic, "initialization": source["signature"]["initialization"],
    }
    check_fields(source["signature"], paired | {"recipe": "sgd"}, SOURCE)
    signature = initial["signature"]
    check_fields(signature, paired | {
        "recipe": "bn_train", "reference": str(SOURCE.relative_to(ROOT)), "device": "cuda", "momentum": 0.5,
    }, folder)
    released = inputs.initial_state()
    require(all(torch.equal(initial["state_dict"][name], released[name]) for name in released.keys() - HEAD),
            folder, "E0064 初值与发布原始参照不一致")
    summary = read_json(folder / "summary.json")
    complete = summary["status"] == "complete"
    path = folder / "weights" / ("last.pth" if complete else "failed.pth")
    require(not (folder / "weights" / ("failed.pth" if complete else "last.pth")).exists(),
            folder, "同时存在两类互斥终态")
    terminal = torch.load(path, map_location="cpu", weights_only=True)
    done = terminal["step"]
    require(type(done) is int and 0 <= done <= STEPS, path, "末态已更新步数非法")
    check_fields(terminal, {"signature": signature, "summary": summary}, path)
    check_fields(summary, {"steps_completed": done, "initial_sha256": digest}, path)
    history = terminal["history"]
    require(history and [row["step"] for row in history] == [step for step in range(history[-1]["step"] + 1) if scored(step)]
            and history[-1]["step"] <= done and (folder / "history.csv").is_file()
            and history[0] == summary["initial"] and history[-1] == summary["final"],
            path, "末态诊断曲线不符")

    visible, _ = convolution_names(model, inputs)
    layers = {name: layer for name, layer in model.named_modules() if isinstance(layer, torch.nn.BatchNorm2d)}
    forwards = summary["bn_train_forwards"]
    check_fields(summary, {"visible_bitwise_equal": 9}, path)
    require(len(layers) == 20 and summary["bn_updates"].keys() == layers.keys()
            and all(row["counter_delta"] == forwards for row in summary["bn_updates"].values()),
            path, "20 层 BN 计数与训练前向数不符")
    state = terminal["state_dict"]
    if state is not None:
        validate_state(state, template)
        check_fields(summary, state_diagnostics(state, released, visible, layers, forwards), path)

    if complete:
        require(state is not None and done == forwards == history[-1]["step"] == STEPS,
                path, "成功端点缺少 800 步")
        add_state(rows, states, "E0068", 42, "bn_train", "online", STEPS, state_digest(state), path, primary=True)
    else:
        failed_step = summary["failed_step"]
        require(summary["status"] == "failed_nonfinite" and type(failed_step) is int
                and 1 <= failed_step <= STEPS and done in (failed_step - 1, failed_step)
                and forwards == failed_step and summary["error"].strip()
                and summary["has_finite_diagnostic_state"] == (state is not None),
                path, "数值失败的步数或诊断不完整")
        rows.append(record("E0068", 42, "bn_train", "online", done, None) | {
            "primary": True, "status": "failed_nonfinite", "failed_step": failed_step, "reason": summary["error"],
        })


def freeze_manifest():
    """以 CPU 校验发布数据与全部固定端点，供一次性可信评估。"""
    rows, states, historical = [], {}, {}
    common_query = None
    for seed in SEEDS:
        config, model, inputs = prepare_inputs(seed)
        query = state_digest({"images": inputs.images, "probabilities": inputs.probabilities})
        require(common_query in (None, query) and len(inputs.images) == QUERY_COUNT
                and bool((inputs.probabilities > 0).all()), seed, "全量发布查询不符或存在零概率")
        common_query = query
        historical[str(seed)] = check_full_query(rows, states, config, model, inputs, query)
        if seed == 42:
            check_bn(rows, states, config, model, inputs, query)
    require(len(rows) == 28 and len({(row["b_seed"], row["group"], row["endpoint"]) for row in rows}) == 28,
            REPORT, "固定评估清单应有 28 项")
    manifest = {"batch_size": BATCH_SIZE, "test_count": TEST_COUNT, "query_sha256": common_query,
                "historical_accuracy_pct": historical, "records": rows}
    return manifest, states


def final_document(manifest, counts):
    results = []
    for row in manifest["records"]:
        if row["status"] == "complete":
            correct = counts[row["state_sha256"]]
            row = row | {"correct": correct, "total": TEST_COUNT, "accuracy_pct": 100 * correct / TEST_COUNT}
        results.append(row)
    historical = manifest["historical_accuracy_pct"]
    groups = {}
    for group in GROUPS:
        accuracies = {str(row["b_seed"]): row["accuracy_pct"] for row in results
                      if row["group"] == group and row["primary"]}
        baseline = groups.get("baseline", {}).get("accuracy_pct_by_seed", accuracies)
        groups[group] = {
            "accuracy_pct_by_seed": accuracies, "mean_accuracy_pct": mean(accuracies.values()),
            "delta_to_baseline_pp_by_seed": {seed: accuracies[seed] - baseline[seed] for seed in accuracies},
            "delta_to_historical_pp_by_seed": {seed: accuracies[seed] - historical[seed] for seed in accuracies},
        }
    return {"manifest_sha256": json_digest(manifest), "test_count": TEST_COUNT, "unique_states": len(counts),
            "historical_accuracy_pct": historical, "primary_groups": groups, "results": results}


def checked_progress(manifest, states):
    if PROGRESS.is_file():
        progress = read_json(PROGRESS)
        require(progress["manifest"] == manifest, PROGRESS, "现有恢复清单与预定端点不符")
    else:
        progress = {"manifest": manifest, "counts": {}}
    checked_counts(progress["counts"], states)
    return progress


def verify_report(manifest, states):
    document = read_json(REPORT)
    counts = {row["state_sha256"]: row["correct"] for row in document["results"] if row["status"] == "complete"}
    checked_counts(counts, states)
    require(counts.keys() == states.keys() and document == final_document(manifest, counts),
            REPORT, "现有报告与预定端点不符")


def evaluate(manifest, states, check_time):
    progress = checked_progress(manifest, states)
    counts = progress["counts"]
    if counts.keys() != states.keys():
        exp03.base.save_json(PROGRESS, progress)
        check_time()
        config, model, _ = prepare_inputs(SEEDS[0])
        seed_training(config)
        template = model.state_dict()
        device = torch.device("cuda")
        model.to(device).eval()
        settings = exp03.read_settings(ROOT / "exp/03_topk/config.toml")
        images, labels = exp03.load_evaluation(settings, device)
        require(len(images) == len(labels) == TEST_COUNT, REPORT, "官方测试样本数不符")
        for digest, path in states.items():
            if digest in counts:
                continue
            check_time()
            saved, observed = native_checkpoint(path, template)
            require(observed == digest, path, "评估加载的原生权重已偏离固定清单")
            model.load_state_dict(saved["state_dict"], strict=True)
            del saved
            accuracy = exp03.evaluate(model, images, labels, BATCH_SIZE)
            counts[digest] = round(accuracy * TEST_COUNT / 100)
            exp03.base.save_json(PROGRESS, progress)
    current_manifest, _ = freeze_manifest()
    require(current_manifest == manifest, REPORT, "评估期间实验产物发生变化")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    exp03.base.save_json(REPORT, final_document(manifest, counts))
    verify_report(manifest, states)
    PROGRESS.unlink(missing_ok=True)


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="仅用 CPU 核验端点")
    parser.add_argument("--max-seconds", type=float, default=320)
    args = parser.parse_args()
    if not math.isfinite(args.max_seconds) or args.max_seconds <= 0:
        parser.error("墙钟额度必须是有限正数。")

    def check_time():
        if time.monotonic() - started >= args.max_seconds:
            raise TimeoutError("达到本次墙钟额度。")

    try:
        if args.verify_only:
            manifest, states = freeze_manifest()
            checked_progress(manifest, states)
            if REPORT.is_file():
                verify_report(manifest, states)
            print(f"清单 {json_digest(manifest)}，{len(manifest['records'])} 项，{len(states)} 份独立原生状态。",
                  flush=True)
            return 0
        CACHE.mkdir(parents=True, exist_ok=True)
        with (CACHE / "E0001.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            manifest, states = freeze_manifest()
            if REPORT.is_file():
                verify_report(manifest, states)
                PROGRESS.unlink(missing_ok=True)
            else:
                evaluate(manifest, states, check_time)
        print(f"官方测试聚合报告已核验。{REPORT}", flush=True)
    except (OSError, KeyError, ValueError, KeyboardInterrupt) as error:
        print(f"终评中止。{error}", file=sys.stderr, flush=True)
        return 2
    finally:
        print(f"run_elapsed_seconds={time.monotonic() - started:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
