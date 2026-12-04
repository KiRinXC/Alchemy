"""在 CPU 锁定 Top-10 端点后，统一报告官方测试聚合结果。"""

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
    TEST_COUNT, checked_counts, json_digest, native_checkpoint, paired_state, read_json, record, require,
)
from autopaper.experiments.E0067.method import split_indices as construction_split
from autopaper.experiments.E0067.run import (
    CONSTRUCTION_SEED, HISTORICAL_COMMIT, HISTORICAL_DIR, historical_digest, historical_record,
)
from autopaper.experiments.E0068.run import scored, state_diagnostics
from autopaper.experiments.E0069.report import add_state, check_fields, result_folder
from autopaper.src.combination_training import AUTOPAPER, CACHE, ROOT, exp03, seed_training, state_digest, validate_state
from autopaper.src.full_query_training import (
    BATCH_SIZE, DECAY_AFTER, EMA_DECAY, EPOCHS, GROUPS, MIN_LR, MIXUP_ALPHA, SGD, STEPS,
    base_schedule, learning_rate, mixup_schedule,
)
from autopaper.src.inputs import HEAD, QUERY_COUNT, load_inputs
from autopaper.src.query_study import SEEDS, batches_for, prepare_inputs, split_indices
from config import load_config


EXPERIMENT = "E0070"
REPORT = HERE / "results/official_report.json"
PROGRESS = CACHE / "E0070_official_progress.json"
RELEASED = ("layer3.0.conv2.weight", "layer4.0.conv1.weight")
TOP12_SOURCES = {
    "E0069": "603d6013c2230ed72e0117f7b4771d92267ad692ce65884a1ec8c52fc450352a",
    "E0066": "02f07be61766642f8da4e9e2b1c45805376f84ae4364f0f7b9a077b72990061e",
}
RECIPES = GROUPS | {"legacy_t4": (False, False, None)}


def verified_release(seed):
    """只从公共模型及同种子两份发布包验证实际输入差集。"""
    config, model, top12 = prepare_inputs(seed)
    path = AUTOPAPER / "inputs" / f"top10_b_seed_{seed}.pth"
    top10 = load_inputs(path, model, b_seed=seed, top_k=10)
    rank_path = ROOT / "results/exp/02_rank/resnet18/c100/seed_42/rank.tsv"
    rank = exp03.load_rank(rank_path, model)
    require(top12.protected == (*rank[:12], "last_linear.bias")
            and top10.protected == (*rank[:10], "last_linear.bias"), path, "保护集合偏离作者排序")
    require(top12.protected[10:12] == RELEASED
            and top10.task_parameters.keys() - top12.task_parameters.keys() == set(RELEASED),
            path, "释放的 Top-12 参数差集不符")
    require(tuple(top10.task_parameters[name].numel() for name in RELEASED) == (589_824, 1_179_648),
            path, "新增可见卷积的参数量不符")
    paired_state(top10.public_state, model.state_dict(), top10.public_state.keys(), path)
    paired_state(top10.task_parameters, top12.task_parameters, top12.task_parameters.keys(), path)
    paired_state(top10.task_buffers, top12.task_buffers, top12.task_buffers.keys(), path)
    validate_state(top10.initial_state(), model.state_dict())
    query = {"images": top10.images, "probabilities": top10.probabilities}
    legacy_query = {"images": top12.images, "probabilities": top12.probabilities}
    require(state_digest(query) == state_digest(legacy_query), path, "500 对查询与同种子 Top-12 不一致")
    require(bool((top10.probabilities > 0).all()), path, "全量对数目标存在零概率")
    release = {"top_k": 10, "protected": top10.protected, "inputs_sha256": exp03.base.digest(path)}
    return config, model, top10, query, release


def check_joint_initials(rows, states, seed, template, inputs, query, release, history):
    """核验两个实际初值的主干、分类头来源及构造配对。"""
    initials, provenances = {}, {}
    fit, held = construction_split(inputs, CONSTRUCTION_SEED)
    partition = historical_digest({"fit": fit, "held": held})
    reference_path = f"{HISTORICAL_DIR}/construction/b_seed_{seed}/cuda/H/summary.json"
    reference = historical_record(reference_path)
    top12_path = AUTOPAPER / "inputs" / f"top12_b_seed_{seed}.pth"
    paired_digest = exp03.base.digest(top12_path)
    check_fields(reference, {
        "query_sha256": historical_digest(query), "partition_sha256": partition, "inputs_sha256": paired_digest,
        "state_sha256": history["data_schedule"]["construction_state_sha256"],
    }, reference_path)
    for group in ("baseline", "legacy_t4"):
        path = result_folder(EXPERIMENT, seed, group) / "weights/initial.pth"
        saved, digest = native_checkpoint(path, template)
        check_fields(saved, {"state_sha256": digest, "initial_sha256": digest}, path)
        provenance = saved["provenance"]
        check_fields(provenance, {"initial_role": group, "query_rows": QUERY_COUNT}, path)
        check_fields(provenance["signature"], release | {
            "b_seed": seed, "historical_commit": HISTORICAL_COMMIT,
            "query_sha256": historical_digest(query), "partition_sha256": partition, "device": "cuda",
            "historical_construction": reference_path, "paired_inputs_sha256": paired_digest, "released": RELEASED,
            "starting_state_sha256": historical_digest(inputs.initial_state()),
            "historical_augmentation_draws_sha256": history["data_schedule"]["reference_draws_sha256"],
        }, path)
        construction = provenance["construction"]
        check_fields(construction, {
            "seed": CONSTRUCTION_SEED, "partition_seed": 331,
            "fit_rows": 400, "diagnostic_rows": 100, "tensors": len(template),
        }, path)
        stages = construction["stages"]
        require(set(stages) == {"paired_bridge", "predictive", "affine_path"}, path, "缺少原有三段构造")
        for name, key, count, steps in (
            ("paired_bridge", "relative_solver_step", 9, 0),
            ("predictive", "coefficients", 31, 20),
            ("affine_path", "coefficients", 20, 20),
        ):
            stage = stages[name]
            require(len(stage[key]) == count and stage["construction_images"] == 400
                    and stage["supervised_steps"] == steps, path, f"{name} 构造规模不符")
        require(construction["state_sha256"] == stages["affine_path"]["state_sha256"],
                path, "构造末段与主干指纹不符")
        state = saved["state_dict"]
        paired_state(state, inputs.task_buffers, inputs.task_buffers.keys(), path)
        if group == "baseline":
            readout = provenance["readout"]
            check_fields(readout, {
                "lambda": 100.0, "rows": QUERY_COUNT, "feature_width": 512, "bias_penalty": 1e-6,
                "target": "row_centered_raw_log_probability", "clipped_probability_entries": 0,
                "min_probability": float(inputs.probabilities.min()),
            }, path)
            require(math.isfinite(readout["fit_mse"]), path, "岭解拟合误差无效")
        else:
            require(provenance["readout"] is None and digest == construction["state_sha256"],
                    path, "历史 T4 初值偏离构造终态")
            paired_state(state, inputs.public_state, HEAD, path)
            baseline = initials["baseline"][1]
            paired_state(state, baseline, state.keys() - HEAD, path)
        initials[group] = (digest, state)
        provenances[group] = provenance
        add_state(rows, states, EXPERIMENT, seed, group, "initial", 0, digest, path)
    require(all(provenances["baseline"][key] == provenances["legacy_t4"][key]
                for key in ("construction", "signature")), seed, "两个初值的构造及输入来源不同")
    return {group: digest for group, (digest, _) in initials.items()}, provenances["baseline"]["signature"]


def add_failure(rows, seed, group, endpoint, done, summary, primary):
    rows.append(record(EXPERIMENT, seed, group, endpoint, done, None) | {
        "primary": primary, "status": "failed_nonfinite",
        "failed_step": summary["failed_step"], "reason": summary["error"],
    })


def verify_failure(path, summary, done):
    failed_step = summary["failed_step"]
    require(type(failed_step) is int and 1 <= failed_step <= STEPS
            and type(done) is int and done in (failed_step - 1, failed_step)
            and isinstance(summary["error"], str) and bool(summary["error"].strip()),
            path, "数值失败的步数或错误信息无效")


def check_joint_endpoints(rows, states, config, template, inputs, initials, source, query_digest, release, history):
    seed = config.seed
    batches, _, views = base_schedule(config, history["data_schedule"]["reference_draws_sha256"])
    batch_order = state_digest({str(step): batch for step, batch in enumerate(batches)})
    _, mixup_draws = mixup_schedule(seed, batches)
    initial_fit = {}
    for group, (mixup, cosine, augmentation) in RECIPES.items():
        folder = result_folder(EXPERIMENT, seed, group)
        summary = read_json(folder / "summary.json")
        weights = folder / "weights"
        legacy = group == "legacy_t4"
        role = "legacy_t4" if legacy else "baseline"
        initial = initials[role]
        draws = mixup_draws if mixup else None
        if not legacy:
            old_experiment = "E0067" if group == "baseline" else "E0069"
            paired = result_folder(old_experiment, seed, group) / "summary.json"
            check_fields(read_json(paired), {
                "optimizer_steps": STEPS, "query_sha256": query_digest, "batch_order_sha256": batch_order,
                "historical_augmentation_draws_sha256": views, "mixup_draws_sha256": draws,
            }, paired)
        signature_fields = release | {
            "recipe": group, "b_seed": seed, "initial_sha256": initial, "query_sha256": query_digest,
            "batch_order_sha256": batch_order, "augmentation_draws_sha256": views,
            "mixup_draws_sha256": draws, "initial_source": source,
            "epochs": EPOCHS, "steps": STEPS, "batch_size": BATCH_SIZE, "optimizer": SGD,
            "extra_augmentation": augmentation, "initial_role": role,
            "mixup_alpha": MIXUP_ALPHA if mixup else None, "ema_decay": EMA_DECAY if cosine else None,
            "lr": {"kind": "cosine", "min": MIN_LR} if cosine else {"kind": "step", "decay_after": DECAY_AFTER},
            "loss": "temperature_scaled_soft_cross_entropy" if legacy else "centered_raw_log_probability_mse",
            "device": "cuda", "deterministic": config.deterministic,
        }
        if legacy:
            signature_fields["temperature"] = 4.0
        last, ema_path = (weights / f"{name}.pth" for name in ("last", "ema"))
        require((folder / "history.csv").is_file(), folder, "缺少训练曲线")
        require(ema_path.exists() == cosine, folder, "端点文件偏离预定配方")
        final, online = native_checkpoint(last, template)
        check_fields(final["signature"], signature_fields, last)
        check_fields(final, {"step": STEPS, "initial_sha256": initial, "state_sha256": online, "summary": summary}, last)
        check_fields(summary, {
            "status": "complete", "optimizer_steps": STEPS, "epochs_completed": EPOCHS, "query_rows": QUERY_COUNT,
            "top_k": 10, "initial_sha256": initial, "online_sha256": online, "query_sha256": query_digest,
            "batch_order_sha256": batch_order, "historical_augmentation_draws_sha256": views,
            "mixup_draws_sha256": signature_fields["mixup_draws_sha256"],
            "primary_endpoint": "weights/ema.pth" if cosine else "weights/last.pth",
        }, last)
        require([(row["epoch"], row["step"], row["lr"]) for row in final["history"]] ==
                [(epoch, epoch * 8, learning_rate(epoch * 8, cosine)) for epoch in range(1, EPOCHS + 1)],
                last, "每轮步数或学习率不符")
        require(initial_fit.setdefault(role, summary["initial"]) == summary["initial"],
                last, "共享初值的拟合诊断不一致")
        counters = {name: value + STEPS for name, value in inputs.task_buffers.items()
                    if name.endswith(".num_batches_tracked")}
        require(len(counters) == 20, last, "缺少 20 层 BN 批数计数")
        paired_state(final["state_dict"], counters, counters.keys(), last)
        add_state(rows, states, EXPERIMENT, seed, group, "online", STEPS, online, last, primary=not cosine)
        if cosine:
            average, ema = native_checkpoint(ema_path, template)
            check_fields(average, {
                "signature": final["signature"], "step": STEPS, "initial_sha256": initial, "state_sha256": ema,
            }, ema_path)
            check_fields(summary, {"final_sha256": ema}, ema_path)
            counters = {name for name, tensor in template.items() if not tensor.is_floating_point()}
            paired_state(average["state_dict"], final["state_dict"], counters, ema_path)
            add_state(rows, states, EXPERIMENT, seed, group, "ema", STEPS, ema, ema_path, primary=True)
        else:
            check_fields(summary, {"final_sha256": online, "final": summary["online_final"]}, last)


def check_bn(rows, states, config, model, inputs, query_digest):
    from autopaper.experiments.E0070.bn import confirm_reference, partition
    from autopaper.src.query_training import _learning_rate

    seed = config.seed
    folder = result_folder(EXPERIMENT, seed, "bn_train")
    path = folder / "weights/initial.pth"
    template = model.state_dict()
    initial, digest = native_checkpoint(path, template)
    signature = initial["signature"]
    visible, unknown, layers, trainable = partition(model, inputs)
    fit, held = split_indices()
    batches = batches_for(config, fit)
    reference = confirm_reference(model, config, inputs, batches, held)
    state = initial["state_dict"]
    released = inputs.initial_state()
    paired_state(state, released, released.keys() - HEAD, path)
    divisions = {
        "top_k": 10, "visible_convolutions": sorted(visible), "unknown_convolutions": sorted(unknown),
        "trainable_tensor_count": len(trainable), "bn_layers": 20,
    }
    check_fields(signature, reference | divisions | {
        "recipe": "bn_train", "device": "cuda", "initial_sha256": digest,
        "published_initial_sha256": state_digest(released), "ridge_lambda": 10.0,
        "query_sha256": query_digest, "fit_count": len(fit), "holdout_count": len(held),
        "fit_sha256": state_digest({"fit": fit}),
        "trainer_sha256": exp03.base.digest(HERE / "bn.py"),
    }, path)
    check_fields(signature["initialization"]["ridge"], {"lambda": 10.0}, path)
    add_state(rows, states, EXPERIMENT, seed, "bn_train", "initial", 0, digest, path)

    summary = read_json(folder / "summary.json")
    complete = summary["status"] == "complete"
    weights = folder / "weights"
    path = weights / ("last.pth" if complete else "failed.pth")
    require(not (weights / ("failed.pth" if complete else "last.pth")).exists(),
            folder, "同时存在互斥终态")
    terminal = torch.load(path, map_location="cpu", weights_only=True)
    done, history = terminal["step"], terminal["history"]
    require(type(done) is int and 0 <= done <= STEPS and history and (folder / "history.csv").is_file(),
            path, "末步或曲线无效")
    check_fields(terminal, {"signature": signature, "summary": summary}, path)
    check_fields(summary, divisions | {
        "steps_completed": done, "initial_sha256": digest, "initialization": signature["initialization"],
        "reference": reference, "initial": history[0], "final": history[-1], "visible_bitwise_equal": 11,
    }, path)
    require([(row["step"], row["lr"]) for row in history] ==
            [(step, _learning_rate("sgd", step)) for step in range(history[-1]["step"] + 1) if scored(step)]
            and history[-1]["step"] <= done, path, "BN 留出曲线的步数或学习率不符")
    forwards, updates = summary["bn_train_forwards"], summary["bn_updates"]
    require(updates.keys() == layers.keys() and all(row["counter_delta"] == forwards for row in updates.values()),
            path, "20 层 BN 的计数与训练前向数不符")
    final = terminal["state_dict"]
    if final is not None:
        validate_state(final, template)
        check_fields(summary, state_diagnostics(final, state, visible, layers, forwards), path)
    if complete:
        require(final is not None and done == forwards == history[-1]["step"] == STEPS,
                path, "成功端点缺少 800 步")
        add_state(rows, states, EXPERIMENT, seed, "bn_train", "online", STEPS, state_digest(final), path, primary=True)
    else:
        require(summary["status"] == "failed_nonfinite" and forwards == summary["failed_step"]
                and summary["has_finite_diagnostic_state"] == (final is not None), path, "数值失败诊断无效")
        verify_failure(path, summary, done)
        add_failure(rows, seed, "bn_train", "online", done, summary, True)


def historical_endpoint(seed):
    path = f"{HISTORICAL_DIR}/results/b_seed_{seed}/H/sgd/summary.json"
    summary = historical_record(path)
    check_fields(summary, {
        "status": "complete", "epochs_completed": EPOCHS, "optimizer_steps": STEPS, "temperature": 4.0,
    }, path)
    return path, summary


def endpoint_key(row):
    return f"{row['b_seed']}/{row['group']}/{row['endpoint']}"


def top12_references(historical):
    """只读取固定聚合报告和历史小型汇总，建立逐端点参照。"""
    fixed_files = {
        "E0069": "1dce9ea2aaa3799a69f6d6fc024bc443dba70ba506c9066614b9df9a5ab8124b",
        "E0066": "c2252a1ad8ada63a36b229e1f967a81f37c07d3980898e2d8e010b2ea12f50cc",
    }
    documents, sources = {}, {}
    for experiment, file_digest in fixed_files.items():
        path = HERE.parent / experiment / "results/official_report.json"
        require(exp03.base.digest(path) == file_digest, path, "固定 Top-12 报告的文件摘要不符")
        document = read_json(path)
        check_fields(document, {"manifest_sha256": TOP12_SOURCES[experiment], "test_count": TEST_COUNT}, path)
        documents[experiment] = document
        sources[experiment] = {"path": str(path.relative_to(ROOT)), "sha256": file_digest}
    rows = documents["E0069"]["results"]
    rows += [row | {"group": "bn_train"} for row in documents["E0066"]["results"]
             if (row["experiment"], row["b_seed"], row["group"], row["endpoint"]) == ("E0064", 42, "sgd", "initial")]
    references = {}
    for row in rows:
        key = endpoint_key(row)
        require(key not in references and row["status"] == "complete" and row["total"] == TEST_COUNT
                and type(row["correct"]) is int and 0 <= row["correct"] <= TEST_COUNT
                and row["accuracy_pct"] == 100 * row["correct"] / TEST_COUNT,
                key, "固定 Top-12 准确率或样本数不符")
        references[key] = {field: row[field] for field in ("correct", "accuracy_pct", "state_sha256")}
    for seed, (path, summary) in historical.items():
        sources[f"E0018_b_seed_{seed}"] = {"path": path, "commit": HISTORICAL_COMMIT}
        for endpoint, field in (("initial", "initial_accuracy"), ("online", "final_accuracy")):
            accuracy = summary[field]
            correct = round(accuracy * TEST_COUNT / 100)
            require(0 <= correct <= TEST_COUNT and accuracy == 100 * correct / TEST_COUNT, path, "历史准确率无效")
            references[f"{seed}/legacy_t4/{endpoint}"] = {"correct": correct, "accuracy_pct": accuracy}
    return references, sources


def freeze_manifest():
    """仅从 CPU 公共模型、发布包和锁定产物确定整个终评批次。"""
    rows, states, historical, release_hashes = [], {}, {}, {}
    common_query = None
    for seed in SEEDS:
        config, model, inputs, query, release = verified_release(seed)
        digest = state_digest(query)
        require(common_query in (None, digest), seed, "不同种子的 500 张发布查询不一致")
        common_query = digest
        release_hashes[str(seed)] = release["inputs_sha256"]
        historical[seed] = historical_endpoint(seed)
        _, history = historical[seed]
        require(history["reference_loader_matches"], seed, "历史加载器配对失败")
        initials, source = check_joint_initials(rows, states, seed, model.state_dict(), inputs, query, release, history)
        check_joint_endpoints(rows, states, config, model.state_dict(), inputs, initials, source, digest, release, history)
        if seed == 42:
            check_bn(rows, states, config, model, inputs, digest)
    references, sources = top12_references(historical)
    require(len(rows) == 35 and {endpoint_key(row) for row in rows} == references.keys(),
            REPORT, "固定评估清单须有 35 项，且每项都能与 Top-12 配对")
    return {
        "top_k": 10, "released_from_top12": list(RELEASED), "query_rows": QUERY_COUNT, "query_sha256": common_query,
        "test_count": TEST_COUNT, "batch_size": BATCH_SIZE, "inputs_sha256_by_seed": release_hashes,
        "top12_sources": sources, "top12_references": references, "records": rows,
    }, states


def mean_or_none(values):
    return mean(values) if values else None


def final_document(manifest, counts):
    references = manifest["top12_references"]
    results = []
    for entry in manifest["records"]:
        reference = references[endpoint_key(entry)]
        row = entry | {"top12": reference}
        if row["status"] == "complete":
            correct = counts[row["state_sha256"]]
            row.update(correct=correct, total=TEST_COUNT, accuracy_pct=100 * correct / TEST_COUNT,
                       delta_to_top12_pp=100 * (correct - reference["correct"]) / TEST_COUNT)
        results.append(row)
    groups = {}
    for group in (*RECIPES, "bn_train"):
        planned = [row for row in results if row["group"] == group and row["primary"]]
        completed = [row for row in planned if row["status"] == "complete"]
        groups[group] = {
            "primary_endpoint": planned[0]["endpoint"],
            "status_by_seed": {str(row["b_seed"]): row["status"] for row in planned},
            "correct_by_seed": {str(row["b_seed"]): row["correct"] for row in completed},
            "accuracy_pct_by_seed": {str(row["b_seed"]): row["accuracy_pct"] for row in completed},
            "mean_accuracy_pct": mean_or_none([row["accuracy_pct"] for row in completed]),
            "top12_accuracy_pct_by_seed": {str(row["b_seed"]): row["top12"]["accuracy_pct"] for row in planned},
            "mean_paired_top12_accuracy_pct": mean_or_none([row["top12"]["accuracy_pct"] for row in completed]),
            "delta_to_top12_pp_by_seed": {str(row["b_seed"]): row["delta_to_top12_pp"] for row in completed},
            "mean_delta_to_top12_pp": mean_or_none([row["delta_to_top12_pp"] for row in completed]),
        }
    legacy = groups["legacy_t4"]["correct_by_seed"]
    baseline = groups["baseline"]["correct_by_seed"]
    deltas = {seed: 100 * (baseline[seed] - legacy[seed]) / TEST_COUNT for seed in baseline if seed in legacy}
    return {
        "manifest_sha256": json_digest(manifest), "top_k": 10, "released_from_top12": manifest["released_from_top12"],
        "query_sha256": manifest["query_sha256"], "test_count": TEST_COUNT, "unique_states": len(counts),
        "top12_sources": manifest["top12_sources"], "primary_groups": groups,
        "baseline_minus_legacy_t4_pp": {"by_seed": deltas, "mean": mean_or_none(list(deltas.values()))},
        "results": results,
    }


def checked_progress(manifest, states):
    progress = read_json(PROGRESS) if PROGRESS.is_file() else {"manifest": manifest, "counts": {}}
    require(progress["manifest"] == manifest, PROGRESS, "已有进度与预定端点不符")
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
        config = load_config(seed=SEEDS[0], b_ratio="0.01")
        settings = exp03.read_settings(ROOT / "exp/03_topk/config.toml")
        seed_training(config)
        model = exp03.build_public(settings, config)
        template = model.state_dict()
        device = torch.device("cuda")
        model.to(device).eval()
        images, labels = exp03.load_evaluation(settings, device)
        require(len(images) == len(labels) == TEST_COUNT, REPORT, "官方测试样本数不符")
        for digest, path in states.items():
            if digest in counts:
                continue
            check_time()
            saved, observed = native_checkpoint(path, template)
            require(observed == digest, path, "评估状态偏离固定清单")
            model.load_state_dict(saved["state_dict"], strict=True)
            del saved
            accuracy = exp03.evaluate(model, images, labels, BATCH_SIZE)
            counts[digest] = round(accuracy * TEST_COUNT / 100)
            exp03.base.save_json(PROGRESS, progress)
    current_manifest, _ = freeze_manifest()
    require(current_manifest == manifest, REPORT, "评估期间端点发生变化")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    exp03.base.save_json(REPORT, final_document(manifest, counts))
    verify_report(manifest, states)
    PROGRESS.unlink(missing_ok=True)


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="仅用 CPU 核验端点")
    parser.add_argument("--max-seconds", type=float, default=340)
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
            print(f"清单 {json_digest(manifest)}，{len(manifest['records'])} 项，{len(states)} 份不同原生状态。",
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
    except (OSError, KeyError, RuntimeError, ValueError, KeyboardInterrupt) as error:
        print(f"终评中止。{error}", file=sys.stderr, flush=True)
        return 2
    finally:
        print(f"run_elapsed_seconds={time.monotonic() - started:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
