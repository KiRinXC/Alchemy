"""锁定 E0072 端点与查询选择，统一完成 CIFAR-100 官方终评。"""

import argparse
import fcntl
import hashlib
import json
import math
import pickle
import sys
import time
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(HERE.parents[2]))

import torch

from autopaper.experiments.E0001.run import CACHE, seed_training
from autopaper.experiments.E0071.a_model import TRAIN_PATH, normalize
from autopaper.experiments.E0071.report import json_digest, save_json
from autopaper.experiments.E0071.release import require, split_indices
from autopaper.experiments.E0071.release_probe import file_digest
from autopaper.src.combination_training import state_digest
from config import load_config

MANIFEST = HERE / "results/official_manifest.json"
REPORT = HERE / "results/official_report.json"
HOLDOUT = HERE / "results/holdout_verification.json"
PROGRESS = CACHE / "E0072_official_progress.json"
E0071_REPORT = HERE.parent / "E0071/results/official_report.json"
TEACHERS = ("old", "new")
VISIBILITIES = ("blackbox", "top10", "bnfc")
SEEDS = (42, 1, 2)
ENDPOINTS = (("joint_mse", 800), ("joint_ce", 800), ("strong", 800), ("strong", 1000))
ENDPOINT_ORDER = {pair: order for order, pair in enumerate(ENDPOINTS)}
BATCH_SIZE = 64
TEST_COUNT = 10_000


def endpoint_name(teacher, visibility, seed, group, step):
    return f"{teacher}/{visibility}/seed_{seed}/{group}_{step}"


def rank_candidates(candidates, *, prefer_blackbox):
    """只以锁定的查询留出指标选模型。"""
    return min(candidates, key=lambda item: (
        -item["holdout_agreement_count"],
        item["holdout_centered_logp_mse"],
        prefer_blackbox and item["visibility"] != "blackbox",
        ENDPOINT_ORDER[item["group"], item["step"]],
    ))


def select_models(records, *, cpu=False):
    """各条件分别选择本组模型和允许忽略可见参数的模型。"""
    by_condition = {}
    for row in records:
        if cpu:
            row = row | {
                "holdout_agreement_count": row["cpu_holdout_agreement_count"],
                "holdout_centered_logp_mse": row["cpu_holdout_centered_logp_mse"],
            }
        by_condition.setdefault((row["teacher"], row["visibility"], row["b_seed"]), []).append(row)
    selections = []
    for teacher in TEACHERS:
        for visibility in VISIBILITIES:
            for seed in SEEDS:
                own = by_condition[teacher, visibility, seed]
                blackbox = by_condition[teacher, "blackbox", seed]
                require(len(own) == len(blackbox) == 4, "每个条件和种子应有四个固定候选。")
                candidates = own if visibility == "blackbox" else own + blackbox
                selections.append({
                    "teacher": teacher, "visibility": visibility, "b_seed": seed,
                    "within_visibility": rank_candidates(own, prefer_blackbox=False)["name"],
                    "with_blackbox_option": rank_candidates(candidates, prefer_blackbox=True)["name"],
                })
    return selections


def aggregate(values):
    return {"accuracy_pct_by_seed": values, "mean_accuracy_pct": mean(values.values())}


def paired(left, right):
    differences = {seed: left[seed] - right[seed] for seed in left}
    return {"delta_pp_by_seed": differences, "mean_delta_pp": mean(differences.values())}


def final_document(manifest, progress, reference, holdout):
    correct = progress["correct"]
    rows = [row | {"correct": correct[row["name"]], "total": TEST_COUNT,
                   "accuracy_pct": 100 * correct[row["name"]] / TEST_COUNT} for row in manifest["records"]]
    accuracy = {row["name"]: row["accuracy_pct"] for row in rows}
    teachers = {teacher: accuracy[f"a/{teacher}"] for teacher in TEACHERS}
    modes = ("within_visibility", "with_blackbox_option")
    matrix = {}
    for teacher in TEACHERS:
        matrix[teacher] = {}
        for visibility in VISIBILITIES:
            matching = [row for row in manifest["selections"]
                        if row["teacher"] == teacher and row["visibility"] == visibility]
            result = {
                f"{group}_{step}": aggregate({str(seed): accuracy[endpoint_name(teacher, visibility, seed, group, step)]
                                               for seed in SEEDS})
                for group, step in ENDPOINTS
            }
            for mode in modes:
                result[mode] = aggregate({str(row["b_seed"]): accuracy[row[mode]] for row in matching})
            matrix[teacher][visibility] = result

    def values(teacher, visibility, key):
        return matrix[teacher][visibility][key]["accuracy_pct_by_seed"]

    metrics = (*[f"{group}_{step}" for group, step in ENDPOINTS], *modes)
    details = {
        "new_bnfc_minus_old_top10": {
            key: paired(values("new", "bnfc", key), values("old", "top10", key)) for key in metrics
        },
        "visible_minus_own_blackbox": {
            teacher: {visibility: {key: paired(values(teacher, visibility, key), values(teacher, "blackbox", key))
                                   for key in metrics} for visibility in ("top10", "bnfc")}
            for teacher in TEACHERS
        },
        "a_minus_own_blackbox": {
            teacher: {key: paired({str(seed): teachers[teacher] for seed in SEEDS},
                                  values(teacher, "blackbox", key)) for key in metrics}
            for teacher in TEACHERS
        },
    }
    return {
        "manifest_sha256": json_digest(manifest), "test_sha256": progress["test_sha256"],
        "test_count": TEST_COUNT, "results": rows, "teacher_accuracy_pct": teachers,
        "b_accuracy_pct_by_condition": matrix, "paired_differences": details,
        "e0071_reevaluation": reference,
        "cuda_holdout_verification_sha256": json_digest(holdout),
        "cuda_holdout_drift": holdout_drift(manifest, holdout),
        "cpu_selection_differences": manifest["cpu_selection_differences"],
    }


def checked_bundles(images, sources):
    """以可信来源复核六个发布包的字节、公开张量和查询配对。"""
    from autopaper.experiments.E0072.inputs import bundle_path, load_bundle, visible_template

    bundles = {}
    for teacher in TEACHERS:
        state, probabilities = sources[teacher]
        teacher_sha256 = state_digest(state)
        for visibility in VISIBILITIES:
            path = bundle_path(teacher, visibility)
            before = file_digest(path)
            bundle = load_bundle(teacher, visibility)
            visible = bundle["visible_state"]
            require(bundle["metadata"]["teacher_sha256"] == teacher_sha256
                    and torch.equal(bundle["images"], images) and torch.equal(bundle["probabilities"], probabilities)
                    and visible.keys() == visible_template(visibility).keys()
                    and all(torch.equal(value, state[key]) for key, value in visible.items())
                    and file_digest(path) == before, f"发布包与预定来源或掩码不符：{path}")
            bundles[teacher, visibility] = bundle["metadata"] | {
                "file_sha256": before, "visible_tensor_count": len(visible),
                "visible_state_elements": sum(value.numel() for value in visible.values()),
                "query_sha256": state_digest({key: bundle[key] for key in ("images", "probabilities")}),
            }
    return bundles


def checked_holdout(model, saved, images, probabilities):
    """在统一 CPU 条件下评分，同时保留训练时的留出记录。"""
    from autopaper.experiments.E0071.b import measure

    final = saved["summary"]["final"]
    agreement = final["holdout_teacher_top1_agreement"]
    mse = final["holdout_centered_logp_mse"]
    matching = round(agreement * len(images))
    require(0 <= matching <= len(images) and math.isclose(agreement, matching / len(images), abs_tol=1e-8)
            and math.isfinite(mse) and mse >= 0, "末步留出指标不是有效的一致计数和 MSE。")
    cpu = measure(model, images, probabilities)
    return {
        "holdout_agreement_count": matching,
        "holdout_centered_logp_mse": mse,
        "cpu_holdout_agreement_count": round(cpu["holdout_teacher_top1_agreement"] * len(images)),
        "cpu_holdout_centered_logp_mse": cpu["holdout_centered_logp_mse"],
    }


def checkpoints(check_time):
    """仅从可信训练端点评分或读取权重，锁定每个候选的身份与选择。"""
    from autopaper.experiments.E0071 import b as reference
    from autopaper.experiments.E0071.release_probe import checked_teacher
    from autopaper.experiments.E0072 import b_model
    from autopaper.experiments.E0072.prepare import NEW_WEIGHT, SOURCE_PATH, checked_sources

    source_paths = {"old": SOURCE_PATH, "new": NEW_WEIGHT}
    checksums = {teacher: file_digest(path) for teacher, path in source_paths.items()}
    images, sources = checked_sources()
    _, new_digest = checked_teacher()
    require(new_digest == state_digest(sources["new"][0]), "新 A 与 E0071 冻结 BN 末态不符。")
    bundles = checked_bundles(images, sources)
    fit, held = split_indices()
    require(fit.shape == (400,) and held.shape == (100,)
            and torch.equal(torch.cat((fit, held)).sort().values, torch.arange(500)),
            "固定 400/100 查询划分未隔离。")
    fit_rows = set(fit.tolist())
    orders = {}
    for seed in SEEDS:
        batches = reference.batches_for(load_config(seed=seed, b_ratio="0.01"), fit)
        require(len(batches) == 1000 and all(set(batch.tolist()) <= fit_rows for batch in batches),
                f"训练批次包含非拟合行：seed {seed}")
        for steps in (800, 1000):
            orders[seed, steps] = state_digest({str(step): batch for step, batch in enumerate(batches[:steps], 1)})

    records = []
    blackbox_initial = {}
    for teacher in TEACHERS:
        state, probabilities = sources[teacher]
        require(file_digest(source_paths[teacher]) == checksums[teacher], f"A 源文件在复核中变化：{teacher}")
        records.append({"name": f"a/{teacher}", "teacher": teacher, "epoch": 69 if teacher == "old" else 100,
                        "selection": "historical_official_test" if teacher == "old" else "fixed_epoch",
                        "state_sha256": state_digest(state), "checkpoint_sha256": checksums[teacher]})
        held_images, held_probabilities = images[held], probabilities[held]
        for visibility in VISIBILITIES:
            for seed in SEEDS:
                condition_initial = {}
                for group, step in ENDPOINTS:
                    check_time()
                    args = teacher, visibility, seed, group, step
                    path = b_model.endpoint_path(*args)
                    before = file_digest(path)
                    model, saved = b_model.load_endpoint(*args)
                    require(file_digest(path) == before, f"B 检查点在复核中变化：{path}")
                    signature, history, summary = saved["signature"], saved["history"], saved["summary"]
                    reused = b_model.reused_endpoint(teacher, visibility, group)
                    require(reused == ((teacher, visibility) == ("new", "bnfc") and group != "joint_ce"),
                            f"E0071 复用范围不符：{path}")
                    identity = bundles[teacher, visibility]
                    schedule_end = 1000 if group == "strong" else 800
                    require(signature["query_sha256"] == identity["query_sha256"]
                            and signature["batch_order_sha256"] == orders[seed, schedule_end]
                            and signature["b_seed"] == seed and saved["step"] == step
                            and summary["status"] == "complete" and summary["steps_completed"] == step
                            and summary["final"] == history[-1] and summary["initial"] == history[0],
                            f"B 端点与查询、批序或轨迹不符：{path}")
                    initial_sha = signature["initial_state_sha256"]
                    if group != "strong":
                        previous = condition_initial.setdefault("joint", initial_sha)
                        require(initial_sha == previous, f"Joint CE 和 MSE 未共享同一初值：{path}")
                    if visibility == "blackbox":
                        previous = blackbox_initial.setdefault((seed, group), initial_sha)
                        require(initial_sha == previous, f"黑盒初始状态不应随教师改变：{path}")
                    convolution = {}
                    if group == "strong":
                        initial_key = ("convolution_displacement_from_release" if reused
                                       else "convolution_displacement_from_initial")
                        initial_conv = summary[initial_key]
                        if step == 800:
                            require(initial_conv["bitwise_equal_count"] == 20, f"冻结端点卷积改变：{path}")
                            frozen_history, frozen_signature = history, signature
                        else:
                            require(signature == frozen_signature and history[:len(frozen_history)] == frozen_history
                                    and summary["frozen"] == frozen_history[-1],
                                    f"强 B 解冻端点未续接冻结轨迹：{path}")
                            convolution["relative_to_frozen"] = summary["convolution_displacement_from_frozen"]
                        convolution["relative_to_initial"] = initial_conv
                    records.append({
                        "name": endpoint_name(*args), "teacher": teacher, "visibility": visibility,
                        "b_seed": seed, "group": group, "step": step, "architecture": signature["architecture"],
                        "state_sha256": saved["state_sha256"], "checkpoint_sha256": before, "reused_e0071": reused,
                        "initial_state_sha256": initial_sha, "batch_order_sha256": orders[seed, schedule_end],
                        **checked_holdout(model, saved, held_images, held_probabilities),
                        **({"convolutions": convolution} if convolution else {}),
                    })
                    del model, saved
    require(len(records) == len({row["name"] for row in records}) == 74
            and sum(row.get("reused_e0071", False) for row in records) == 9, "端点数量或复用数量不符。")
    students = [row for row in records if "b_seed" in row]
    selections = select_models(students)
    cpu_choices = select_models(students, cpu=True)
    changed = [cpu_row for gpu_row, cpu_row in zip(selections, cpu_choices) if gpu_row != cpu_row]
    return {
        "records": records, "selections": selections,
        "cpu_selection_differences": {"changed_conditions": len(changed), "cpu_alternatives": changed},
        "bundles": {f"{teacher}/{visibility}": bundle for (teacher, visibility), bundle in bundles.items()},
        "query_partition_sha256": state_digest({"fit": fit, "held": held}),
        "query_fit_count": 400, "query_holdout_count": 100,
        "selection_scoring": "checkpoint_recorded_cuda_training_endpoint_holdout",
        "selection_priority": ["higher_query_agreement_count", "lower_query_centered_logp_mse",
                               "blackbox_on_equal_scores_when_allowed", "joint_mse_800", "joint_ce_800",
                               "strong_800", "strong_1000"],
        "test_count": TEST_COUNT, "batch_size": BATCH_SIZE, "test_order": "official_file_order",
        "evaluator_sha256": file_digest(Path(__file__)),
    }


def read_json(path):
    return json.loads(path.read_text())


def verified_manifest(check_time, *, create=False):
    current = checkpoints(check_time)
    if MANIFEST.is_file():
        require(read_json(MANIFEST) == current, "已有锁定清单与当前端点、输入或留出选择不一致。")
    else:
        require(create, "尚未生成锁定清单，请先执行 --lock-only。")
        save_json(MANIFEST, current)
    return current


def check_progress(manifest, progress):
    counts = progress["correct"]
    names = [row["name"] for row in manifest["records"]]
    sha = progress["test_sha256"]
    require(progress["manifest_sha256"] == json_digest(manifest) and type(counts) is dict
            and set(counts) == set(names[:len(counts)])
            and all(type(count) is int and 0 <= count <= TEST_COUNT for count in counts.values())
            and type(sha) is str and len(sha) == 64 and all(char in "0123456789abcdef" for char in sha),
            "终评进度或恢复清单不符。")


def read_progress(manifest):
    if not PROGRESS.is_file():
        return None
    progress = read_json(PROGRESS)
    check_progress(manifest, progress)
    return progress


def compare_e0071(manifest, correct):
    """复测完成后核对九个复用端点及同一新 A 的 E0071 正确张数。"""
    source = read_json(E0071_REPORT)
    require(source["manifest"]["test_count"] == TEST_COUNT and source["manifest"]["batch_size"] == BATCH_SIZE,
            "E0071 旧报告使用的终评样本数或批大小不同。")
    old_rows = {row["name"]: row for row in source["results"]}
    prefixes = {("joint_mse", 800): "joint_800", ("strong", 800): "strong_frozen_800",
                ("strong", 1000): "strong_unfrozen_1000"}
    checks = {}
    for row in manifest["records"]:
        if row.get("reused_e0071"):
            old_name = f"{prefixes[row['group'], row['step']]}_seed_{row['b_seed']}"
        elif row["name"] == "a/new":
            old_name = "a_clean"
        else:
            continue
        old = old_rows[old_name]
        result = correct[row["name"]]
        require(old["state_sha256"] == row["state_sha256"] and old["total"] == TEST_COUNT
                and type(old["correct"]) is int and 0 <= old["correct"] <= TEST_COUNT,
                f"复测端点与 E0071 已公布端点不符：{old_name}")
        checks[row["name"]] = {"e0071_correct": old["correct"], "e0072_correct": result,
                               "matches": old["correct"] == result}
    require(len(checks) == 10, "E0071 应复核九个 B 端点及一个 A 端点。")
    return {"endpoints": checks, "all_match": all(row["matches"] for row in checks.values())}


def load_locked_model(row):
    """单独重载已锁定模型，核验文件和状态字节。"""
    from autopaper.experiments.E0071.a_model import make_model
    from autopaper.experiments.E0072.b_model import endpoint_path, load_endpoint
    from autopaper.experiments.E0072.prepare import NEW_WEIGHT, SOURCE_PATH

    if "b_seed" in row:
        args = tuple(row[key] for key in ("teacher", "visibility", "b_seed", "group", "step"))
        path = endpoint_path(*args)
        require(file_digest(path) == row["checkpoint_sha256"], f"终评加载了不同检查点：{path}")
        model, _ = load_endpoint(*args)
    else:
        path = SOURCE_PATH if row["teacher"] == "old" else NEW_WEIGHT
        require(file_digest(path) == row["checkpoint_sha256"], f"终评加载了不同检查点：{path}")
        model = make_model()
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["state_dict"], strict=True)
    require(state_digest(model.state_dict()) == row["state_sha256"]
            and file_digest(path) == row["checkpoint_sha256"], f"终评权重偏离 CPU 锁定清单：{path}")
    return model.eval().requires_grad_(False)


def read_holdout(manifest):
    receipt = read_json(HOLDOUT)
    names = [row["name"] for row in manifest["records"] if "b_seed" in row]
    scores = receipt["scores"]
    require(receipt["manifest_sha256"] == json_digest(manifest) and list(scores) == names
            and receipt["seed"] == 42 and receipt["rows_per_endpoint"] == 100
            and all(type(row["agreement_count"]) is int and 0 <= row["agreement_count"] <= 100
                    and math.isfinite(row["centered_logp_mse"]) and row["centered_logp_mse"] >= 0
                    for row in scores.values()), "CUDA 留出复核与锁定清单不符。")
    return receipt


def holdout_drift(manifest, receipt):
    scores = receipt["scores"]
    differences = []
    max_mse_delta = 0.0
    for row in manifest["records"]:
        if "b_seed" not in row:
            continue
        observed = scores[row["name"]]
        agreement_delta = observed["agreement_count"] - row["holdout_agreement_count"]
        mse_delta = observed["centered_logp_mse"] - row["holdout_centered_logp_mse"]
        max_mse_delta = max(max_mse_delta, abs(mse_delta))
        if agreement_delta or not math.isclose(observed["centered_logp_mse"], row["holdout_centered_logp_mse"],
                                               rel_tol=5e-5, abs_tol=2e-6):
            differences.append({"name": row["name"], "agreement_count_delta": agreement_delta,
                                "centered_logp_mse_delta": mse_delta})
    return {"endpoint_count": len(scores), "different_endpoints": differences,
            "max_absolute_centered_logp_mse_delta": max_mse_delta}


@torch.inference_mode()
def verify_cuda_holdout(manifest, device, check_time):
    """在接触官方标签前用训练的相同测量函数复核所有留出端点。"""
    from autopaper.experiments.E0071.b import measure
    from autopaper.experiments.E0072.inputs import bundle_path, load_bundle

    device_name = torch.cuda.get_device_name(device)
    if HOLDOUT.is_file():
        receipt = read_holdout(manifest)
        require(receipt["device"] == device_name and receipt["torch_version"] == str(torch.__version__),
                "留出核验使用了不同的 CUDA 设备或 PyTorch 版本。")
        return receipt
    require(read_json(MANIFEST) == manifest, "CUDA 留出复核启动前未找到一致的锁定清单。")
    _, held = split_indices()
    current = None
    scores = {}
    for row in manifest["records"]:
        if "b_seed" not in row:
            continue
        check_time()
        condition = row["teacher"], row["visibility"]
        if condition != current:
            path = bundle_path(*condition)
            require(file_digest(path) == manifest["bundles"]["/".join(condition)]["file_sha256"],
                    f"CUDA 留出复核发现发布包变化：{path}")
            bundle = load_bundle(*condition)
            images, probabilities = (bundle[name][held].to(device) for name in ("images", "probabilities"))
            current = condition
        model = load_locked_model(row).to(device)
        measured = measure(model, images, probabilities)
        scores[row["name"]] = {
            "agreement_count": round(measured["holdout_teacher_top1_agreement"] * len(held)),
            "centered_logp_mse": measured["holdout_centered_logp_mse"],
        }
        del model
    save_json(HOLDOUT, {
        "manifest_sha256": json_digest(manifest), "seed": 42, "rows_per_endpoint": len(held),
        "device": device_name, "torch_version": str(torch.__version__), "scores": scores,
    })
    return read_holdout(manifest)


@torch.inference_mode()
def evaluate(manifest, device, check_time):
    require(read_json(MANIFEST) == manifest, "终评启动前的磁盘清单与 CPU 核验不一致。")
    read_holdout(manifest)
    progress = read_progress(manifest)
    if progress is not None and len(progress["correct"]) == len(manifest["records"]):
        return progress
    check_time()
    # 仅在清单与选择均已保存并核验后读取官方测试文件。
    raw = TRAIN_PATH.with_name("test").read_bytes()
    test_sha = hashlib.sha256(raw).hexdigest()
    if progress is None:
        progress = {"manifest_sha256": json_digest(manifest), "test_sha256": test_sha, "correct": {}}
    require(progress["test_sha256"] == test_sha, "恢复时官方测试文件已变化。")
    test = pickle.loads(raw, encoding="latin1")
    images = torch.from_numpy(test["data"]).reshape(-1, 3, 32, 32)
    labels = torch.tensor(test["fine_labels"], dtype=torch.long)
    require(images.dtype == torch.uint8 and images.shape == (TEST_COUNT, 3, 32, 32)
            and labels.shape == (TEST_COUNT,) and bool(((labels >= 0) & (labels < 100)).all()),
            "官方测试样本数或张量格式不符。")
    del test, raw
    images, labels = normalize(images.to(device)), labels.to(device)
    for row in manifest["records"][len(progress["correct"]):]:
        check_time()
        model = load_locked_model(row).to(device)
        correct = torch.zeros((), dtype=torch.long, device=device)
        finite = torch.ones((), dtype=torch.bool, device=device)
        for start in range(0, TEST_COUNT, BATCH_SIZE):
            check_time()
            batch = images[start:start + BATCH_SIZE]
            targets = labels[start:start + BATCH_SIZE]
            logits = model(batch)
            finite.logical_and_(torch.isfinite(logits).all())
            correct.add_(logits.argmax(1).eq(targets).sum())
        require(bool(finite), f"终评输出含非有限值：{row['name']}")
        progress["correct"][row["name"]] = int(correct)
        save_json(PROGRESS, progress)
        print(f"终评 {len(progress['correct'])}/{len(manifest['records'])}，{row['name']}", flush=True)
        del model
    return progress


def verify_report(manifest):
    document = read_json(REPORT)
    progress = {"manifest_sha256": document["manifest_sha256"], "test_sha256": document["test_sha256"],
                "correct": {row["name"]: row["correct"] for row in document["results"]}}
    check_progress(manifest, progress)
    require(len(progress["correct"]) == len(manifest["records"]), "已有官方报告缺少端点。")
    comparison = compare_e0071(manifest, progress["correct"])
    require(document == final_document(manifest, progress, comparison, read_holdout(manifest)),
            "已有报告的正确张数、固定选择或聚合表与锁定清单不符。")
    return comparison


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--lock-only", action="store_true", help="仅用 CPU 核验并落盘清单")
    mode.add_argument("--verify-holdout", action="store_true", help="核验锁定清单并复算 CUDA 查询留出指标")
    mode.add_argument("--verify-only", action="store_true", help="仅用 CPU 独立核验清单与已有报告")
    parser.add_argument("--max-seconds", type=float, default=3600)
    args = parser.parse_args()
    if not math.isfinite(args.max_seconds) or args.max_seconds <= 0:
        parser.error("墙钟额度必须是有限正数。")

    def check_time():
        if time.monotonic() - started >= args.max_seconds:
            raise TimeoutError("达到本次墙钟额度。")

    torch.set_num_threads(4)
    try:
        if args.verify_only:
            manifest = verified_manifest(check_time)
            read_progress(manifest)
            if HOLDOUT.is_file():
                read_holdout(manifest)
            if REPORT.is_file():
                comparison = verify_report(manifest)
                print(f"CPU 已复核报告与锁定清单。E0071 正确张数全部复现：{comparison['all_match']}", flush=True)
            else:
                print("CPU 已复核 74 个端点和预定选择。官方终评待执行。", flush=True)
            return 0
        CACHE.mkdir(parents=True, exist_ok=True)
        with (CACHE / "E0001.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            manifest = verified_manifest(check_time, create=True)
            print(f"锁定清单 {json_digest(manifest)}，共 {len(manifest['records'])} 项。", flush=True)
            if args.lock_only:
                return 0
            if args.verify_holdout or not REPORT.is_file():
                check_time()
                seed_training(load_config(seed=42))
                device = torch.device("cuda")
                holdout = verify_cuda_holdout(manifest, device, check_time)
                drift = holdout_drift(manifest, holdout)
                print(f"CUDA 已复核 {drift['endpoint_count']} 个查询留出端点，"
                      f"{len(drift['different_endpoints'])} 个端点有数值差异。", flush=True)
                if args.verify_holdout:
                    return 0
                progress = evaluate(manifest, device, check_time)
                comparison = compare_e0071(manifest, progress["correct"])
                save_json(REPORT, final_document(manifest, progress, comparison, holdout))
            comparison = verify_report(manifest)
            PROGRESS.unlink(missing_ok=True)
            print(f"已核验官方报告。E0071 正确张数全部复现：{comparison['all_match']}", flush=True)
    except (OSError, ValueError, KeyError, KeyboardInterrupt) as error:
        print(f"终评中止。{error}", file=sys.stderr, flush=True)
        return 2
    finally:
        print(f"run_elapsed_seconds={time.monotonic() - started:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
