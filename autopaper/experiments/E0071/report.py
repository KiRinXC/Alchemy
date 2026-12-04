"""预检并锁定 E0071 的 12 个端点，统一报告官方测试聚合结果。"""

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
from torch import nn

from autopaper.experiments.E0001.run import CACHE, seed_training
from autopaper.experiments.E0071 import b
from autopaper.experiments.E0071.a_model import TRAIN_PATH, StrippedModel, load_train, normalize
from autopaper.experiments.E0071.b_model import SignedBN, build_student, convolution_weights, load_checkpoint
from autopaper.experiments.E0071.release import RELEASE, load_release, require, split_indices
from autopaper.experiments.E0071.release_probe import (
    A_DIR, BATCH_SIZE, PROBE, checked_pair, checked_teacher, file_digest, load_probe, validation_split,
)
from autopaper.src.combination_training import state_digest
from config import load_config

REPORT = HERE / "results/official_report.json"
PROGRESS = CACHE / "E0071_official_progress.json"
TEST_COUNT = 10_000
SEEDS = (42, 1, 2)
B_ENDPOINTS = (("joint", "last", "joint_800", 800),
               ("strong", "frozen", "strong_frozen_800", 800),
               ("strong", "last", "strong_unfrozen_1000", 1000))


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def protected_size(model):
    """按原生参数及 BN 缓冲区的实际张量大小统计。"""
    bn = [layer for layer in model.modules() if isinstance(layer, nn.BatchNorm2d)]
    affine = [parameter for layer in bn for parameter in layer.parameters()]
    head = list(model.last_linear.parameters())
    params = list(model.parameters())
    buffers = [buffer for layer in bn for buffer in layer.buffers()]

    def count(tensors):
        return sum(tensor.numel() for tensor in tensors)

    def nbytes(tensors):
        return sum(tensor.numel() * tensor.element_size() for tensor in tensors)

    private = affine + head
    total_state_bytes = nbytes(list(model.state_dict().values()))
    private_bytes = nbytes(private + buffers)
    return {
        "bn_layers": len(bn), "private_bn_affine_parameters": count(affine), "private_fc_parameters": count(head),
        "private_parameters": count(private), "all_native_parameters": count(params),
        "private_parameters_pct": 100 * count(private) / count(params),
        "private_bn_buffer_values": count(buffers),
        "private_bn_running_moment_values": count([value for value in buffers if value.is_floating_point()]),
        "private_bn_counter_values": count([value for value in buffers if not value.is_floating_point()]),
        "private_bn_buffer_bytes": nbytes(buffers), "private_state_bytes": private_bytes,
        "all_native_state_bytes": total_state_bytes, "private_state_bytes_pct": 100 * private_bytes / total_state_bytes,
    }


def record(name, path, digest, **fields):
    return {"name": name, "checkpoint": str(path.relative_to(HERE)), "state_sha256": digest, **fields}


def checked_b(seed, bundle, fit, hold):
    config = load_config(seed=seed, b_ratio="0.01")
    released = bundle["conv_weights"]
    batches = b.batches_for(config, fit)
    fit_values = set(fit.tolist())
    require(len(batches) == 1000 and not (fit_values & set(hold.tolist()))
            and all(0 < len(batch) <= BATCH_SIZE and set(batch.tolist()) <= fit_values for batch in batches),
            f"B seed {seed} 的训练批次含留出图或长度不符。")
    signatures = {
        group: b.signature_for(group, config, bundle, batches[:total],
                               build_student(group, seed, released).state_dict())
        for group, total in (("joint", 800), ("strong", 1000))
    }
    models, rows = {}, []
    frozen_saved = None
    for group, filename, group_name, step in B_ENDPOINTS:
        path = HERE / "results" / f"b_seed_{seed}" / group / "weights" / f"{filename}.pth"
        model, saved = load_checkpoint(path)
        require(saved["signature"] == signatures[group] and saved["step"] == step,
                f"B 训练设置、发布包或固定步数不符：{path}")
        history, summary = saved["history"], saved["summary"]
        require([row["step"] for row in history] == list(range(0, step + 1, b.SCORE_EVERY))
                and summary["status"] == "complete" and summary["steps_completed"] == step
                and summary["initial"] == history[0] and summary["final"] == history[-1],
                f"B 训练记录与固定端点不符：{path}")
        conv = convolution_weights(model)
        require(conv.keys() == released.keys(), f"B 卷积键不符：{path}")
        displacement = b.convolution_displacement(conv, released)
        require(displacement == summary["convolution_displacement_from_release"], f"B 卷积位移不符：{path}")
        if group_name == "strong_frozen_800":
            require(displacement["bitwise_equal_count"] == 20, f"冻结末态修改了公开卷积：{path}")
            frozen_saved = saved
        if group_name == "strong_unfrozen_1000":
            frozen_conv = {key: frozen_saved["state_dict"][key] for key in released}
            require(history[:len(frozen_saved["history"])] == frozen_saved["history"]
                    and summary["frozen"] == frozen_saved["summary"]["final"]
                    and b.convolution_displacement(conv, frozen_conv) == summary["convolution_displacement_from_frozen"],
                    f"解冻末态与冻结端点的轨迹不符：{path}")
        name = f"{group_name}_seed_{seed}"
        rows.append(record(name, path, saved["state_sha256"], b_seed=seed, group=group_name, step=step,
                           architecture=saved["signature"]["architecture"], convolution_displacement=displacement))
        models[name] = model.eval().requires_grad_(False)
    return models, rows


def bn_gate_agreement(teacher, student):
    """按 BN 模块名比较门的分支偏好与合法 A 仿射的符号，仅汇总计数。"""
    gammas = {name: layer.weight for name, layer in teacher.named_modules() if isinstance(layer, nn.BatchNorm2d)}
    gates = {name: layer.gate for name, layer in student.named_modules() if isinstance(layer, SignedBN)}
    require(len(gammas) == 20 and gammas.keys() == gates.keys(), "符号诊断的 A 与 B 的 BN 模块名不匹配。")
    matching = total = a_zero = gate_tie = both_zero = 0
    for name, gamma in gammas.items():
        gate = gates[name]
        require(gamma.shape == gate.shape and bool(torch.isfinite(gamma).all() and torch.isfinite(gate).all()),
                f"符号诊断的 BN 形状或数值不符：{name}")
        unsigned, tied = gamma == 0, gate == 0
        matching += int((~unsigned & ~tied & (gamma.sign() == gate.sign())).sum())
        total += gamma.numel()
        a_zero += int(unsigned.sum())
        gate_tie += int(tied.sum())
        both_zero += int((unsigned & tied).sum())
    zero_or_tie = a_zero + gate_tie - both_zero
    return {
        "matching_channels": matching, "effective_channels": total - zero_or_tie, "total_channels": total,
        "a_gamma_zero_channels": a_zero, "b_gate_tie_channels": gate_tie,
        "both_zero_channels": both_zero, "zero_or_tie_channels": zero_or_tie,
    }


def freeze_manifest():
    """在 CPU 锁定全部端点与数据配对，此阶段不打开官方测试文件。"""
    teacher, teacher_sha = checked_teacher()
    bundle = load_release()
    train_images, labels = load_train()
    checked_pair(bundle, teacher, teacher_sha, train_images)
    probe = load_probe(teacher_sha)
    fit, held = validation_split(labels)
    require(probe["diagnostic"]["validation_split_sha256"] == state_digest({"fit": fit, "held": held}),
            "私有探针的分层划分指纹不符。")
    del train_images, labels
    a_path = A_DIR / "last.pth"
    rows = [record("a_clean", a_path, teacher_sha), record("a_stripped_a_head", a_path, teacher_sha),
            record("a_stripped_linear_probe", PROBE, probe["sha256"], backbone_state_sha256=teacher_sha)]
    models = {}
    fit, hold = split_indices()
    for seed in SEEDS:
        seed_models, seed_rows = checked_b(seed, bundle, fit, hold)
        models.update(seed_models)
        rows.extend(seed_rows)
    require(len(rows) == 12, "预期 12 个固定测试端点。")
    public_initial = build_student("strong", 42, bundle["conv_weights"])
    gate_agreement = {"public_initial_seed_42": bn_gate_agreement(teacher, public_initial)}
    for row in rows:
        if row.get("group") in ("strong_frozen_800", "strong_unfrozen_1000"):
            gate_agreement[row["name"]] = bn_gate_agreement(teacher, models[row["name"]])
    manifest = {
        "records": rows, "test_count": TEST_COUNT, "batch_size": BATCH_SIZE,
        "test_order": "official_file_order", "test_tail_batch_size": TEST_COUNT % BATCH_SIZE,
        "stripped_bn": "stateless_unit_affine_current_batch_stats",
        "stripped_bn_transductive_batch_dependency": True,
        "query_partition_sha256": state_digest({"fit": fit, "held": hold}),
        "query_fit_rows": len(fit), "query_holdout_rows": len(hold),
        "release_sha256": file_digest(RELEASE), "release_metadata": bundle["metadata"],
        "evaluator_sha256": file_digest(Path(__file__)),
        "protected_size": protected_size(teacher), "probe_diagnostic": probe["diagnostic"],
        "bn_gate_sign_agreement": gate_agreement,
    }
    return manifest, teacher, probe["state_dict"], models


def checked_progress(manifest):
    if PROGRESS.is_file():
        progress = json.loads(PROGRESS.read_text())
        require(progress["manifest"] == manifest, "终评恢复清单与锁定端点不符。")
    else:
        progress = {"manifest": manifest, "processed": 0,
                    "correct": {row["name"]: 0 for row in manifest["records"]}, "stripped_entropy_sum": 0.0}
    validate_progress(manifest, progress)
    return progress


def validate_progress(manifest, progress):
    processed = progress["processed"]
    require(type(processed) is int and 0 <= processed <= TEST_COUNT
            and (processed == TEST_COUNT or processed % BATCH_SIZE == 0)
            and progress["correct"].keys() == {row["name"] for row in manifest["records"]}
            and all(type(value) is int and 0 <= value <= processed for value in progress["correct"].values())
            and 0 <= progress["stripped_entropy_sum"] <= processed * (math.log(100) + 1e-12), "终评聚合进度异常。")


def final_report(manifest, progress):
    counts = progress["correct"]
    require(progress["processed"] == TEST_COUNT, "终评尚未覆盖全部官方测试样本。")
    rows = [row | {"correct": counts[row["name"]], "total": TEST_COUNT,
                   "accuracy_pct": 100 * counts[row["name"]] / TEST_COUNT}
            for row in manifest["records"]]
    groups = {}
    for _, _, group, _ in B_ENDPOINTS:
        values = {str(row["b_seed"]): row["accuracy_pct"] for row in rows if row.get("group") == group}
        groups[group] = {"accuracy_pct_by_seed": values, "mean_accuracy_pct": mean(values.values())}
    return {"manifest_sha256": json_digest(manifest), "manifest": manifest, "results": rows,
            "b_seed_aggregates": groups, "strong_unfrozen_extra_steps": 200,
            "a_stripped_a_head_mean_entropy_nats": progress["stripped_entropy_sum"] / TEST_COUNT}


def verify_report(manifest):
    document = json.loads(REPORT.read_text())
    progress = {"processed": TEST_COUNT,
                "correct": {row["name"]: row["correct"] for row in document["results"]},
                "stripped_entropy_sum": document["a_stripped_a_head_mean_entropy_nats"] * TEST_COUNT}
    validate_progress(manifest, progress)
    regenerated = final_report(manifest, progress) | {
        "a_stripped_a_head_mean_entropy_nats": document["a_stripped_a_head_mean_entropy_nats"]
    }
    require(document == regenerated, "已有官方报告与固定清单不符。")


@torch.inference_mode()
def evaluate(manifest, teacher, probe, models, check_time):
    progress = checked_progress(manifest)
    if progress["processed"] == TEST_COUNT:
        return final_report(manifest, progress)
    save_json(PROGRESS, progress)
    check_time()
    seed_training(load_config(seed=42))
    device = torch.device("cuda")
    teacher.to(device)
    stripped = StrippedModel(teacher).train().to(device)
    probe = {name: value.to(device) for name, value in probe.items()}
    models = {name: model.to(device) for name, model in models.items()}
    # 只在端点、发布数据和恢复清单均锁定后打开官方测试标签。
    with TRAIN_PATH.with_name("test").open("rb") as stream:
        test = pickle.load(stream, encoding="latin1")
    images = torch.from_numpy(test["data"]).reshape(-1, 3, 32, 32)
    labels = torch.tensor(test["fine_labels"], dtype=torch.long)
    require(images.dtype == torch.uint8 and images.shape == (TEST_COUNT, 3, 32, 32)
            and labels.shape == (TEST_COUNT,) and bool(((labels >= 0) & (labels < 100)).all()),
            "官方测试文件的样本数或格式不符。")
    del test

    for start in range(progress["processed"], TEST_COUNT, BATCH_SIZE):
        check_time()
        batch = normalize(images[start:start + BATCH_SIZE].to(device))
        target = labels[start:start + BATCH_SIZE].to(device)
        feature, strip_logits = stripped(batch)
        scores = {
            "a_clean": teacher(batch),
            "a_stripped_a_head": strip_logits,
            "a_stripped_linear_probe": ((feature.double() - probe["mean"]) / probe["scale"])
            @ probe["weight"] + probe["bias"],
        }
        scores.update({name: model(batch) for name, model in models.items()})
        for name, logits in scores.items():
            require(bool(torch.isfinite(logits).all()), f"官方终评发现非有限输出：{name}")
            progress["correct"][name] += int((logits.argmax(1) == target).sum())
        logp = strip_logits.double().log_softmax(dim=1)
        progress["stripped_entropy_sum"] += float(-(logp.exp() * logp).sum())
        progress["processed"] = start + len(target)
        save_json(PROGRESS, progress)
    return final_report(manifest, progress)


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--max-seconds", type=float, default=320)
    args = parser.parse_args()
    if not math.isfinite(args.max_seconds) or args.max_seconds <= 0:
        parser.error("墙钟额度必须是有限正数。")

    def check_time():
        if time.monotonic() - started >= args.max_seconds:
            raise TimeoutError("达到本次墙钟额度。")

    torch.set_num_threads(4)
    if args.verify_only:
        manifest, *_ = freeze_manifest()
        checked_progress(manifest)
        if REPORT.is_file():
            verify_report(manifest)
        print(f"CPU 预检通过，已核验 {len(manifest['records'])} 个端点。清单 {json_digest(manifest)}", flush=True)
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE / "E0001.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest, teacher, probe, models = freeze_manifest()
        if not REPORT.is_file():
            result = evaluate(manifest, teacher, probe, models, check_time)
            save_json(REPORT, result)
        verify_report(manifest)
        PROGRESS.unlink(missing_ok=True)
        print(f"官方测试聚合报告已核验。{REPORT}", flush=True)


if __name__ == "__main__":
    main()
