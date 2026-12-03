"""分别控制非 BN 参数及完整 BN 状态，在原作者排名上重新训练。"""

from __future__ import annotations

import argparse
import copy
import fcntl
import importlib
import math
import os
import sys
import time
from collections import Counter
from itertools import product
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

import tomli
import torch
from torch import nn

from config import load_config
from models.weights import WEIGHTS, WEIGHTS_ROOT
from randomness import preserve_rng_state, seed_everything

# 仅借用不读旧结果的训练工具和原始输入加载器。
shared = importlib.import_module("lab.02_buffer.parameter_buffer.train")
compat = shared.compat
exp03, lab01, base = shared.exp03, shared.lab01, shared.base
LAB = Path("lab/02_buffer/nonbn_bn")
POLICIES = ("public_frozen", "public_train", "finetuned_frozen", "finetuned_train")
BASELINES = {("public_train", "public_train"): "All-Shield", ("finetuned_train", "finetuned_train"): "TS Joint"}
RESULT_FIELDS = (
    "k", "nonbn_policy", "bn_policy", "group", "source", "baseline", "shared_group", "group_size",
    "status", "epochs_completed", "failure_stage", "failure_epoch", "failure_batch", "failure_reason",
    "initial_accuracy", "best_accuracy", "best_epoch", "final_accuracy",
    "protected_parameters", "protected_ratio", "gap_to_all_shield",
)


def read_settings():
    with (HERE / "config.toml").open("rb") as stream:
        settings = tomli.load(stream)
    training = settings.pop("training")
    if (settings["model"], settings["dataset"], settings["a_seed"], settings["b_seed"], settings["query_seed"],
            settings["k"], tuple(settings["policies"])) != (
        "resnet18", "c100", 42, 42, 42, list(range(10, 16)), POLICIES
    ):
        raise ValueError("配置与补充实验固定矩阵不一致。")
    expected = dict(epochs=100, batch_size=64, loss="soft_cross_entropy", optimizer="sgd", lr=0.1,
                    momentum=0.5, weight_decay=0.0005, scheduler="step", step_size=60, gamma=0.1)
    if training != expected or (
        settings["device"], settings["num_workers"], settings["cpu_threads"], settings["finetuned"]
    ) != ("cuda", 0, 2, {"epoch": 69, "test_accuracy": 61.72}):
        raise ValueError("配置与补充实验训练协议不一致。")
    return settings, training


def bn_names(model):
    """通过模块类型读取完整 BN 状态，包括下采样分支。"""
    affine, buffers = set(), set()
    for name, layer in model.named_modules():
        if isinstance(layer, nn.BatchNorm2d):
            if not layer.affine or not layer.track_running_stats:
                raise ValueError(f"BN 缺少仿射参数或运行统计：{name}")
            affine.update(f"{name}.{key}" for key, _ in layer.named_parameters(recurse=False))
            buffers.update(f"{name}.{key}" for key, _ in layer.named_buffers(recurse=False))
    if not affine or buffers != dict(model.named_buffers()).keys():
        raise ValueError("模型缓冲区应全部属于 BN。")
    return affine, buffers


def make_student(public, finetuned, protected, nonbn_policy, bn_policy):
    if nonbn_policy not in POLICIES or bn_policy not in POLICIES:
        raise ValueError("未知非 BN 或 BN 策略。")
    affine, _ = bn_names(public)
    if protected & affine or not protected <= dict(public.named_parameters()).keys():
        raise ValueError("保护集合必须由非 BN 参数组成。")
    model = copy.deepcopy(public)
    source_params = dict(finetuned.named_parameters())
    source_buffers = dict(finetuned.named_buffers())
    with torch.no_grad():
        for name, param in model.named_parameters():
            policy = bn_policy if name in affine else "public_train" if name in protected else nonbn_policy
            if policy.startswith("finetuned_"):
                param.copy_(source_params[name])
            param.requires_grad_(policy.endswith("_train"))
        if bn_policy.startswith("finetuned_"):
            for name, value in model.named_buffers():
                value.copy_(source_buffers[name])
    return model


def plan(ks):
    cells = {(k, nonbn, bn): (None if nonbn == "public_train" else k, nonbn, bn)
             for k, nonbn, bn in product(ks, POLICIES, POLICIES)}
    jobs = list(dict.fromkeys(cells.values()))
    all_shield = (None, "public_train", "public_train")
    jobs.remove(all_shield)
    return cells, [all_shield, *jobs]


def check_initialization(public, finetuned, protected, cells):
    affine, buffers = bn_names(public)
    if (affine, buffers) != bn_names(finetuned):
        raise ValueError("两个来源的 BN 结构不一致。")
    states = {"public": public.state_dict(), "finetuned": finetuned.state_dict()}
    refs = {bn: make_student(public, finetuned, set(), "public_train", bn) for bn in POLICIES}
    for (k, nonbn, bn), group in cells.items():
        model = make_student(public, finetuned, protected[k], nonbn, bn)
        for name, param in model.named_parameters():
            policy = bn if name in affine else "public_train" if name in protected[k] else nonbn
            if not torch.equal(param, states[policy.split("_")[0]][name]) or param.requires_grad != policy.endswith("_train"):
                raise ValueError(f"参数初值或梯度开关不符：{group} {name}")
        for name, buf in model.named_buffers():
            if not torch.equal(buf, states[bn.split("_")[0]][name]):
                raise ValueError(f"BN 初值不符：{group} {name}")
        shared.configure_train_mode(model, bn)
        if not model.training or any(layer.training != bn.endswith("_train") for layer in shared.batch_norm_layers(model)):
            raise ValueError(f"BN 训练模式不符：{group}")
        if nonbn == "public_train":
            ref = refs[bn]
            if not lab01.same_state(model.state_dict(), ref.state_dict()) or [
                p.requires_grad for p in model.parameters()
            ] != [p.requires_grad for p in ref.parameters()]:
                raise ValueError(f"共享组的初值与优化器参数集合不等价：{group}")


def evaluate(model, evaluation, batch_size, bn_policy, stage="test_logits"):
    """保存随机状态与模块模式，记录首个非有限评测批次。"""
    images, labels = evaluation
    batch_starts = range(0, len(labels), batch_size)
    finite = torch.empty(len(batch_starts), dtype=torch.bool, device=labels.device)
    correct = torch.zeros((), dtype=torch.int64, device=labels.device)
    was_training = model.training
    model.eval()
    try:
        with preserve_rng_state(), torch.inference_mode():
            for batch, start in enumerate(batch_starts):
                logits = model(images[start:start + batch_size])
                finite[batch] = torch.isfinite(logits).all()
                correct.add_(logits.argmax(dim=1).eq(labels[start:start + batch_size]).sum())
    finally:
        if was_training:
            shared.configure_train_mode(model, bn_policy)
        else:
            model.eval()
    invalid = (~finite).nonzero()
    if len(invalid):
        raise shared.NumericalDivergence(stage, int(invalid[0, 0]) + 1)
    return 100 * correct.item() / len(labels)


def train_group(group, public, finetuned, protected, cached, evaluation, b_config, run_config, weights):
    """按正式 Exp03 的初评、软标签训练及每轮完整评测顺序运行。"""
    settings, training = run_config["settings"], run_config["training"]
    k, nonbn_policy, bn_policy = group
    label = shared.group_name(group)
    seed_everything(b_config)
    device = torch.device(settings["device"])
    model = make_student(public, finetuned, protected, nonbn_policy, bn_policy).to(device)
    loader = shared.make_loader(cached, settings, training, b_config, device)
    optimizer = shared.make_optimizer(model, training)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=training["step_size"], gamma=training["gamma"])
    try:
        initial = evaluate(model, evaluation, training["batch_size"], bn_policy, "initial_logits")
    except shared.NumericalDivergence as error:
        return {"initial_accuracy": None, "best_accuracy": None, "best_epoch": None, "final_accuracy": None,
                "status": "diverged", "failure": error.at_epoch(0)}, []
    print(f"{label}：初始准确率 {initial:.2f}%。", flush=True)
    history, best, failure = [], (-1.0, 0), None
    for epoch in range(1, training["epochs"] + 1):
        started = time.monotonic()
        lr = optimizer.param_groups[0]["lr"]
        try:
            loss = shared.train_epoch(model, loader, optimizer, device, bn_policy)
            accuracy = evaluate(model, evaluation, training["batch_size"], bn_policy)
        except shared.NumericalDivergence as error:
            failure = error.at_epoch(epoch)
            break
        if (accuracy, epoch) > best:
            best = (accuracy, epoch)
            best_state = shared.cpu_state(model)
        scheduler.step()
        history.append({"group": label, "epoch": epoch, "lr": lr, "train_loss": loss,
                        "test_accuracy": accuracy, "seconds": time.monotonic() - started})
        if epoch == 1 or epoch % 10 == 0 or epoch == training["epochs"]:
            print(f"  {label} {epoch:03d}/{training['epochs']}：loss={loss:.6f}，test={accuracy:.2f}%，"
                  f"best={best[0]:.2f}%@{best[1]}", flush=True)
    record = {"initial_accuracy": initial, "best_accuracy": best[0] if history else None,
              "best_epoch": best[1] if history else None, "final_accuracy": None if failure else history[-1]["test_accuracy"],
              "status": "diverged" if failure else "complete", "failure": failure}
    metadata = {"config": run_config, "group": label, "k": k, "nonbn_policy": nonbn_policy,
                "bn_policy": bn_policy, "protected": sorted(protected), **record}
    if failure:
        metadata["observed_best_accuracy"] = metadata.pop("best_accuracy")
        metadata["observed_best_epoch"] = metadata.pop("best_epoch")
        metadata["epochs_completed"] = len(history)
    if history:
        selection = "incomplete_best_before_divergence" if failure else "best_test_accuracy_later_tie"
        base.save_checkpoint(weights / f"{label}.best.pth", {
            **metadata, "state_dict": best_state, "epoch": best[1], "selection": selection})
    if not failure:
        base.save_checkpoint(weights / f"{label}.last.pth", {
            **metadata, "state_dict": shared.cpu_state(model), "epoch": training["epochs"], "selection": "last_epoch"})
    return record, history


def check_completed(label, record, history, training):
    """校验恢复的历史连续性及最佳与末轮摘要。"""
    failure = record["failure"]
    initial = record["initial_accuracy"]
    if failure:
        epoch, stage, batch = (failure[key] for key in ("epoch", "stage", "batch"))
        valid_batch = type(batch) is int and batch >= 1
        if record["status"] != "diverged" or record["final_accuracy"] is not None:
            raise ValueError(f"发散状态不符：{label}")
        if not ((stage == "initial_logits" and epoch == 0 and not history and initial is None and valid_batch)
                or (stage in {"training_loss", "test_logits"} and epoch == len(history) + 1
                    and epoch <= training["epochs"] and initial is not None and 0 <= initial <= 100
                    and valid_batch)):
            raise ValueError(f"发散轮次或阶段与历史不符：{label}")
    elif (record["status"] != "complete" or len(history) != training["epochs"] or not 0 <= initial <= 100
          or record["final_accuracy"] != history[-1]["test_accuracy"]):
        raise ValueError(f"已完成组的历史或准确率摘要不符：{label}")
    for epoch, row in enumerate(history, 1):
        if row["group"] != label or row["epoch"] != epoch or not 0 <= row["test_accuracy"] <= 100 or not math.isclose(
            row["lr"], training["lr"] * training["gamma"] ** ((epoch - 1) // training["step_size"])
        ) or any(not math.isfinite(row[key]) or row[key] < 0 for key in ("train_loss", "seconds")):
            raise ValueError(f"历史数据不符：{label} 第 {epoch} 轮")
    best = max(((row["test_accuracy"], row["epoch"]) for row in history), default=(None, None))
    if best != (record["best_accuracy"], record["best_epoch"]):
        raise ValueError(f"历史准确率摘要不符：{label}")


def write_results(results, cells, jobs, progress, public, protected, inputs):
    params = dict(public.named_parameters())
    protection = {k: shared.protection_record(params, names) for k, names in protected.items()}
    row_counts = Counter(cells.values())
    all_shield_id = shared.group_name((None, "public_train", "public_train"))
    all_shield = progress.get(all_shield_id, {}).get("record", {})
    reference = all_shield.get("best_accuracy") if all_shield.get("status") == "complete" else None
    rows = []
    for (k, nonbn, bn), group in cells.items():
        label = shared.group_name(group)
        if label not in progress:
            continue
        saved = progress[label]
        record = saved["record"]
        completed = record["status"] == "complete"
        failure = record["failure"] or {}
        rows.append({
            "k": k, "nonbn_policy": nonbn, "bn_policy": bn, "group": label, "source": str(LAB),
            "baseline": BASELINES.get((nonbn, bn), ""), "shared_group": str(row_counts[group] > 1).lower(),
            "group_size": row_counts[group], "status": record["status"], "epochs_completed": len(saved["history"]),
            **{f"failure_{key}": failure.get(key) for key in ("stage", "epoch", "batch", "reason")},
            "initial_accuracy": record["initial_accuracy"],
            **{key: record[key] if completed else None for key in ("best_accuracy", "best_epoch", "final_accuracy")},
            **{key: protection[k][key] for key in ("protected_parameters", "protected_ratio")},
            "gap_to_all_shield": round(record["best_accuracy"] - reference, 6) if completed and reference is not None else None,
        })
    exp03.write_table(results / "results.csv", rows, RESULT_FIELDS)
    exp03.write_table(results / "history.csv", [row for saved in progress.values() for row in saved["history"]], shared.HISTORY_FIELDS)
    exp03.write_table(results / "protection.tsv", [{"k": k, **row} for k, row in protection.items()],
                      ("k", "protected_parameters", "protected_ratio", "protected_tensors"), delimiter="\t")
    failures = {}
    for label, saved in progress.items():
        record = saved["record"]
        if record["failure"]:
            failures[label] = {**record["failure"], "epochs_completed": len(saved["history"]),
                               "observed_best_accuracy": record["best_accuracy"], "observed_best_epoch": record["best_epoch"]}
    summary = {
        "all_attempted": len(progress) == len(jobs), "evaluation": lab01.EVALUATION,
        "matrix_cells": len(cells), "resolved_cells": len(rows), "unique_groups": len(jobs),
        "completed_cells": sum(row["status"] == "complete" for row in rows),
        "diverged_cells": sum(row["status"] == "diverged" for row in rows),
        "completed_groups": len(progress) - len(failures), "diverged_groups": len(failures),
        "divergences": failures, "inputs": inputs, "all_shield_best_accuracy": reference,
    }
    base.save_json(results / "summary.json", summary)
    return summary


def run_experiment(args, settings, training, b_config, public, finetuned, protected, cached, inputs, cells, jobs):
    weights, results = [ROOT / parent / LAB / lab01.run_path(settings) for parent in ("weights", "results")]
    weights.mkdir(parents=True, exist_ok=True)
    directory = os.open(weights, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(directory, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("已有进程正在运行补充实验。") from error
        if not args.resume and (any(weights.iterdir()) or results.exists() and any(results.iterdir())):
            raise FileExistsError("已有补充实验产物，请使用 --resume。")
        code = ("config.toml", "config.py", "randomness.py", "models/build.py", "models/weights.py",
                "exp/01_train_base/train.py", "exp/03_topk/train.py", "lab/01_basecheck/train.py",
                str(shared.LAB / "train.py"), compat.PATH, str(LAB / "train.py"), str(LAB / "config.toml"))
        run_config = {"settings": settings, "training": training, "inputs": inputs,
                      "deterministic": b_config.deterministic, "head_seed": exp03.head_seed(settings, b_config),
                      "evaluation": lab01.EVALUATION, "b_ratio": b_config.ratio_name,
                      "rank_field": exp03.RANK_FIELD, "fixed_protected": sorted(exp03.FIXED_PROTECTED),
                      "environment_sha256": base.digest(ROOT / "uv.lock"),
                      "code_sha256": {name: base.digest(ROOT / name) for name in code}}
        progress_path = weights / "progress.pth"
        state = (torch.load(progress_path, map_location="cpu", weights_only=True) if progress_path.exists() else
                 {"configuration": run_config, "completed": {}})
        compat.check_configuration(state["configuration"], run_config)
        progress = state["completed"]
        if list(progress) != [shared.group_name(group) for group in jobs[:len(progress)]]:
            raise ValueError("已终止的组与训练顺序不一致。")
        for label, saved in progress.items():
            check_completed(label, saved["record"], saved["history"], training)
            kinds = ("best", "last") if not saved["record"]["failure"] else ("best",) if saved["history"] else ()
            for kind in kinds:
                if not (weights / f"{label}.{kind}.pth").is_file():
                    raise FileNotFoundError(f"已终止的组缺少 {kind} 权重：{label}")
        if len(progress) == len(jobs):
            print(f"已核验全部 {len(jobs)} 个训练组的进度与权重。", flush=True)
            return
        if torch.device(settings["device"]).type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("没有可用 CUDA 设备。")
        if not progress_path.exists():
            base.save_checkpoint(progress_path, state)
        summary = write_results(results, cells, jobs, progress, public, protected, inputs)
        device = torch.device(settings["device"])
        evaluation = exp03.load_evaluation(settings, device)
        score = exp03.evaluate(finetuned.to(device), *evaluation, training["batch_size"])
        finetuned.cpu()
        if not math.isclose(score, settings["finetuned"]["test_accuracy"], abs_tol=1e-9):
            raise ValueError("微调模型准确率与协议不符。")
        for index, group in enumerate(jobs[len(progress):], start=len(progress) + 1):
            label = shared.group_name(group)
            print(f"[{index}/{len(jobs)}] {label}", flush=True)
            names = protected[group[0]] if group[0] is not None else set()
            record, history = train_group(group, public, finetuned, names, cached, evaluation, b_config, run_config, weights)
            check_completed(label, record, history, training)
            if record["failure"]:
                print(f"  {label} 数值发散：{record['failure']}，继续下一组。", flush=True)
            progress[label] = {"record": record, "history": history}
            state["configuration"] = run_config
            base.save_checkpoint(progress_path, state)
            summary = write_results(results, cells, jobs, progress, public, protected, inputs)
        for source in inputs.values():
            if base.digest(ROOT / source["path"]) != source["sha256"]:
                raise RuntimeError(f"运行期间输入发生变化：{source['path']}")
        report = importlib.import_module("lab.02_buffer.nonbn_bn.report")
        paths = report.report_results(results)
        print(f"已完成 {summary['completed_cells']} 个矩阵单元，{summary['diverged_cells']} 个发散，"
              f"绘制 {sum(path.suffix == '.png' for path in paths)} 张图。", flush=True)
    finally:
        os.close(directory)


def load_inputs(settings, a_config, query_config):
    # 兼容共享原始 A 检查点加载接口的旧字段名。
    finetuned, rank, cached, inputs = lab01.load_inputs(
        {**settings, "victim": settings["finetuned"]}, a_config, query_config
    )
    inputs["finetuned_checkpoint"] = inputs.pop("victim")
    inputs["pretrained"] = exp03.identity(WEIGHTS_ROOT / WEIGHTS[settings["model"]].filename)
    inputs["official_test"] = exp03.identity(ROOT / "dataset/raw/c100/cifar-100-python/test")
    return finetuned, rank, cached, inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true", help="在 CPU 核对原始输入、矩阵和初始化")
    modes.add_argument("--resume", action="store_true", help="跳过已终止的组，从头重跑中断组")
    args = parser.parse_args()
    settings, training = read_settings()
    a_config, b_config, query_config = (load_config(seed=settings[key]) for key in ("a_seed", "b_seed", "query_seed"))
    torch.set_num_threads(settings["cpu_threads"])
    seed_everything(b_config)
    finetuned, rank, cached, inputs = load_inputs(settings, a_config, query_config)
    public = exp03.build_public(settings, b_config)
    protected = {k: exp03.protected_names(public, rank, k) for k in settings["k"]}
    cells, jobs = plan(settings["k"])
    if (len(cells), len(jobs)) != (96, 76):
        raise ValueError("矩阵分组不符。")
    check_initialization(public, finetuned, protected, cells)
    print(f"已核验 {len(cells)} 个矩阵单元，需重新训练 {len(jobs)} 组，每组 {training['epochs']} 轮。", flush=True)
    if args.dry_run:
        return
    run_experiment(args, settings, training, b_config, public, finetuned, protected, cached, inputs, cells, jobs)


if __name__ == "__main__":
    main()
