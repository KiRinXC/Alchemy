"""交叉考察参数策略与 BatchNorm buffers 策略的 Top-k 训练。"""

from __future__ import annotations

import argparse
import copy
import csv
import fcntl
import importlib
import itertools
import json
import math
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

import tomli
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from config import load_config
from randomness import seed_everything, seed_worker, torch_generator

exp03 = importlib.import_module("exp.03_topk.train")
lab01 = importlib.import_module("lab.01_basecheck.train")
base = exp03.base
LAB = Path("lab/02_buffer/parameter_buffer")
compat = importlib.import_module("lab.02_buffer.parameter_buffer.compat")
PARAMETERS = ("public_frozen", "public_train", "victim_frozen", "victim_train")
BUFFERS = ("public_frozen", "public_update", "victim_frozen", "victim_update")
BASELINE = {"all_shield": ("public_train", "public_update"),
            "freeze": ("victim_frozen", "victim_update"),
            "joint": ("victim_train", "victim_update")}
ACCURACY_FIELDS = ("k", "parameter_policy", "buffer_policy", "group", "source", "status", "epochs_completed",
                   "failure_stage", "failure_epoch", "failure_batch", "failure_reason", *lab01.RECORD_FIELDS[2:], "gap_to_all_shield")
HISTORY_FIELDS = ("group", *exp03.HISTORY_FIELDS[2:])


class NumericalDivergence(RuntimeError):
    """固定训练协议下检测到非有限数值。"""

    def __init__(self, stage, batch=None):
        super().__init__(f"非有限数值：{stage}" + (f" batch {batch}" if batch else ""))
        self.stage = stage
        self.batch = batch

    def at_epoch(self, epoch):
        reason = "nonfinite_soft_cross_entropy" if self.stage == "training_loss" else "nonfinite_evaluation_logits"
        return {"stage": self.stage, "epoch": epoch, "batch": self.batch, "reason": reason}


def read_settings() -> tuple[dict, dict]:
    with (HERE / "config.toml").open("rb") as stream:
        settings = tomli.load(stream)
    expected = ("resnet18", "c100", 42, 42, 42, list(range(10, 16)), list(PARAMETERS), list(BUFFERS))
    names = ("model", "dataset", "a_seed", "b_seed", "query_seed", "k", "parameter_policies", "buffer_policies")
    if tuple(settings[name] for name in names) != expected:
        raise ValueError("Lab02 配置与固定实验矩阵不一致。")
    formal = exp03.read_settings(ROOT / lab01.EXP03 / "config.toml")
    if any(formal[name] != settings[name] for name in ("model", "dataset", "a_seed", "query_seed")):
        raise ValueError("Exp03 的模型、Victim 种子或查询种子与本实验不一致。")
    training_path = ROOT / formal["training_config"]
    training = exp03.read_training(training_path)
    if tuple(training[key] for key in ("epochs", "batch_size", "lr", "momentum", "weight_decay", "step_size", "gamma")) != (
        100, 64, 0.1, 0.5, 0.0005, 60, 0.1
    ):
        raise ValueError("Exp03 训练设置与本实验协议不一致。")
    settings.update({key: formal[key] for key in ("num_workers", "cpu_threads", "device", "victim", "training_config")})
    return settings, training


def batch_norm_layers(model):
    return [module for module in model.modules() if isinstance(module, nn.BatchNorm2d)]


def make_student(public, victim, protected, parameter_policy, buffer_policy):
    """分别拷贝参数和 BN buffers，并独立设置参数梯度开关。"""
    if parameter_policy not in PARAMETERS or buffer_policy not in BUFFERS:
        raise ValueError("未知参数或缓冲区策略。")
    model = copy.deepcopy(public)
    victim_parameters, victim_buffers = dict(victim.named_parameters()), dict(victim.named_buffers())
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name not in protected and parameter_policy.startswith("victim_"):
                parameter.copy_(victim_parameters[name])
            parameter.requires_grad_(name in protected or parameter_policy.endswith("_train"))
        if buffer_policy.startswith("victim_"):
            for name, buffer in model.named_buffers():
                buffer.copy_(victim_buffers[name])
    return model


def freeze_batch_norm(model):
    for module in batch_norm_layers(model):
        module.eval()


def configure_train_mode(model, buffer_policy):
    model.train()
    if buffer_policy.endswith("_frozen"):
        freeze_batch_norm(model)


def train_epoch(model, loader, optimizer, device, buffer_policy):
    """沿用 Exp03 的训练循环，并记录非有限损失出现的批次。"""
    configure_train_mode(model, buffer_policy)
    total, count = 0.0, 0
    for batch, (images, probabilities) in enumerate(loader, 1):
        images, probabilities = images.to(device, non_blocking=True), probabilities.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = -(probabilities * nn.functional.log_softmax(logits, dim=1)).sum(dim=1).mean()
        if not torch.isfinite(loss):
            raise NumericalDivergence("training_loss", batch)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(images)
        count += len(images)
    return total / count


def plan(ks):
    """公共参数全部训练时，保护集合变化不影响状态和训练。"""
    cells = {(k, parameters, buffers): (None if parameters == "public_train" else k, parameters, buffers)
             for k, parameters, buffers in itertools.product(ks, PARAMETERS, BUFFERS)}
    groups = dict.fromkeys(cells.values())
    for group in groups:
        k, parameters, buffers = group
        for strategy, policies in BASELINE.items():
            if (parameters, buffers) == policies:
                groups[group] = (strategy, k)
    return cells, groups


def group_name(group):
    k, parameters, buffers = group
    return f"top_{k:02d}__{parameters}__{buffers}" if k is not None else f"all_k__{parameters}__{buffers}"


def check_initialization(public, victim, protected, cells, groups):
    """核对只有 BN buffers、16 种组合均正确，以及 Exp03 等价组和去重。"""
    expected_buffers = {f"{name}.{buffer}" for name, module in public.named_modules()
                        if isinstance(module, nn.BatchNorm2d)
                        for buffer in ("running_mean", "running_var", "num_batches_tracked")}
    buffers = dict(public.named_buffers())
    if buffers.keys() != expected_buffers or buffers.keys() != dict(victim.named_buffers()).keys():
        raise ValueError("模型 buffers 与预期的 BN running 状态不一致。")
    public_parameters, victim_parameters = dict(public.named_parameters()), dict(victim.named_parameters())
    public_train_refs = {policy: make_student(public, victim, set(), "public_train", policy) for policy in BUFFERS}
    for (k, parameters, buffer_policy), group in cells.items():
        student = make_student(public, victim, protected[k], parameters, buffer_policy)
        for name, parameter in student.named_parameters():
            use_public = name in protected[k] or parameters.startswith("public_")
            expected = (public_parameters if use_public else victim_parameters)[name]
            trainable = name in protected[k] or parameters.endswith("_train")
            if not torch.equal(parameter, expected) or parameter.requires_grad != trainable:
                raise ValueError(f"参数初始状态不符：{group} {name}")
        buffer_source = buffers if buffer_policy.startswith("public_") else dict(victim.named_buffers())
        if not lab01.same_state(dict(student.named_buffers()), buffer_source):
            raise ValueError(f"BN buffers 初始来源不符：{group}")
        configure_train_mode(student, buffer_policy)
        bn = batch_norm_layers(student)
        if not student.training or any(module.training != buffer_policy.endswith("_update") for module in bn):
            raise ValueError(f"训练模式不符：{group}")
        reference = None
        if groups[group]:
            strategy, _ = groups[group]
            reference = exp03.make_student(public, victim, protected[k], strategy)
        elif parameters == "public_train":
            reference = public_train_refs[buffer_policy]
        if reference is not None and (not lab01.same_state(student.state_dict(), reference.state_dict()) or
                                      [p.requires_grad for p in student.parameters()] !=
                                      [p.requires_grad for p in reference.parameters()]):
            raise ValueError(f"共享或复用组的完整训练起点不一致：{group}")


def protection_record(parameters, protected):
    count = sum(parameters[name].numel() for name in protected)
    return {"protected_parameters": count, "protected_ratio": count / sum(p.numel() for p in parameters.values()),
            "protected_tensors": ";".join(sorted(protected))}


def load_baselines(settings, training, b_config, public, inputs, protected):
    """核对 Exp03 的实际运行配置、初值、历史及保护集合。"""
    result_dir = ROOT / "results" / lab01.EXP03 / lab01.run_path(settings)
    weight_dir = ROOT / "weights" / lab01.EXP03 / lab01.run_path(settings)
    summary = json.loads((result_dir / "summary.json").read_text(encoding="utf-8"))
    progress = torch.load(weight_dir / "progress.pth", map_location="cpu", weights_only=True)
    source = progress["configuration"]
    public_path = weight_dir / "public_init.pth"
    expected = {
        "inputs": {**inputs, "public_init": exp03.identity(public_path)}, "training": training,
        "a_seed": settings["a_seed"], "b_seed": b_config.seed, "query_seed": settings["query_seed"],
        "b_ratio": b_config.ratio_name, "deterministic": b_config.deterministic,
        "head_seed": exp03.head_seed(settings, b_config), "rank_field": exp03.RANK_FIELD,
        "fixed_protected": sorted(exp03.FIXED_PROTECTED), "victim_accuracy": settings["victim"]["test_accuracy"],
        "train_transform": "cifar_test", "temperature": 1.0,
        "training_config_sha256": base.digest(ROOT / settings["training_config"]),
    }
    if any(source[key] != value for key, value in expected.items()) or any(
        source["settings"][key] != settings[key] for key in ("model", "dataset", "device", "num_workers", "cpu_threads")
    ) or not summary["scan_complete"] or summary["evaluation"] != lab01.EVALUATION or summary["inputs"] != expected["inputs"]:
        raise ValueError("Exp03 的实际训练协议、数据或模型输入与 Lab02 不一致。")
    if any(base.digest(ROOT / name) != digest for name, digest in source["code_sha256"].items()):
        raise ValueError("Exp03 保存的训练源码标识与当前实现不一致。")
    current_environment = base.digest(ROOT / "uv.lock")
    source_environment = source["environment_sha256"]
    # d1f8f5f 到 75dd4e8 的锁文件差异仅加入科研 PDF 工具及其分组，训练依赖条目完全相同。
    research_only_change = (
        "07a69bb2e1fbfc13159ca4cc5f3a4cbfa0cc1ad2d4e45d74aa2207557ee53c63",
        "19bd72b18a81067f5c6d8e611648ba8f6e4658a3d80c33099d8d7e3b27564814",
    )
    if source_environment != current_environment and (source_environment, current_environment) != research_only_change:
        raise ValueError("训练依赖锁文件与 Exp03 不一致，且不属于已核对的科研依赖变更。")
    saved_public = torch.load(public_path, map_location="cpu", weights_only=True)
    if not lab01.same_state(public.state_dict(), saved_public["state_dict"]):
        raise ValueError("B 公共初始化与 Exp03 不一致。")

    accuracy = lab01.read_rows(result_dir / "accuracy.tsv", lab01.RECORD_FIELDS, ("best_epoch", "protected_parameters"), "\t")
    history = lab01.read_rows(result_dir / "history.csv", exp03.HISTORY_FIELDS, ("epoch",))
    with (result_dir / "protection.tsv").open(newline="", encoding="utf-8") as stream:
        source_protection = {
            int(row["k"]) if row["k"] else None: row for row in csv.DictReader(stream, delimiter="\t")
        }
    parameters = dict(public.named_parameters())
    jobs = [("all_shield", None), *itertools.product(("freeze", "joint"), protected)]
    records, histories = {}, {}
    for group in jobs:
        _, k = group
        masks = protection_record(parameters, parameters if k is None else protected[k])
        matches = [row for row in accuracy if lab01.group_key(row) == group]
        rows = [row for row in history if lab01.group_key(row) == group]
        if len(matches) != 1 or matches != [row for row in progress["completed"] if lab01.group_key(row) == group] or (
            rows != [row for row in progress["history"] if lab01.group_key(row) == group]
        ) or source_protection[k]["protected_tensors"] != masks["protected_tensors"]:
            raise ValueError(f"Exp03 原始产物与组进度不符：{group}。")
        lab01.check_group(matches[0], rows, training, masks)
        records[group] = matches[0]
        histories[group] = rows
    all_shield = records["all_shield", None]
    if (all_shield["best_accuracy"], all_shield["final_accuracy"]) != (
        summary["all_shield_accuracy"], summary["all_shield_final_accuracy"]
    ):
        raise ValueError("Exp03 的 All-Shield 摘要与实际记录不符。")
    sources = {name: exp03.identity(result_dir / name) for name in ("accuracy.tsv", "history.csv", "protection.tsv", "summary.json")}
    sources.update({name: exp03.identity(weight_dir / name) for name in ("progress.pth", "public_init.pth")})
    names = {exp03.group_name(*group) for group in jobs}
    checkpoints = [path for path in summary["checkpoints"] if Path(path).name.rsplit(".", 2)[0] in names]
    for path in checkpoints:
        if not (ROOT / path).is_file():
            raise FileNotFoundError(f"Exp03 摘要引用的权重不存在：{path}")
    environments = {"source": source_environment, "current": current_environment}
    return records, histories, sources, checkpoints, environments


def make_loader(cached, settings, training, b_config, device):
    return DataLoader(TensorDataset(cached["images"], cached["probabilities"]), batch_size=training["batch_size"],
                      shuffle=True, num_workers=settings["num_workers"], worker_init_fn=seed_worker,
                      generator=torch_generator(b_config), pin_memory=device.type == "cuda",
                      drop_last=False, persistent_workers=False)


def make_optimizer(model, training):
    return torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=training["lr"],
                           momentum=training["momentum"], weight_decay=training["weight_decay"])


def cpu_state(model):
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


def evaluate(model, evaluation, batch_size, buffer_policy, stage="test_logits"):
    try:
        return exp03.evaluate(model, *evaluation, batch_size)
    except RuntimeError as error:
        if str(error) != "评测输出包含非有限值。":
            raise
        raise NumericalDivergence(stage) from error
    finally:
        if model.training and buffer_policy.endswith("_frozen"):
            freeze_batch_norm(model)


def train_group(group, public, victim, protected, cached, evaluation, b_config, run_config, weights):
    """按正式 Exp03 的初评、软标签训练及每轮完整评测顺序运行。"""
    settings, training = run_config["settings"], run_config["training"]
    k, parameter_policy, buffer_policy = group
    label = group_name(group)
    seed_everything(b_config)
    device = torch.device(settings["device"])
    model = make_student(public, victim, protected, parameter_policy, buffer_policy).to(device)
    loader = make_loader(cached, settings, training, b_config, device)
    optimizer = make_optimizer(model, training)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=training["step_size"], gamma=training["gamma"])
    try:
        initial = evaluate(model, evaluation, training["batch_size"], buffer_policy, "initial_logits")
    except NumericalDivergence as error:
        return {"initial_accuracy": None, "best_accuracy": None, "best_epoch": None, "final_accuracy": None,
                "status": "diverged", "failure": error.at_epoch(0)}, []
    print(f"{label}：初始准确率 {initial:.2f}%。", flush=True)
    history, best, failure = [], (-1.0, 0), None
    for epoch in range(1, training["epochs"] + 1):
        started = time.monotonic()
        lr = optimizer.param_groups[0]["lr"]
        try:
            loss = train_epoch(model, loader, optimizer, device, buffer_policy)
            accuracy = evaluate(model, evaluation, training["batch_size"], buffer_policy)
        except NumericalDivergence as error:
            failure = error.at_epoch(epoch)
            break
        if (accuracy, epoch) > best:
            best = (accuracy, epoch)
            best_state = cpu_state(model)
        scheduler.step()
        history.append({"group": label, "epoch": epoch, "lr": lr, "train_loss": loss,
                        "test_accuracy": accuracy, "seconds": time.monotonic() - started})
        if epoch == 1 or epoch % 10 == 0 or epoch == training["epochs"]:
            print(f"  {label} {epoch:03d}/{training['epochs']}：loss={loss:.6f}，test={accuracy:.2f}%，"
                  f"best={best[0]:.2f}%@{best[1]}", flush=True)
    record = {"initial_accuracy": initial, "best_accuracy": best[0] if history else None,
              "best_epoch": best[1] if history else None, "final_accuracy": None if failure else history[-1]["test_accuracy"],
              "status": "diverged" if failure else "complete", "failure": failure}
    metadata = {"config": run_config, "group": label, "k": k, "parameter_policy": parameter_policy,
                "buffer_policy": buffer_policy, "protected": sorted(protected), **record}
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
            **metadata, "state_dict": cpu_state(model), "epoch": training["epochs"], "selection": "last_epoch"})
    return record, history


def check_completed(label, record, history, training):
    """校验恢复的历史连续性及最佳与末轮摘要。"""
    failure = record["failure"]
    initial = record["initial_accuracy"]
    if failure:
        epoch, stage, batch = (failure[key] for key in ("epoch", "stage", "batch"))
        if record["status"] != "diverged" or record["final_accuracy"] is not None:
            raise ValueError(f"发散状态不符：{label}")
        if not ((stage == "initial_logits" and epoch == 0 and not history and initial is None and batch is None)
                or (stage in {"training_loss", "test_logits"} and epoch == len(history) + 1
                    and epoch <= training["epochs"] and initial is not None and 0 <= initial <= 100
                    and ((stage == "training_loss" and type(batch) is int and batch >= 1)
                         or (stage == "test_logits" and batch is None)))):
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


def write_results(results, cells, groups, progress, baselines, parameters, protected, inputs, baseline_sources,
                  checkpoints, environments):
    records, histories = baselines
    rows, history = [], []
    blackbox = records["all_shield", None]["best_accuracy"]
    for (k, parameter_policy, buffer_policy), group in cells.items():
        source = groups[group]
        label = group_name(group)
        record = records[source] if source else progress.get(label, {}).get("record")
        if record is None:
            continue
        protection = protection_record(parameters, protected[k])
        status = record.get("status", "complete")
        failure = record.get("failure") or {}
        metrics = {key: record[key] if status == "complete" else None
                   for key in ("best_accuracy", "best_epoch", "final_accuracy")}
        gap = round(record["best_accuracy"] - blackbox, 6) if status == "complete" else None
        rows.append({"k": k, "parameter_policy": parameter_policy, "buffer_policy": buffer_policy,
                     "group": label, "source": "exp/03_topk" if source else str(LAB), "status": status,
                     "epochs_completed": len(histories[source] if source else progress[label]["history"]),
                     **{f"failure_{key}": failure.get(key) for key in ("stage", "epoch", "batch", "reason")},
                     "initial_accuracy": record["initial_accuracy"], **metrics,
                     **{key: protection[key] for key in ("protected_parameters", "protected_ratio")},
                     "gap_to_all_shield": gap})
    for group, source in groups.items():
        label = group_name(group)
        if source:
            history.extend({"group": label, **{key: row[key] for key in HISTORY_FIELDS[1:]}} for row in histories[source])
        elif label in progress:
            history.extend(progress[label]["history"])
    exp03.write_table(results / "accuracy.tsv", rows, ACCURACY_FIELDS, delimiter="\t")
    exp03.write_table(results / "history.csv", history, HISTORY_FIELDS)
    exp03.write_table(results / "protection.tsv", [
        {"k": k, **protection_record(parameters, names)} for k, names in protected.items()
    ], ("k", "protected_parameters", "protected_ratio", "protected_tensors"), delimiter="\t")
    failed = {}
    for label, saved in progress.items():
        record = saved["record"]
        if record["failure"]:
            failed[label] = {**record["failure"], "epochs_completed": len(saved["history"]),
                             "initial_accuracy": record["initial_accuracy"], "observed_best_accuracy": record["best_accuracy"],
                             "observed_best_epoch": record["best_epoch"]}
    summary = {
        "all_attempted": len(rows) == len(cells), "evaluation": lab01.EVALUATION,
        "matrix_cells": len(cells), "resolved_cells": len(rows), "unique_groups": len(groups),
        "completed_cells": sum(row["status"] == "complete" for row in rows),
        "diverged_cells": sum(row["status"] == "diverged" for row in rows),
        "reused_groups": len(records), "new_groups_completed": len(progress) - len(failed),
        "new_groups_diverged": len(failed), "divergences": failed, "inputs": inputs,
        "baseline_sources": baseline_sources, "baseline_checkpoints": checkpoints,
        "environment_sha256": environments,
        "baselines": [{**row, "group": group_name(group), "source_group": exp03.group_name(*source)}
                      for group, source in groups.items() if source for row in (records[source],)],
    }
    base.save_json(results / "summary.json", summary)
    return summary


def run_experiment(args, settings, training, b_config, public, victim, protected, cached, inputs, cells, groups, baseline):
    records, histories, sources, checkpoints, environments = baseline
    weights, results = (ROOT / parent / LAB / lab01.run_path(settings) for parent in ("weights", "results"))
    weights.mkdir(parents=True, exist_ok=True)
    directory = os.open(weights, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(directory, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("已有进程正在执行 Lab02。") from error
        if not args.resume and (any(weights.iterdir()) or results.exists() and any(results.iterdir())):
            raise FileExistsError("已有 Lab02 产物，请使用 --resume。")
        run_config = {"settings": settings, "training": training, "inputs": inputs, "baseline_sources": sources,
                      "deterministic": b_config.deterministic, "head_seed": exp03.head_seed(settings, b_config),
                      "evaluation": lab01.EVALUATION, "b_ratio": b_config.ratio_name,
                      "rank_field": exp03.RANK_FIELD, "fixed_protected": sorted(exp03.FIXED_PROTECTED),
                      "environment_sha256": environments,
                      "code_sha256": {name: base.digest(ROOT / name) for name in (
                          "config.py", "randomness.py", "models/build.py", "models/weights.py",
                          "exp/01_train_base/train.py", "exp/03_topk/train.py", "lab/01_basecheck/train.py",
                          str(LAB / "train.py"), str(LAB / "config.toml"), compat.PATH, settings["training_config"],
                      )}}
        progress_path = weights / "progress.pth"
        state = (torch.load(progress_path, map_location="cpu", weights_only=True) if progress_path.exists() else
                 {"configuration": run_config, "completed": {}})
        compat.check_configuration(state["configuration"], run_config)
        jobs = [group for group, source in groups.items() if source is None]
        progress = state["completed"]
        if list(progress) != [group_name(group) for group in jobs[:len(progress)]]:
            raise ValueError("已完成组与训练顺序不一致。")
        for label, saved in progress.items():
            check_completed(label, saved["record"], saved["history"], training)
            kinds = ("best", "last") if not saved["record"]["failure"] else ("best",) if saved["history"] else ()
            for kind in kinds:
                if not (weights / f"{label}.{kind}.pth").is_file():
                    raise FileNotFoundError(f"已完成组缺少 {kind} 权重：{label}")
        if len(progress) == len(jobs):
            print(f"已核验全部 {len(jobs)} 个训练组的进度与权重。", flush=True)
            return
        if torch.device(settings["device"]).type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("没有可用 CUDA 设备。")
        if not progress_path.exists():
            base.save_checkpoint(progress_path, state)
        parameters = dict(public.named_parameters())

        def publish():
            return write_results(results, cells, groups, progress, (records, histories), parameters,
                                 protected, inputs, sources, checkpoints, environments)

        summary = publish()
        device = torch.device(settings["device"])
        evaluation = exp03.load_evaluation(settings, device)
        victim_accuracy = exp03.evaluate(victim.to(device), *evaluation, training["batch_size"])
        victim.cpu()
        if not math.isclose(victim_accuracy, settings["victim"]["test_accuracy"], abs_tol=1e-9):
            raise ValueError("当前评测未复现 Victim 的准确率。")
        for index, group in enumerate(jobs[len(progress):], start=len(progress) + 1):
            label = group_name(group)
            print(f"[{index}/{len(jobs)}] {label}", flush=True)
            names = protected[group[0]] if group[0] is not None else set()
            record, history = train_group(group, public, victim, names, cached, evaluation, b_config, run_config, weights)
            check_completed(label, record, history, training)
            if record["failure"]:
                print(f"  {label} 数值发散：{record['failure']}，继续下一组。", flush=True)
            progress[label] = {"record": record, "history": history}
            state["configuration"] = run_config
            base.save_checkpoint(progress_path, state)
            summary = publish()
        for source in (*inputs.values(), *sources.values()):
            if base.digest(ROOT / source["path"]) != source["sha256"]:
                raise RuntimeError(f"运行期间输入发生变化：{source['path']}")
        plot = importlib.import_module("lab.02_buffer.parameter_buffer.plot")
        paths = plot.plot_results(results)
        print(f"已完成 {summary['completed_cells']} 个矩阵单元，{summary['diverged_cells']} 个发散，"
              f"绘制 {len(paths)} 张图。", flush=True)
    finally:
        os.close(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true", help="核对实验矩阵、初值及已有基线")
    modes.add_argument("--resume", action="store_true", help="跳过已完成组，从头重跑中断组")
    args = parser.parse_args()
    settings, training = read_settings()
    a_config, b_config, query_config = (load_config(seed=settings[key]) for key in ("a_seed", "b_seed", "query_seed"))
    torch.set_num_threads(settings["cpu_threads"])
    seed_everything(b_config)
    victim, rank, cached, inputs = lab01.load_inputs(settings, a_config, query_config)
    public = exp03.build_public(settings, b_config)
    protected = {k: exp03.protected_names(public, rank, k) for k in settings["k"]}
    cells, groups = plan(settings["k"])
    if (len(cells), len(groups), sum(source is not None for source in groups.values())) != (96, 76, 13):
        raise ValueError("矩阵分组或既有基线映射不符。")
    check_initialization(public, victim, protected, cells, groups)
    baseline = load_baselines(settings, training, b_config, public, inputs, protected)
    inputs["public_init"] = baseline[2]["public_init.pth"]
    inputs["official_test"] = exp03.identity(ROOT / "dataset/raw/c100/cifar-100-python/test")
    print(f"已核验 {len(cells)} 个矩阵单元、{len(groups)} 个独立组、{len(baseline[0])} 个 Exp03 基线。"
          f"需训练 {len(groups) - len(baseline[0])} 组，每组 {training['epochs']} 轮。", flush=True)
    if args.dry_run:
        return
    run_experiment(args, settings, training, b_config, public, victim, protected, cached, inputs, cells, groups, baseline)


if __name__ == "__main__":
    main()
