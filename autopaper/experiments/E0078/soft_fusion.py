"""硬接口锁定后，按软接口原有留出规则比较三种软配方和三种硬配方。"""

import argparse
import csv
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parents[2]))

import tomli
import torch

from autopaper.experiments.E0071.report import json_digest, save_json
from autopaper.experiments.E0072.prepare import file_digest
from autopaper.experiments.E0078 import inputs, train
from autopaper.experiments.E0078.prepare import historical_paths
from autopaper.src.query_metrics import centered_logp_mse


RESULTS = HERE / "results"
HARD_LOCK = RESULTS / "hard_manifest.json"
SOFT_LOCK = RESULTS / "soft_fusion_manifest.json"


def read(path):
    return json.loads(path.read_text())


def held_scores(condition, locked, soft_bundle):
    """只对硬端点先前存下的学生输出补算原软接口平局指标。"""
    hard = inputs.load_bundle(condition)
    pos = hard["holdout_positions"]
    probabilities = soft_bundle["probabilities"].index_select(0, pos)
    classes = hard["teacher_class_ids"].index_select(0, pos)
    if (not torch.equal(probabilities.argmax(1), classes) or not torch.equal(soft_bundle["images"], hard["images"])
            or any(soft_bundle["metadata"][k] != hard["metadata"][k]
                   for k in ("teacher_sha256", "images_sha256", "visible_sha256"))):
        raise ValueError(f"{condition} 软、硬发布的来源不同")
    rows = []
    for row in locked:
        if row["condition"] != condition or row["status"] != "complete":
            continue
        path = train.endpoint_path(condition, row["b_seed"], row["method"], 4000)
        if file_digest(path) != row["checkpoint_sha256"]:
            raise ValueError("硬接口锁定后端点发生变化")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        z = payload["holdout_logits"]
        agree = int(z.argmax(1).eq(classes).sum())
        mse = float(centered_logp_mse(z, probabilities, eps=None))
        if (not math.isfinite(mse) or agree != row["holdout_agreement_count"]
                or payload["state_sha256"] != row["state_sha256"]
                or payload["holdout_logits_sha256"] != inputs.state_digest({"holdout_logits": z})):
            raise ValueError(f"{condition} 已存学生输出与硬接口清单冲突")
        rows.append({"name": "E0078::" + row["name"], "origin": "E0078", "source_name": row["name"],
                     "condition": condition, "b_seed": row["b_seed"], "method": row["method"],
                     "state_sha256": row["state_sha256"], "holdout_agreement_count": agree,
                     "holdout_centered_logp_mse": mse})
    return rows


def rank(rows, order, fallback):
    """沿用原软选法，在两项留出指标均相等时优先黑盒和历史配方。"""
    return min(rows, key=lambda r: (-r["holdout_agreement_count"], r["holdout_centered_logp_mse"],
                                    fallback and inputs.CONDITIONS[r["condition"]][1] != "blackbox",
                                    order.index(r["method"])), default=None)


def build_lock(config):
    hard = read(HARD_LOCK)
    sources, candidates, selections = {}, [], []
    order = config["selection"]["soft_method_order"]
    for condition, (teacher, visibility) in inputs.CONDITIONS.items():
        alias, loader, directory = historical_paths(teacher)
        experiment = directory.parent.name
        previous = read(directory / "official_manifest.json")
        sources[experiment] = json_digest(previous)
        soft_bundle = loader.load_bundle(alias, visibility)
        for r in previous["records"]:
            if (r.get("step") == 4000 and r["teacher"] == alias and r["visibility"] == visibility
                    and r["status"] == "complete"):
                candidates.append({"name": experiment + "::" + r["name"], "origin": experiment,
                                   "source_name": r["name"], "condition": condition, "b_seed": r["b_seed"],
                                   "method": r["method"], "state_sha256": r["state_sha256"],
                                   "holdout_agreement_count": r["holdout_agreement_count"],
                                   "holdout_centered_logp_mse": r["holdout_centered_logp_mse"]})
        hard_rows = held_scores(condition, hard["records"], soft_bundle)
        candidates.extend(hard_rows)
    for condition in inputs.CONDITIONS:
        blackbox = condition[0] + "-BB"
        for seed in config["seeds"]:
            own = [r for r in candidates if (r["condition"], r["b_seed"]) == (condition, seed)]
            bb = [r for r in candidates if (r["condition"], r["b_seed"]) == (blackbox, seed)]
            if len({r["method"] for r in own}) != len(own) or sum(r["origin"] != "E0078" for r in own) != 3:
                raise ValueError(f"{condition} seed {seed} 软接口候选重复或历史来源不全")
            with_bb = own if condition == blackbox else own + bb
            selections.append({"condition": condition, "b_seed": seed, "candidates": len(own),
                               "candidates_with_blackbox": len(with_bb),
                               "historical_within": rank([r for r in own if r["origin"] != "E0078"], order, False)["name"],
                               "within_visibility": rank(own, order, False)["name"],
                               "with_blackbox_option": rank(with_bb, order, True)["name"]})
    return {"experiment": "E0078", "interface": "soft_expanded", "step": 4000,
            "hard_manifest_sha256": json_digest(hard), "historical_manifests_sha256": sources,
            "method_order": order, "soft_tie_metric": "raw_centered_logp_mse_fp32",
            "records": candidates, "selections": selections}


def write_table(filename, rows):
    path = RESULTS / filename
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def score(locked, config):
    """仅按已冻结的候选身份连接正式正确数，先配对再求均值和样本标准差。"""
    reports = {e: read(HERE.parent / e / "results/official_report.json")
               for e in (*locked["historical_manifests_sha256"], "E0078")}
    hard_report = reports["E0078"]
    if (hard_report["manifest_sha256"] != locked["hard_manifest_sha256"]
            or hard_report["soft_fusion_manifest_sha256"] != json_digest(locked)
            or any(r["test_sha256"] != hard_report["test_sha256"] for r in reports.values())):
        raise ValueError("软扩展与正式评测所用清单或测试文件不符")
    for e, h in locked["historical_manifests_sha256"].items():
        if reports[e]["manifest_sha256"] != h:
            raise ValueError("历史正式成绩的清单不匹配")
    official = {(e, r["name"]): r for e, report in reports.items() for r in report["results"]}
    candidates = {r["name"]: r for r in locked["records"]}
    records = []
    for row in locked["selections"]:
        for mode in ("historical_within", "within_visibility", "with_blackbox_option"):
            choice = candidates[row[mode]]
            result = official[choice["origin"], choice["source_name"]]
            if result["state_sha256"] != choice["state_sha256"] or result["total"] != 10000:
                raise ValueError("入选端点与正式成绩来源不匹配")
            records.append({"condition": row["condition"], "b_seed": row["b_seed"], "selection": mode,
                            "method": choice["method"], "selected_condition": choice["condition"],
                            "endpoint": choice["name"], "origin": choice["origin"],
                            "holdout_agreement_count": choice["holdout_agreement_count"],
                            "holdout_centered_logp_mse": choice["holdout_centered_logp_mse"],
                            "correct": result["correct"], "total": result["total"],
                            "accuracy_pct": result["correct"] / 100})
    counts = {(r["condition"], r["b_seed"], r["selection"]): r["correct"] for r in records}
    summary = []
    for mode in ("historical_within", "within_visibility", "with_blackbox_option"):
        columns = {key: [] for key in ("t_bb_pct", "t_pub_pct", "t_g_pp", "o_bb_pct", "o_pub_pct",
                                        "o_g_pp", "delta_b_pp", "delta_g_pp")}
        for seed in config["seeds"]:
            tb, tp, ob, op = (counts[c, seed, mode] for c in ("T-BB", "T-PUB", "O-BB", "O-PUB"))
            vals = (tb, tp, tp - tb, ob, op, op - ob, tp - op, (tp - tb) - (op - ob))
            for values, value in zip(columns.values(), vals, strict=True):
                values.append(value / 100)
        entry = {"selection": mode}
        for name, values in columns.items():
            entry[name + "_mean"] = statistics.mean(values)
            entry[name + "_sample_sd"] = statistics.stdev(values)
        summary.append(entry)
    write_table("soft_expanded_per_seed.csv", records)
    write_table("soft_expanded_summary.csv", summary)
    save_json(RESULTS / "soft_fusion_report.json", {
        "soft_fusion_manifest_sha256": json_digest(locked),
        "chosen_origins_within": dict(Counter(r["origin"] for r in records if r["selection"] == "within_visibility")),
        "selections": records, "summary": summary,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    with (HERE / "config.toml").open("rb") as stream:
        config = tomli.load(stream)
    if args.lock_only:
        value = build_lock(config)
        if SOFT_LOCK.exists() and read(SOFT_LOCK) != value:
            raise ValueError("已有软扩展清单与重算结果不符")
        save_json(SOFT_LOCK, value)
        print(f"已按软接口锁定 {len(value['records'])} 个候选、{len(value['selections'])} 组选择。")
    else:
        locked = read(SOFT_LOCK)
        if locked["hard_manifest_sha256"] != json_digest(read(HARD_LOCK)):
            raise ValueError("硬接口选择与软接口引用不一致")
        score(locked, config)


if __name__ == "__main__":
    main()
