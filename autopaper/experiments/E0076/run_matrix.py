"""串行运行 E0076 和 E0077，沿用原调度器对每次进程计时。"""

import argparse
import csv
import json
import fcntl
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parents[2]))

from autopaper.experiments.E0073.run_matrix import PROJECT, config, run_job


def write_seed_table():
    """把官方汇总与逐种子配对放进同一行，保留全部五种统计口径。"""
    results = HERE / "results"
    factorial = json.loads((results / "official_report.json").read_text())["factorial"]
    seeds = config("E0076")["seeds"]
    per_seed = {(r["teacher"], r["series"], r["b_seed"]): r for r in factorial["per_seed"]}
    rows = []
    for group in factorial["summary"]:
        row = {key: group[key] for key in ("teacher", "starting_state", "objective", "source_experiment",
                                           "step", "series", "a_accuracy_pct")}
        for metric in ("blackbox_accuracy_pct", "bnfc_accuracy_pct", "g_pp"):
            for seed in seeds:
                row[f"{metric}_seed_{seed}"] = per_seed[group["teacher"], group["series"], seed][metric]
            row[f"{metric}_mean"] = group[f"{metric}_three_seed_mean"]
        rows.append(row)
    output = results / "factorial_table.csv"
    temporary = output.with_suffix(".csv.tmp")
    try:
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def run_experiment(experiment):
    cfg = config(experiment)
    jobs = {}
    if experiment == "E0076":
        run_job(experiment, jobs, "a_E7", "gpu", "train_a.py", ("--max-seconds", 12000))
        run_job(experiment, jobs, "audit_E7", "cpu", "train_a.py", ("--verify-only",))
        run_job(experiment, jobs, "release_E7", "gpu", "prepare.py", ("--device", "cuda", "--max-seconds", 600))
        for seed in cfg["seeds"]:
            for visibility in cfg["visibilities"]:
                for method in cfg["methods"]:
                    name = f"b_E7_{visibility}_s{seed}_{method}"
                    failed = HERE / "results/E7" / visibility / f"b_seed_{seed}" / method / "weights/failed.pth"
                    run_job(experiment, jobs, name, "gpu", "train_b.py",
                            ("--teacher", cfg["teacher"], "--visibility", visibility, "--b-seed", seed,
                             "--method", method, "--through-step", cfg["steps"], "--max-seconds", 1800),
                            failed=failed)
    else:
        run_job(experiment, jobs, "ridge", "gpu", "solve.py", ("--max-seconds", 1200))
    run_job(experiment, jobs, "lock", "cpu", "report.py", ("--lock-only", "--max-seconds", 1800))
    run_job(experiment, jobs, "official", "gpu", "report.py", ("--max-seconds", 3600))
    run_job(experiment, jobs, "verify", "cpu", "report.py", ("--verify-only", "--max-seconds", 1800))
    if experiment == "E0076":
        write_seed_table()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiments", nargs="*", default=["E0076", "E0077"])
    args = parser.parse_args()
    if any(experiment not in ("E0076", "E0077") for experiment in args.experiments):
        parser.error("实验必须为 E0076 或 E0077。")
    lock_path = PROJECT / ".local/E0076_E0077_matrix.lock"
    lock_path.parent.mkdir(exist_ok=True)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for experiment in args.experiments:
            run_experiment(experiment)


if __name__ == "__main__":
    main()
