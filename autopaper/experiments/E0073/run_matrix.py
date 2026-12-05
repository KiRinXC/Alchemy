"""在单张 GPU 上依次完成三项固定验证，记录每次实际进程用时。"""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import tomli

HERE = Path(__file__).resolve().parent
EXPS = HERE.parent
PROJECT = EXPS.parent
CST = timezone(timedelta(hours=8))
TIME = re.compile(r"^wall_seconds=([0-9.]+) exit=(\d+)$", re.M)


def config(experiment):
    with (EXPS / experiment / "config.toml").open("rb") as stream:
        return tomli.load(stream)


def log_info(path):
    content = path.read_text(errors="replace")
    matches = TIME.findall(content)
    if matches:
        seconds, code = matches[-1]
        return float(seconds), int(code)
    return None, None


def persist_timing(experiment, jobs):
    folder = EXPS / experiment
    result = folder / "results/timing.csv"
    result.parent.mkdir(parents=True, exist_ok=True)
    temp = result.with_suffix(".csv.tmp")
    with temp.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("job", "device", "attempt", "wall_seconds", "exit_code", "log"))
        for key, device in jobs.items():
            for path in sorted((folder / "logs").glob(f"{key}.*.log")):
                seconds, code = log_info(path)
                writer.writerow((key, device, path.name.split(".")[-2], seconds, code, path.relative_to(folder)))
    temp.replace(result)


def run_job(experiment, jobs, key, device, script, args=(), failed=None):
    folder = EXPS / experiment
    logs = folder / "logs"
    logs.mkdir(exist_ok=True)
    jobs[key] = device
    attempts = sorted(logs.glob(f"{key}.*.log"))
    if any(log_info(log)[1] == 0 for log in attempts):
        persist_timing(experiment, jobs)
        return
    if failed and failed.exists():
        persist_timing(experiment, jobs)
        print(f"{experiment} {key} 保留此前数值失败记录。", flush=True)
        return
    first = max((int(path.name.split(".")[-2]) for path in attempts), default=0) + 1
    for attempt in (first, first + 1):
        log = logs / f"{key}.{attempt}.log"
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        if device == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""
        argv = [sys.executable, "-B", "-u", str((folder / script).relative_to(PROJECT)), *map(str, args)]
        print(f"{datetime.now(CST).isoformat(timespec='seconds')} {experiment} {key} {device} #{attempt}", flush=True)
        with log.open("x", buffering=1) as stream:
            stream.write(" ".join(argv) + "\n")
            code = subprocess.run(["/usr/bin/time", "-f", "wall_seconds=%e exit=%x", *argv],
                                  stdout=stream, stderr=subprocess.STDOUT, env=env, cwd=PROJECT).returncode
        persist_timing(experiment, jobs)
        if code == 0 or (failed and failed.is_file()):
            return
        body = log.read_text(errors="replace")
        if attempt != first or not any(word in body for word in ("墙钟预算", "达到本次墙钟额度", "当前轨迹暂停")):
            raise RuntimeError(f"{key} 退出 {code}，见 {log}")


def paired_source(experiment, teacher, visibility):
    if experiment == "E0073":
        return False
    old = teacher in ("old", "E0")
    new = teacher in ("new", "E5")
    return (old or new) and (visibility == "blackbox" or (new and visibility == "bnfc")
          or (old and (visibility == "top10" or (experiment == "E0075" and visibility == "bnfc"))))


def run_recoveries(experiment, cfg, jobs):
    folder = EXPS / experiment
    if experiment == "E0073":
        conditions = [s.split("/") for s in cfg["conditions"]]
        methods, stop = cfg["methods"], max(cfg["endpoints"])
    else:
        decision = json.loads((folder / cfg["recovery_decision"]).read_text())
        methods, stop = decision["methods"], decision["step"]
        conditions = [(teacher, vis) for teacher in cfg["teachers"] for vis in cfg["visibilities"]]
    script = "train.py" if experiment == "E0073" else "train_b.py"
    for seed in cfg["seeds"]:
        for teacher, vis in conditions:
            for method in methods:
                key = f"b_{teacher}_{vis}_s{seed}_{method}"
                inherited = paired_source(experiment, teacher, vis)
                old_prefix = teacher in ("old", "new", "E0", "E5") and vis != "fc_only"
                cpu = inherited or (stop == 1000 and method == "strong" and old_prefix)
                failed = folder / "results" / teacher / vis / f"b_seed_{seed}" / method / "weights/failed.pth"
                run_job(experiment, jobs, key, "cpu" if cpu else "gpu", script,
                        ("--teacher", teacher, "--visibility", vis, "--b-seed", seed, "--method", method,
                         "--through-step", stop, "--max-seconds", 1800), failed=failed)


def run_stage(experiment):
    cfg = config(experiment)
    jobs = {}
    if experiment == "E0074":
        for teacher in cfg["train_teachers"]:
            run_job(experiment, jobs, f"a_{teacher}", "gpu", "train_a.py",
                    ("--teacher", teacher, "--max-seconds", 16000))
            run_job(experiment, jobs, f"audit_{teacher}", "cpu", "train_a.py", ("--teacher", teacher, "--verify-only"))
        for teacher in cfg["teachers"]:
            run_job(experiment, jobs, f"release_{teacher}", "gpu" if teacher not in ("E0", "E5") else "cpu",
                    "prepare.py", ("--teacher", teacher, "--release-only", "--device",
                                   "cpu" if teacher in ("E0", "E5") else "cuda", "--max-seconds", 600))
            run_job(experiment, jobs, f"probe_{teacher}", "cpu" if teacher == "E5" else "gpu", "prepare.py",
                    ("--teacher", teacher, "--probe-only", "--device", "cpu" if teacher == "E5" else "cuda",
                     "--max-seconds", 3000))
    elif experiment == "E0075":
        run_job(experiment, jobs, "prepare", "cpu", "prepare.py")
    run_recoveries(experiment, cfg, jobs)
    run_job(experiment, jobs, "lock", "cpu", "report.py", ("--lock-only", "--max-seconds", 7200))
    run_job(experiment, jobs, "official", "gpu", "report.py", ("--max-seconds", 14400))
    run_job(experiment, jobs, "verify", "cpu", "report.py", ("--verify-only", "--max-seconds", 7200))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiments", nargs="*", default=["E0073", "E0074", "E0075"])
    args = parser.parse_args()
    if any(exp not in ("E0073", "E0074", "E0075") for exp in args.experiments):
        parser.error("实验编号须为 E0073、E0074 或 E0075。")
    lockpath = PROJECT / ".local/E0073_E0075_matrix.lock"
    lockpath.parent.mkdir(exist_ok=True)
    with lockpath.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for experiment in args.experiments:
            run_stage(experiment)
        if "E0075" in args.experiments:
            subprocess.run([sys.executable, "-B", "experiments/E0075/synthesize.py"], cwd=PROJECT, check=True)


if __name__ == "__main__":
    main()
