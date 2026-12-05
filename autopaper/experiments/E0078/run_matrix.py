"""依序制备、训练并锁定两种接口的选择，最后评测和核验。"""

import fcntl
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parents[2]))

from autopaper.experiments.E0073.run_matrix import PROJECT, config, run_job


def run():
    cfg = config("E0078")
    jobs = {}
    run_job("E0078", jobs, "release", "cpu", "prepare.py")
    for seed in cfg["seeds"]:
        for condition in cfg["conditions"]:
            for method in cfg["methods"]:
                failed = HERE / "results" / condition / f"b_seed_{seed}" / method / "weights/failed.pth"
                run_job("E0078", jobs, f"b_{condition}_s{seed}_{method}", "gpu", "train.py",
                        ("--condition", condition, "--b-seed", seed, "--method", method,
                         "--through-step", cfg["steps"], "--max-seconds", 1800), failed=failed)
    run_job("E0078", jobs, "lock_hard", "cpu", "report.py", ("--lock-only",))
    run_job("E0078", jobs, "lock_soft", "cpu", "soft_fusion.py", ("--lock-only",))
    run_job("E0078", jobs, "official", "gpu", "report.py")
    run_job("E0078", jobs, "verify", "cpu", "report.py", ("--verify-only",))
    run_job("E0078", jobs, "score_soft", "cpu", "soft_fusion.py")


if __name__ == "__main__":
    lock_path = PROJECT / ".local/E0078_matrix.lock"
    lock_path.parent.mkdir(exist_ok=True)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
