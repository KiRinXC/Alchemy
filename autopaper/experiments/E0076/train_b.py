"""用 E0073 的同一轨迹引擎训练 E7 的 B。"""

import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(HERE.parents[2]))

from autopaper.experiments.E0073 import train as engine

TEACHER = "E7"
VISIBILITIES = ("blackbox", "bnfc")


@contextmanager
def trajectory_engine():
    """在当前进程接入 E0076 的输出目录，只固定第 4000 步。"""
    original = engine.experiment_dir

    def experiment_dir(experiment):
        return HERE if experiment == HERE.name else original(experiment)

    with patch.multiple(engine, experiment_dir=experiment_dir, ENDPOINTS=(engine.TOTAL,)):
        yield engine


if __name__ == "__main__":
    with trajectory_engine():
        raise SystemExit(engine.main(HERE.name))
