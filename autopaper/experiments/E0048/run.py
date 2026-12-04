"""运行 BN1–Conv2 尺度对齐、单分量对照及直接替换参照。"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from autopaper.experiments.E0048.method import CONSTRUCTORS
from autopaper.src.combination_training import main


if __name__ == "__main__":
    raise SystemExit(main(HERE, CONSTRUCTORS))
