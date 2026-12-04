"""运行中心卷积位移的配对旋转和错配对照。"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from autopaper.experiments.E0047.method import CONSTRUCTORS
from autopaper.src.combination_training import main


if __name__ == "__main__":
    raise SystemExit(main(HERE, CONSTRUCTORS))
