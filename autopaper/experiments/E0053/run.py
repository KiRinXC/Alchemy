"""运行门控仿射和局部中心卷积修正的叠加初始化。"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from autopaper.experiments.E0053.method import CONSTRUCTORS
from autopaper.src.combination_training import main


if __name__ == "__main__":
    raise SystemExit(main(HERE, CONSTRUCTORS))
