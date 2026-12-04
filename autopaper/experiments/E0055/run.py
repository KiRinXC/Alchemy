"""运行卷积前后位移的等范数等角组合。"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from autopaper.experiments.E0055.method import CONSTRUCTORS
from autopaper.src.combination_training import main


if __name__ == "__main__":
    raise SystemExit(main(HERE, CONSTRUCTORS))
