"""调用共用轨迹引擎训练 E0075 的 B。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from autopaper.experiments.E0073.train import main


if __name__ == "__main__":
    raise SystemExit(main("E0075"))
