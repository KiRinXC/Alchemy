"""用原图和温度 4 比较持续求头与匹配对照。"""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parents[2]))

from autopaper.experiments.E0001.run import main

RECIPES = ("sgd_reference", "joint", "probe_once_fixed", "probe_refresh")
GROUPS = tuple(f"{source}/{recipe}" for recipe in RECIPES for source in ("H", "P"))

if __name__ == "__main__":
    raise SystemExit(main(experiment_dir=HERE, temperature=4.0, default_groups=GROUPS, available_groups=GROUPS))
