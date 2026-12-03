"""保留绘图入口，委托报告模块生成实验产物。"""

import importlib
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

report = importlib.import_module("lab.02_buffer.parameter_buffer.report")


def plot_results(folder: Path) -> list[Path]:
    """生成完整报告，返回训练日志统计的 PNG 图。"""
    return [path for path in report.report_results(folder) if path.suffix == ".png"]


if __name__ == "__main__":
    report.main()
