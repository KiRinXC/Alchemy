"""按同一留出决策评测两份 A 的四种保护范围。"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(HERE.parents[2]))

from autopaper.experiments.E0073.report import Evaluation, read_decision, run
from autopaper.experiments.E0075 import inputs, prepare


def spec():
    decision = read_decision()
    conditions = tuple((teacher, visibility) for teacher in inputs.TEACHERS for visibility in inputs.VISIBILITIES)
    return Evaluation(HERE, conditions, (decision["step"],), tuple(decision["methods"]), ("normal",),
                      prepare.load_teacher, lambda teacher, _: prepare.load_teacher(teacher)[0],
                      inputs.load_bundle, inputs.bundle_path, inputs.visible_template, decision)


if __name__ == "__main__":
    raise SystemExit(run(spec))
