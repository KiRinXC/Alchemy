"""比较固定可见卷积与 BN 后未知卷积的优化方法。"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from autopaper.src.combination_training import seed_training
from autopaper.src.query_study import batches_for, prepare_inputs, select_ridge, split_indices
from autopaper.src.query_training import run_training, train_group

GROUPS = ("sgd", "sgd_clipped", "adamw")


def run(b_seed, groups, device, check_time):
    config, model, inputs = prepare_inputs(b_seed)
    fit, holdout = split_indices()
    batches = batches_for(config, fit)
    check_time()
    seed_training(config)
    model.to(device).load_state_dict(inputs.initial_state())
    ridge = select_ridge(model, inputs.images[fit], inputs.probabilities[fit],
                         inputs.images[holdout], inputs.probabilities[holdout])
    initial = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    initialization = {"source": "visible_a_bn_a_unknown_public_ridge_fc", "ridge": ridge}
    for group in groups:
        output = HERE / "results" / f"b_seed_{b_seed}" / group
        print(f"E0064 B seed {b_seed}，{group}。", flush=True)
        train_group(output, model, config, inputs, initial, initialization, batches, holdout,
                    group, device, check_time)


if __name__ == "__main__":
    raise SystemExit(run_training(__doc__, run, GROUPS))
