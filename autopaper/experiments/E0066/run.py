"""从同一份 Phase 2 胜出初值比较联合训练和分阶段解冻。"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

import torch

from autopaper.experiments.E0063.views import apply_views, schedule
from autopaper.src.combination_training import exp03, seed_training, state_digest, validate_state
from autopaper.src.query_study import (
    BATCH_SIZE,
    STEPS,
    batches_for,
    convolution_names,
    measure,
    prepare_inputs,
    split_indices,
)
from autopaper.src.query_training import run_training, train_group

GROUPS = ("joint_sgd", "unfreeze_l2sp")


def run(b_seed, groups, device, check_time):
    config, model, inputs = prepare_inputs(b_seed)
    seed_training(config)
    fit, holdout = split_indices()
    seed_directory = f"b_seed_{b_seed}"
    source = HERE.parent / "E0065" / "results" / seed_directory / "winner/weights/initial.pth"
    saved = torch.load(source, map_location="cpu", weights_only=True)
    initial = saved["state_dict"]
    validate_state(initial, model.state_dict())
    visible, _ = convolution_names(model, inputs)
    known = inputs.task_parameters | inputs.task_buffers
    if any(not torch.equal(initial[name], known[name]) for name in known):
        raise ValueError("Phase 2 胜出初值的可见卷积或 BN 张量偏离发布值。")

    check_time()
    model.load_state_dict(initial)
    model.to(device)
    output = HERE / "results" / seed_directory
    output.mkdir(parents=True, exist_ok=True)
    initialization = {"source": str(source.relative_to(HERE.parent)), "sha256": state_digest(initial)}
    exp03.base.save_json(output / "zero_training.json", {
        "steps_completed": 0, "initialization": initialization,
        **measure(model, inputs.images[holdout], inputs.probabilities[holdout]),
    })

    for group in groups:
        print(f"E0066 B seed {b_seed}，{group}。", flush=True)
        if group == "joint_sgd":
            batches, views = schedule(fit, config, BATCH_SIZE, STEPS)
            view_signature = state_digest({f"{step}/{key}": value for step, view in enumerate(views)
                                           for key, value in zip(("y", "x", "flip"), view, strict=True)})

            def augment(images, step):
                return apply_views(images, *views[step])
        else:
            batches, augment, view_signature = batches_for(config, fit), None, None

        train_group(output / group, model, config, inputs, initial, initialization, batches, holdout,
                    group, device, check_time, augment=augment, view_signature=view_signature)


if __name__ == "__main__":
    raise SystemExit(run_training(__doc__, run, GROUPS))
