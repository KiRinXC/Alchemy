"""在全部 500 行查询上按固定日程训练并保存末步权重。"""

import hashlib
import math
import struct
from copy import deepcopy

import numpy as np
import torch
import torchvision
from torchvision.transforms import InterpolationMode, RandAugment

from autopaper.experiments.E0001.method import scaled_soft_ce, soften_probabilities
from autopaper.experiments.E0063.views import CROP_SIZE, MEAN, STD, apply_views, schedule
from autopaper.src.combination_training import (
    BudgetExhausted, checkpoint, exp03, make_optimizer, seed_training, state_digest, validate_state,
)
from autopaper.src.inputs import CLASS_COUNT, QUERY_COUNT

EPOCHS = 100
BATCH_SIZE = 64
BATCHES_PER_EPOCH = 8
STEPS = EPOCHS * BATCHES_PER_EPOCH
DECAY_AFTER = 480
CUTOUT_SIZE = 8
MIXUP_ALPHA = 0.4
EMA_DECAY = 0.99
MIN_LR = 0.001
SGD = {"lr": 0.1, "momentum": 0.5, "weight_decay": 0.0005}
GROUPS = {
    "baseline": (False, False, None),
    "mixup_step": (True, False, None),
    "mixup_cosine_ema": (True, True, None),
    "mixup_cutout_cosine_ema": (True, True, "cutout"),
    "mixup_randaugment_cosine_ema": (True, True, "randaugment"),
}
HISTORY_FIELDS = ("epoch", "step", "lr", "train_loss")


def base_schedule(config, expected_digest):
    """复用历史加载器的打乱顺序及 E0017/E0018 的两级增强摘要。"""
    rows = torch.arange(QUERY_COUNT)
    batches, views = schedule(rows, config, BATCH_SIZE, STEPS)
    epoch_hashes = []
    for start in range(0, STEPS, BATCHES_PER_EPOCH):
        stop = start + BATCHES_PER_EPOCH
        epoch = batches[start:stop]
        if ([len(batch) for batch in epoch] != [BATCH_SIZE] * 7 + [52]
                or not torch.equal(torch.cat(epoch).sort().values, rows)):
            raise ValueError("每轮必须无放回地遍历全 500 行。")
        digest = hashlib.sha256()
        for draw in views[start:stop]:
            digest.update(torch.stack(draw).to(torch.uint8).numpy().tobytes())
        epoch_hashes.append(digest.hexdigest())
    observed = hashlib.sha256("".join(epoch_hashes).encode("ascii")).hexdigest()
    if observed != expected_digest:
        raise ValueError(f"基础增强摘要与 E0018 不符：{observed}，预期 {expected_digest}")
    return batches, views, observed


def mixup_schedule(seed, batches):
    """四个增强组共享每批的 Beta 系数与置换。"""
    beta = np.random.default_rng(seed + 2)
    pairing = torch.Generator().manual_seed(seed + 3)
    draws = [(float(beta.beta(MIXUP_ALPHA, MIXUP_ALPHA)), torch.randperm(len(batch), generator=pairing))
             for batch in batches]
    digest = hashlib.sha256()
    for coefficient, order in draws:
        digest.update(struct.pack("<d", coefficient))
        digest.update(order.to(torch.uint8).numpy().tobytes())
    return draws, digest.hexdigest()


def extra_schedule(seed, batches, augmentation):
    """预先生成独立扩增流，断点只需恢复已有的步数。"""
    if augmentation == "cutout":
        rng = torch.Generator().manual_seed(seed + 4)
        return [torch.randint(CROP_SIZE - CUTOUT_SIZE + 1, (len(batch), 2), generator=rng)
                for batch in batches]
    if augmentation == "randaugment":
        rng = torch.Generator().manual_seed(seed + 5)
        return torch.randint(2**63 - 1, (len(batches),), generator=rng).tolist()
    return None


def apply_cutout(images, coordinates):
    """归一化空间填零，每张图的完整方块均落在图内。"""
    for image, (row, column) in zip(images, coordinates.tolist(), strict=True):
        image[:, row:row + CUTOUT_SIZE, column:column + CUTOUT_SIZE] = 0
    return images


def apply_randaugment(images, transform, seed):
    """从历史裁剪结果恢复 uint8，再逐张执行 canonical RandAugment。"""
    device = images.device
    images = images.cpu()
    mean = images.new_tensor(MEAN)[None, :, None, None]
    std = images.new_tensor(STD)[None, :, None, None]
    pixels = ((images * std + mean) * 255).round().clamp_(0, 255).to(torch.uint8)
    # torchvision 使用 CPU 全局随机流；离开此上下文前恢复训练进程的状态。
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        augmented = torch.stack([transform(image) for image in pixels])
    return ((augmented.float().div_(255) - mean) / std).to(device)


def learning_rate(step, cosine):
    """为每次更新设置学习率，余弦首末步精确对应范围端点。"""
    if cosine:
        if step == STEPS:
            return MIN_LR
        fraction = (step - 1) / (STEPS - 1)
        return MIN_LR + (SGD["lr"] - MIN_LR) * (1 + math.cos(math.pi * fraction)) / 2
    return SGD["lr"] if step <= DECAY_AFTER else 0.01


@torch.no_grad()
def update_ema(average, model):
    """浮点张量逐步取 EMA，计数器直接复制当前值。"""
    floating, current = [], []
    for name, value in model.state_dict().items():
        if value.is_floating_point():
            floating.append(average[name])
            current.append(value)
        else:
            average[name].copy_(value)
    torch._foreach_lerp_(floating, current, 1 - EMA_DECAY)


def centered(values):
    """逐行去掉 logits 中不改变概率的常数项。"""
    return values - values.mean(dim=1, keepdim=True)


@torch.no_grad()
def measure(model, images, targets):
    """仅统计已用于训练的原始查询图。"""
    model.eval()
    logits = torch.cat([model(batch) for batch in images.split(BATCH_SIZE)])
    model.train()
    mse = float((centered(logits) - targets).double().square().mean())
    if not math.isfinite(mse):
        raise FloatingPointError("全量查询拟合误差非有限。")
    return {"mse": mse, "agreement_pct": 100 * float((logits.argmax(1) == targets.argmax(1)).sum()) / len(images)}


def snapshot(state):
    return {name: value.detach().to(device="cpu", copy=True) for name, value in state.items()}


def publish(output, endpoint):
    exp03.write_table(output / "history.csv", endpoint["history"], HISTORY_FIELDS)
    exp03.base.save_json(output / "summary.json", endpoint["summary"])


def train_group(output, model, config, inputs, initial, provenance, recipe, device, check_time):
    """从共享冷初值启动，或按相同输入及固定日程恢复指定组。"""
    legacy = recipe == "legacy_t4"
    mixup, cosine, augmentation = (False, False, None) if legacy else GROUPS[recipe]
    check_time()
    validate_state(initial, model.state_dict())
    if not all(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError("联合训练要求全部模型参数可训练。")
    if (inputs.images.shape != (QUERY_COUNT, 3, CROP_SIZE, CROP_SIZE)
            or inputs.probabilities.shape != (QUERY_COUNT, CLASS_COUNT)):
        raise ValueError("训练必须使用完整的 500 行查询及全部类别。")
    p64 = inputs.probabilities.double()
    if not torch.isfinite(p64).all() or not (p64 > 0).all():
        raise ValueError("无截断对数目标要求全部输入概率严格为正且有限。")
    targets = centered(p64.log()).to(device=device, dtype=torch.float32)
    source = provenance["signature"]
    top_k = source.get("top_k")
    temperature = 4.0
    if legacy and (top_k != 10 or provenance.get("initial_role") != "legacy_t4"):
        raise ValueError("历史 T4 对照必须使用 Top-10 的独立随机头初值。")
    soft_targets = soften_probabilities(inputs.probabilities.to(device), temperature) if legacy else None
    if config.seed != source["b_seed"]:
        raise ValueError("训练种子与初值来源不符。")
    batches, views, draws_sha256 = base_schedule(config, source["historical_augmentation_draws_sha256"])
    mix_draws, mix_digest = mixup_schedule(config.seed, batches) if mixup else (None, None)
    extra_draws = extra_schedule(config.seed, batches, augmentation)
    randaugment = (RandAugment(num_ops=2, magnitude=9, num_magnitude_bins=31,
                               interpolation=InterpolationMode.NEAREST, fill=0)
                   if augmentation == "randaugment" else None)
    initial_hash = state_digest(initial)
    signature = {
        "recipe": recipe, "b_seed": config.seed, "initial_sha256": initial_hash,
        "query_sha256": state_digest({"images": inputs.images, "probabilities": inputs.probabilities}),
        "batch_order_sha256": state_digest({str(step): batch for step, batch in enumerate(batches)}),
        "augmentation_draws_sha256": draws_sha256, "mixup_draws_sha256": mix_digest,
        "epochs": EPOCHS, "steps": STEPS, "batch_size": BATCH_SIZE, "optimizer": SGD,
        "lr": {"kind": "cosine", "min": MIN_LR} if cosine else {"kind": "step", "decay_after": DECAY_AFTER},
        "ema_decay": EMA_DECAY if cosine else None, "mixup_alpha": MIXUP_ALPHA if mixup else None,
        "extra_augmentation": augmentation, "loss": "centered_raw_log_probability_mse",
        "deterministic": config.deterministic, "cpu_threads": torch.get_num_threads(), "device": str(device),
        "torch_version": str(torch.__version__), "torchvision_version": str(torchvision.__version__),
        "cuda_version": torch.version.cuda,
    }
    if top_k is not None:
        signature.update(top_k=top_k, protected=source["protected"], inputs_sha256=source["inputs_sha256"],
                         initial_role=provenance["initial_role"], initial_source=source)
    if legacy:
        signature.update(loss="temperature_scaled_soft_cross_entropy", temperature=temperature)
    weights = output / "weights"
    rolling, last, ema_path = [weights / name for name in ("progress.pth", "last.pth", "ema.pth")]
    if last.is_file():
        endpoint = checkpoint(last, signature)
        validate_state(endpoint["state_dict"], initial)
        if endpoint["step"] != STEPS or state_digest(endpoint["state_dict"]) != endpoint["state_sha256"]:
            raise ValueError("在线末步权重未通过校验。")
        if cosine:
            ema_endpoint = checkpoint(ema_path, signature)
            validate_state(ema_endpoint["state_dict"], initial)
            if (ema_endpoint["step"] != STEPS
                    or state_digest(ema_endpoint["state_dict"]) != endpoint["summary"]["final_sha256"]):
                raise ValueError("EMA 末步权重未通过校验。")
        publish(output, endpoint)
        rolling.unlink(missing_ok=True)
        print(f"{recipe} 已完成，末步核验通过。", flush=True)
        return

    seed_training(config)
    online = deepcopy(model).to(device).train()
    online.load_state_dict(initial, strict=True)
    average = {name: value.clone() for name, value in online.state_dict().items()} if cosine else None
    optimizer = make_optimizer(online, "sgd_reference", SGD)
    images = inputs.images.to(device)
    history, completed, epoch_loss = [], 0, 0.0
    if rolling.is_file():
        saved = checkpoint(rolling, signature)
        validate_state(saved["state_dict"], initial)
        completed, history = saved["step"], saved["history"]
        if (type(completed) is not int or not 0 <= completed <= STEPS
                or [row["step"] for row in history] != list(range(BATCHES_PER_EPOCH, completed + 1, BATCHES_PER_EPOCH))
                or state_digest(saved["state_dict"]) != saved["state_sha256"]):
            raise ValueError("在线断点的进度或状态摘要不符。")
        online.load_state_dict(saved["state_dict"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        if cosine:
            validate_state(saved["ema"], initial)
            if state_digest(saved["ema"]) != saved["ema_sha256"]:
                raise ValueError("EMA 断点的状态摘要不符。")
            average = {name: value.to(device) for name, value in saved["ema"].items()}
        epoch_loss, initial_fit = saved["epoch_loss"], saved["initial_fit"]
        print(f"{recipe} 从第 {completed} 步恢复。", flush=True)
    else:
        initial_fit = measure(online, images, targets)

    weights.mkdir(parents=True, exist_ok=True)

    def save_progress():
        state = snapshot(online.state_dict())
        ema = snapshot(average) if cosine else None
        exp03.base.save_checkpoint(rolling, {
            "signature": signature, "step": completed, "history": history, "epoch_loss": epoch_loss,
            "initial_fit": initial_fit, "state_dict": state, "state_sha256": state_digest(state),
            "optimizer": optimizer.state_dict(), "ema": ema, "ema_sha256": state_digest(ema) if cosine else None,
        })

    try:
        for index in range(completed, STEPS):
            check_time()
            step = index + 1
            lr = learning_rate(step, cosine)
            optimizer.param_groups[0]["lr"] = lr
            rows = batches[index]
            batch = apply_views(images[rows], *views[index])
            if augmentation == "cutout":
                batch = apply_cutout(batch, extra_draws[index])
            elif randaugment is not None:
                batch = apply_randaugment(batch, randaugment, extra_draws[index])
            target = targets[rows]
            if mixup:
                coefficient, order = mix_draws[index]
                batch = coefficient * batch + (1 - coefficient) * batch[order]
                target = coefficient * target + (1 - coefficient) * target[order]
            optimizer.zero_grad(set_to_none=True)
            logits = online(batch)
            loss = (scaled_soft_ce(logits, soft_targets[rows], temperature) if legacy
                    else (centered(logits) - target).square().mean())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{recipe} 第 {step} 步出现非有限损失。")
            loss.backward()
            optimizer.step()
            if cosine:
                update_ema(average, online)
            epoch_loss += len(rows) * float(loss.detach())
            completed = step
            if step % BATCHES_PER_EPOCH == 0:
                history.append({"epoch": step // BATCHES_PER_EPOCH, "step": step, "lr": lr,
                                "train_loss": epoch_loss / QUERY_COUNT})
                epoch_loss = 0.0
            if step % 80 == 0:
                save_progress()
                metric = "T4 软交叉熵" if legacy else "MSE"
                print(f"{recipe} {step}/{STEPS}，训练 {metric} {history[-1]['train_loss']:.6f}。", flush=True)
        check_time()
    except BudgetExhausted:
        save_progress()
        raise

    online_fit = measure(online, images, targets)
    state = snapshot(online.state_dict())
    validate_state(state, initial)
    online_hash = state_digest(state)
    final_fit, final_hash = online_fit, online_hash
    if cosine:
        online.load_state_dict(average, strict=True)
        final_fit = measure(online, images, targets)
        ema = snapshot(average)
        validate_state(ema, initial)
        final_hash = state_digest(ema)
        exp03.base.save_checkpoint(ema_path, {
            "signature": signature, "step": STEPS, "state_dict": ema,
            "state_sha256": final_hash, "initial_sha256": initial_hash,
        })
    summary = {
        "status": "complete", "epochs_completed": EPOCHS, "optimizer_steps": STEPS, "query_rows": QUERY_COUNT,
        "initial_sha256": initial_hash, "final_sha256": final_hash, "online_sha256": online_hash,
        "query_sha256": signature["query_sha256"], "batch_order_sha256": signature["batch_order_sha256"],
        "historical_augmentation_draws_sha256": draws_sha256, "mixup_draws_sha256": mix_digest,
        "primary_endpoint": "weights/ema.pth" if cosine else "weights/last.pth",
        "initial": initial_fit, "final": final_fit, "online_final": online_fit,
    }
    if top_k is not None:
        summary["top_k"] = top_k
    endpoint = {
        "signature": signature, "step": STEPS, "history": history, "summary": summary,
        "state_dict": state, "state_sha256": online_hash, "initial_sha256": initial_hash,
    }
    exp03.base.save_checkpoint(last, endpoint)
    publish(output, endpoint)
    rolling.unlink(missing_ok=True)
