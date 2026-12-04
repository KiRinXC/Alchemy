"""沿用 E0067 的 E0018 构造算子，按作者 Top-10 分区求解。"""

from copy import deepcopy
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from autopaper.experiments.E0067.method import (
    Displacements, RadialPath, fit_path, mixed_moments, public_outputs, solve_ridge, targets,
)
from autopaper.src.combination_training import state_digest, validate_state
from autopaper.src.full_query_training import snapshot
from autopaper.src.inputs import HEAD

RELEASED = ("layer3.0.conv2.weight", "layer4.0.conv1.weight")


@torch.no_grad()
def paired_bridge(net, template, inputs, fit, sites, check_time):
    """按 E0067 的同图与镜像配对算法拟合九个缺失卷积。"""
    device = net.conv1.weight.device
    orig = inputs.images[fit].to(device)
    x = torch.cat([orig, orig.flip((-1,))])
    refs = public_outputs(template, inputs, x, sites)
    p = targets(inputs.probabilities[fit].to(device)).double()
    p -= p.mean(0)
    gram = p.T @ p
    gram.diagonal().add_(.2 * gram.diagonal().mean().clamp_min(1e-6))
    hat = p @ torch.linalg.solve(gram, p.T)
    seen = {}

    def fit_site(name, conv, args):
        check_time()
        ref = refs[name]
        averages = ref.mean((2, 3))
        first, second = averages.chunk(2)
        sym = (first + second) * .5
        averages = averages.lerp(torch.cat([sym, sym]), 1.)
        smooth = torch.cat([(hat @ (m - m.mean(0)).double()).to(m) + m.mean(0)
                            for m in averages.split(len(fit))])
        averages = averages.lerp(smooth, .6)
        field = ref + (averages - ref.mean((2, 3)))[:, :, None, None]
        y = field.permute(0, 2, 3, 1).reshape(-1, field.shape[1])
        patches = F.unfold(args[0], conv.kernel_size, padding=conv.padding, stride=conv.stride)
        xx = patches.transpose(1, 2).reshape(-1, patches.shape[1])
        indices = torch.linspace(0, len(xx) - 1, min(1800, len(xx)), device=device).long()
        xx, y = xx[indices].double(), y[indices].double()
        w = conv.weight.flatten(1).T.double()
        raw = xx @ w
        mean = y.mean(0)
        std = y.std(0, unbiased=False)
        z = (y - mean) / std.clamp_min(.03 * std.square().mean().sqrt() + 1e-9)
        bn = net.get_submodule(name.replace(".conv", ".bn"))
        target = bn.running_mean.double() + z * (bn.running_var.double() + bn.eps).sqrt()
        corr = solve_ridge(xx, target - raw)
        conv.weight.add_(.7 * corr.T.reshape_as(conv.weight).to(conv.weight))
        seen[name] = float(corr.norm() / w.norm().clamp_min(1e-8))

    handles = [m.register_forward_hook(mixed_moments) for m in net.modules() if isinstance(m, nn.BatchNorm2d)]
    try:
        for name in sites:
            handles.append(net.get_submodule(name).register_forward_pre_hook(partial(fit_site, name)))
        net.eval()(x)
    finally:
        for handle in handles:
            handle.remove()
    return {"relative_solver_step": seen, "ridge_solves": len(seen), "construction_images": len(fit),
            "probability_rows": len(fit), "supervised_steps": 0, "semantic_solves": 1,
            "views_per_image": 2, "reference_forwards": len(x.split(32)), "native_fit_forwards": 1}


def stage_sites(template, inputs):
    """从原生参数校验每段仅写入指定的卷积或 BN 仿射。"""
    conv = {name for name, module in template.named_modules() if isinstance(module, nn.Conv2d)}
    bn = {name for name, module in template.named_modules() if isinstance(module, nn.BatchNorm2d)}
    missing = tuple(name for name, _ in template.named_modules()
                    if name in conv and f"{name}.weight" in inputs.protected)
    known = conv - set(missing)
    weights = {f"{name}.weight" for name in known}
    affine = {f"{name}.{parameter}" for name in bn for parameter in ("weight", "bias")}
    if (len(missing), len(known), len(bn)) != (9, 11, 20):
        raise ValueError("Top-10 必须有 9 个保护卷积、11 个可见卷积和 20 个 BN。")
    if (set(inputs.protected) != HEAD | {f"{name}.weight" for name in missing}
            or inputs.task_parameters.keys() != weights | affine
            or not set(RELEASED) <= weights):
        raise ValueError("Top-10 构造参数分区或释放卷积不符。")
    return missing, known | bn, bn


def validate_constructed(state, template, inputs):
    """核验原生状态、独立随机头和原始发布缓冲。"""
    validate_state(state, template.state_dict())
    if len(state) != 122 or any(not torch.equal(state[name], inputs.public_state[name]) for name in HEAD):
        raise ValueError("构造必须保留原生 122 张量和同种子独立随机头。")
    if any(not torch.equal(state[name], tensor) for name, tensor in inputs.task_buffers.items()):
        raise ValueError("构造必须保留发布 BN 缓冲。")


def construct(template, inputs, fit, held, device, check_time):
    """依次执行 Top-10 的九层桥接、31 组位移与 20 组径向拟合。"""
    missing, displacement, bn = stage_sites(template, inputs)
    model = deepcopy(template)
    start = inputs.initial_state()
    model.load_state_dict(start, strict=True)
    model.to(device)
    stages = {}
    previous = start
    for name, action, diagnostic_key, sites, steps in (
        ("paired_bridge", lambda: paired_bridge(model, template, inputs, fit, missing, check_time),
         "relative_solver_step", missing, 0),
        ("predictive", lambda: fit_path(model, inputs, fit, held, Displacements, check_time),
         "coefficients", displacement, 20),
        ("affine_path", lambda: fit_path(model, inputs, fit, held, RadialPath, check_time),
         "coefficients", bn, 20),
    ):
        check_time()
        diagnostic = action()
        if (diagnostic[diagnostic_key].keys() != set(sites)
                or diagnostic["construction_images"] != 400 or diagnostic["supervised_steps"] != steps):
            raise ValueError(f"{name} 的构造模块、拟合行数或步数不符。")
        state = snapshot(model.state_dict())
        validate_constructed(state, template, inputs)
        allowed = {key for key in state if key.rsplit(".", 1)[0] in sites and key in dict(model.named_parameters())}
        if any(not torch.equal(state[key], previous[key]) for key in state.keys() - allowed):
            raise ValueError(f"{name} 改变了该段之外的原生状态。")
        stages[name] = {**diagnostic, "state_sha256": state_digest(state)}
        previous = state
        print(f"{name} {len(sites)} 组，状态 {stages[name]['state_sha256']}。", flush=True)

    if any(module._forward_hooks or module._forward_pre_hooks for module in model.modules()):
        raise ValueError("构造后仍有临时前向钩子。")
    if not all(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError("构造后原生参数必须全部可训练。")
    return model, state, stages
