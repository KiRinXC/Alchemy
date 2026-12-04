"""复用历史 E0018 的三段构造算子。"""

from copy import deepcopy
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F


def split_indices(inputs, seed):
    order = torch.randperm(len(inputs.images), generator=torch.Generator().manual_seed(seed + 289))
    return order[:-100], order[-100:]


def targets(p):
    logp = p.clamp_min(1e-35).log()
    return logp - logp.mean(1, keepdim=True)


def public_outputs(template, inputs, images, sites):
    ref = deepcopy(template)
    ref.load_state_dict(inputs.public_state, strict=True)
    ref.to(images.device).eval()
    parts = {name: [] for name in sites}

    def collect(name, _module, _args, out):
        side = images.shape[-1] // (2 ** (int(name[5]) + 1))
        parts[name].append(F.adaptive_avg_pool2d(out, max(side, 1)))

    handles = [ref.get_submodule(name).register_forward_hook(partial(collect, name)) for name in sites]
    try:
        for batch in images.split(32):
            ref(batch)
    finally:
        for handle in handles:
            handle.remove()
    return {name: torch.cat(chunks) for name, chunks in parts.items()}


def solve_ridge(x, target):
    primal = x.size(1) <= x.size(0)
    gram = x.T @ x if primal else x @ x.T
    gram.diagonal().add_(.15 * gram.diagonal().mean().clamp_min(1e-12))
    if primal:
        return torch.linalg.solve(gram, x.T @ target)
    return x.T @ torch.linalg.solve(gram, target)


def mixed_moments(module, args, _out):
    x = args[0]
    mu = x.mean((0, 2, 3))
    var = x.var((0, 2, 3), unbiased=False)
    mean = module.running_mean.lerp(mu, .5)
    variance = module.running_var.lerp(var, .5) + .25 * (mu - module.running_mean).square()
    return ((x - mean[None, :, None, None])
            * (module.weight / (variance + module.eps).sqrt())[None, :, None, None]
            + module.bias[None, :, None, None])


@torch.no_grad()
def paired_bridge(net, template, inputs, fit, check_time):
    device = net.conv1.weight.device
    orig = inputs.images[fit].to(device)
    x = torch.cat([orig, orig.flip((-1,))])
    sites = [name for name, module in net.named_modules()
             if isinstance(module, nn.Conv2d) and name + ".weight" in inputs.protected]
    if len(sites) != 11:
        raise ValueError("T0264 的保护集合须包含 11 个卷积。")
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


class PooledFeatures(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net.avgpool(self.net.features(x)).flatten(1)


def readout(x, y):
    mu, my = x.mean(0), y.mean(0)
    xc, yc = x - mu, y - my
    dual = len(x) <= x.size(1)
    gram = xc @ xc.T if dual else xc.T @ xc
    penalty = .15 * gram.diagonal().mean().clamp_min(1e-7)
    gram = gram + torch.eye(len(gram), device=x.device) * penalty
    w = xc.T @ torch.linalg.solve(gram, yc) if dual else torch.linalg.solve(gram, xc.T @ yc)
    return w, my - mu @ w


def kl(z, p):
    q = (targets(p) / 4).softmax(1)
    return F.kl_div(F.log_softmax(z / 4, dim=1), q, reduction="batchmean") * 16


def stat_mode(model, mode):
    model.train(mode == "batch")
    # 临时批矩不回写到原生模型的缓冲。
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.track_running_stats = False


class Displacements:
    def __init__(self, net, inputs):
        self.groups = {}
        self.entries = []
        for name, w in net.named_parameters():
            if name not in inputs.task_parameters:
                continue
            group = name.rsplit(".", 1)[0]
            i = self.groups.setdefault(group, len(self.groups))
            self.entries.append((name, i, w.detach(), w.detach() - inputs.public_state[name].to(w)))
        self.alpha = nn.Parameter(net.conv1.weight.new_zeros(len(self.groups)))

    def params(self):
        a = self.alpha.tanh() * .75
        return {"net." + n: w + a[i] * d for n, i, w, d in self.entries}

    def diagnostics(self):
        return {n: 1 + .75 * float(self.alpha[i].tanh()) for n, i in self.groups.items()}


class RadialPath:
    def __init__(self, net, inputs):
        self.entries = []
        for name, module in net.named_modules():
            if not isinstance(module, nn.BatchNorm2d) or name + ".weight" not in inputs.task_parameters:
                continue
            pg = inputs.public_state[name + ".weight"].to(module.weight)
            pb = inputs.public_state[name + ".bias"].to(module.bias)
            g, b = module.weight.detach().clone(), module.bias.detach().clone()
            radius = (g.square() + b.square()).sqrt()
            public_radius = (pg.square() + pb.square()).sqrt()
            d = (radius.clamp_min(1e-6) / public_radius.clamp_min(1e-6)).log().clamp(-2, 2)
            self.entries.append((name, g, b, d))
        self.alpha = nn.Parameter(net.conv1.weight.new_zeros(len(self.entries)))

    def params(self):
        out = {}
        for i, (name, g, b, d) in enumerate(self.entries):
            a = self.alpha[i].tanh() * .5
            scale = (a * d).exp()
            out["net." + name + ".weight"] = g * scale
            out["net." + name + ".bias"] = b * scale
        return out

    def diagnostics(self):
        return {name: float(.5 * self.alpha[i].tanh()) for i, (name, *_values) in enumerate(self.entries)}


def fit_path(net, inputs, fit, held, path_type, check_time):
    x = inputs.images.to(net.conv1.weight)
    p = inputs.probabilities.to(net.conv1.weight)
    probe = PooledFeatures(deepcopy(net)).requires_grad_(False)
    stat_mode(probe, "batch")
    path = path_type(probe.net, inputs)
    opt = torch.optim.Adam([path.alpha], lr=.08)
    batch, steps = 48, 20
    used = set()
    losses = []
    for step in range(steps):
        check_time()
        ids = fit[(step * batch + torch.arange(2 * batch)) % len(fit)]
        used.update(ids.tolist())
        support, test = ids.split(batch)
        opt.zero_grad(set_to_none=True)
        # 第二段原实现为两次函数调用分别构造参数图。
        if path_type is Displacements:
            a = torch.func.functional_call(probe, path.params(), (x[support],))
            b = torch.func.functional_call(probe, path.params(), (x[test],))
        else:
            params = path.params()
            a = torch.func.functional_call(probe, params, (x[support],))
            b = torch.func.functional_call(probe, params, (x[test],))
        w, bias = readout(a, targets(p[support]))
        loss = kl(b @ w + bias, p[test]) + .02 * path.alpha.tanh().square().mean()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    with torch.no_grad():
        params = dict(net.named_parameters())
        for name, w in path.params().items():
            params[name.removeprefix("net.")].copy_(w)
        diag = {}
        for mode in ("batch", "fixed"):
            check_time()
            stat_mode(probe, mode)
            probe.net.load_state_dict(net.state_dict())
            a = torch.cat([probe(x[ids]) for ids in fit.split(64)])
            b = torch.cat([probe(x[ids]) for ids in held.split(64)])
            w, bias = readout(a, targets(p[fit]))
            diag[mode] = float(kl(b @ w + bias, p[held]))
        return {"coefficients": path.diagnostics(), "held_kl": diag, "construction_images": len(used),
                "probability_rows": len(used), "held_images": len(held), "diagnostic_support": len(fit),
                "supervised_steps": steps, "feature_forwards": 2 * steps, "backwards": steps,
                "ridge_solves": steps, "supervised_presentations": 2 * batch * steps,
                "diagnostic_forwards": 2 * (len(fit.split(64)) + len(held.split(64))),
                "diagnostic_solves": 2, "loss_first": losses[0], "loss_last": losses[-1]}
