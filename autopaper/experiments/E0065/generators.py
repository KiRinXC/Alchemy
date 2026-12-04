"""E0018 配对场的核平滑闭式更新，以及可见卷积差分的低秩先验。"""

import math
from functools import partial

import torch
from torch.nn import functional as F

EPS = 1e-8
G1_WIDTH = 4
G2_WIDTH = 9
RANK = 3
FIT_COUNT = 400


def bn_name(name):
    return name.replace(".conv", ".bn").replace(".downsample.0", ".downsample.1")


@torch.no_grad()
def reference_fields(model, images, sites):
    """在公共状态中缓存拟合原图对应的空间响应。"""
    fields = {}
    handles = [
        model.get_submodule(name).register_forward_hook(
            lambda _m, _x, out, name=name: fields.update({name: out})
        )
        for name in sites
    ]
    try:
        model.features(images)
    finally:
        for handle in handles:
            handle.remove()
    return fields


class KernelBridge:
    """用瓶颈样本关系平滑公共空间场，再把它拟合到当前网络前缀。"""

    width = G1_WIDTH

    def __init__(self, fields, probabilities):
        self.fields = fields
        self.means = {name: field.mean((2, 3)) for name, field in fields.items()}
        self.logp = probabilities.clamp_min(EPS).log()
        semantic = self.logp.softmax(1)
        self.kernel_scale = torch.pdist(semantic).square().median().clamp_min(EPS)

    def install(self, model, sites, genes):
        self.diagnostics = {}
        return [
            model.get_submodule(name).register_forward_pre_hook(partial(
                self.update, name, model.get_submodule(bn_name(name)), gene
            ))
            for name, gene in zip(sites, genes, strict=True)
        ]

    def update(self, name, bn, gene, conv, args):
        controls = gene.tanh()
        temperature = (2 * controls[0]).exp()
        width = (2 * controls[1]).exp()
        penalty = 0.15 * (3 * controls[2]).exp()
        step = torch.sigmoid(2 * controls[3])
        semantic = (self.logp / temperature).softmax(1)
        dist = torch.cdist(semantic, semantic).square()
        kernel = (-dist / (2 * self.kernel_scale * width.square())).softmax(1)
        averages = self.means[name]
        smooth = kernel @ averages
        field = self.fields[name] + (0.6 * (smooth - averages))[:, :, None, None]

        # 从所有拟合图均匀排列的空间位置取固定补丁，目标矩仍由整批图像诊断。
        height, width = field.shape[2:]
        sample = torch.arange(len(field), device=field.device)
        position = sample % (height * width)
        row, col = position // width, position % width
        kh, kw = conv.kernel_size
        sh, sw = conv.stride
        ph, pw = conv.padding
        dh, dw = conv.dilation
        padded = F.pad(args[0][:len(field)], (pw, pw, ph, ph))
        rows = row[:, None, None] * sh + torch.arange(kh, device=field.device)[None, :, None] * dh
        cols = col[:, None, None] * sw + torch.arange(kw, device=field.device)[None, None, :] * dw
        patches = padded[sample[:, None, None], :, rows, cols].permute(0, 3, 1, 2)
        x = patches.reshape(len(field), -1)
        y = field[sample, :, row, col]
        variance, mu = torch.var_mean(y, dim=0, correction=0)
        std = variance.sqrt()
        z = (y - mu) / std.clamp_min(0.03 * variance.mean().sqrt() + EPS)
        target = bn.running_mean + z * (bn.running_var + bn.eps).sqrt()

        weight = conv.weight.flatten(1)
        residual = target - x @ weight.T
        primal = x.shape[1] <= x.shape[0]
        gram = x.T @ x if primal else x @ x.T
        regularizer = penalty * gram.diagonal().mean().clamp_min(EPS)
        gram.diagonal().add_(regularizer)
        coeff, _ = torch.linalg.solve_ex(gram, x.T @ residual if primal else residual)
        correction = coeff.T if primal else coeff.T @ x
        self.diagnostics[name] = torch.stack((regularizer, correction.norm() / weight.norm().clamp_min(EPS)))
        conv.weight.add_(step * correction.reshape_as(conv.weight))


class SpectrumPrior:
    """把可见差分的尺度和前三个奇异值转化为逐层通道字典先验。"""

    width = G2_WIDTH

    def __init__(self, state, public, visible, sites, generator, device):
        scale, spectra = [], []

        def randn(*shape):
            return torch.randn(shape, generator=generator).to(device)

        for name in visible:
            task, base = state[name].to(device), public[name].to(device)
            delta = (task - base).flatten(1)
            scale.append(delta.norm() / base.norm().clamp_min(EPS))
            # 小型随机子空间迭代估算奇异谱，避免分解整个卷积矩阵。
            sketch = delta @ randn(delta.shape[1], 12)
            for _ in range(2):
                basis = torch.linalg.qr(sketch, mode="reduced").Q
                sketch = delta @ (delta.T @ basis)
            basis = torch.linalg.qr(sketch, mode="reduced").Q
            values = torch.linalg.svdvals(basis.T @ delta)[:RANK]
            spectra.append(values / values.norm().clamp_min(EPS))
        self.scale = torch.stack(scale).median()
        # CUDA 的按维中位数不支持确定性模式，在 CPU 上归约九组奇异谱。
        median_spectrum = torch.stack(spectra).cpu().median(dim=0).values.to(device)
        self.spectrum = F.normalize(median_spectrum, dim=0)
        self.dictionaries = {}
        for name in sites:
            out_channels, in_channels, height, width = public[name + ".weight"].shape
            left = F.normalize(randn(out_channels, RANK), dim=0)
            channel = F.normalize(randn(in_channels, RANK), dim=0)
            right = F.normalize(randn(in_channels * height * width, RANK), dim=0)
            self.dictionaries[name] = (left, channel, right)

    def install(self, model, sites, genes):
        self.diagnostics = {}
        handles = []
        for name, gene in zip(sites, genes, strict=True):
            conv = model.get_submodule(name)
            bn = model.get_submodule(bn_name(name))
            self.perturb(name, conv, gene)
            handles.append(conv.register_forward_hook(partial(self.align, name, bn)))
        return handles

    def perturb(self, name, conv, gene):
        left, channel, right = self.dictionaries[name]
        weight = conv.weight
        g, h, factors = gene.tanh().split(RANK)
        gain_out = (self.scale * (left @ g) * math.sqrt(len(left))).exp()
        gain_in = (self.scale * (channel @ h) * math.sqrt(len(channel))).exp()
        updated = weight * gain_out[:, None, None, None] * gain_in[None, :, None, None]
        correction = (left * (factors * self.spectrum)) @ right.T
        updated = updated + self.scale * weight.norm() * correction.reshape_as(weight)
        weight.copy_(updated)

    def align(self, name, bn, conv, args, out):
        """用拟合图的逐通道方差校准对应卷积权重。"""
        axes = (0, 2, 3)
        empirical = out[:FIT_COUNT].var(dim=axes, correction=0)
        target = bn.running_var
        gain = ((target + EPS) / (empirical + EPS)).sqrt()
        conv.weight.mul_(gain[:, None, None, None])
        aligned = conv._conv_forward(args[0], conv.weight, conv.bias)
        observed = aligned[:FIT_COUNT].var(dim=axes, correction=0)
        reachable = ((observed - target).abs() <= 1e-6 + 1e-3 * target.abs()).sum()
        self.diagnostics[name] = torch.stack((
            gain.amin(), gain.amax(), empirical.norm(), target.norm(),
            (observed - target).abs().amax(), reachable, observed.new_tensor(len(target)),
        ))
        return aligned
