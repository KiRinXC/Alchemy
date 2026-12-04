"""生成固定配方的原图裁剪翻转视图。"""

import torch
from torch.utils.data import DataLoader

from randomness import torch_generator

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2023, 0.1994, 0.2010)
CROP_SIZE = 32
PADDING = 4
FLIP_PROBABILITY = 0.5


def draw_views(count, generator):
    """按历史配方以全批 y、全批 x、全批翻转的顺序取样。"""
    upper = 2 * PADDING + 1
    y = torch.randint(upper, (count,), generator=generator, device="cpu")
    x = torch.randint(upper, (count,), generator=generator, device="cpu")
    flip = torch.rand(count, generator=generator, device="cpu") < FLIP_PROBABILITY
    return y, x, flip


def apply_views(images, y, x, flip):
    """以归一化前的零像素填充，再逐图切片和翻转。"""
    if images.shape[1:] != (3, CROP_SIZE, CROP_SIZE):
        raise ValueError("增强输入必须为三通道 32×32 原图。")
    zero = -images.new_tensor(MEAN) / images.new_tensor(STD)
    padded_size = CROP_SIZE + 2 * PADDING
    padded = zero[None, :, None, None].expand(len(images), 3, padded_size, padded_size).clone()
    padded[:, :, PADDING:-PADDING, PADDING:-PADDING] = images
    crops = []
    for image, top, left, horizontal in zip(padded, y.tolist(), x.tolist(), flip.tolist(), strict=True):
        crop = image[:, top:top + CROP_SIZE, left:left + CROP_SIZE]
        crops.append(crop.flip(-1) if horizontal else crop)
    return torch.stack(crops)


def schedule(fit, config, batch_size, steps):
    """按历史加载器的随机流生成固定步数的批次与增强参数。"""
    loader = DataLoader(fit, batch_size=batch_size, shuffle=True, generator=torch_generator(config))
    generator = torch.Generator().manual_seed(config.seed + 1)
    batches, views = [], []
    while len(batches) < steps:
        for batch in loader:
            batches.append(batch)
            views.append(draw_views(len(batch), generator))
            if len(batches) == steps:
                break
    return batches, views
