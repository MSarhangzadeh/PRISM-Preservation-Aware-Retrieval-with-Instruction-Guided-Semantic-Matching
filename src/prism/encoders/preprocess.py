"""Image preprocessing shared by CLIP and DINOv2 encoders.

FashionIQ product images are portrait (typically ~300x445) on a white background. The default
CLIP transform (resize short side + centre crop) cuts off the top and bottom of the garment —
precisely where collars and hems are. We therefore default to `pad`: pad to a square with the
background colour, then resize. `crop` is kept as a configurable alternative (DECISIONS.md D3).

Both encoders use a 224x224 input and patch size 14 -> a common 16x16 patch grid, so change
masks computed in CLIP space transfer to DINOv2 patches without resampling.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class PreprocessConfig:
    size: int = 224
    mode: str = "pad"  # "pad" | "crop"
    pad_value: int = 255  # FashionIQ background is white
    fg_threshold: int = 240  # pixel counts as foreground if any channel < threshold

    def as_dict(self) -> dict:
        return {"size": self.size, "mode": self.mode, "pad_value": self.pad_value, "fg_threshold": self.fg_threshold}


def load_rgb(path) -> Image.Image:
    im = Image.open(path)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    return im.convert("RGB")


def geometric(im: Image.Image, cfg: PreprocessConfig) -> Image.Image:
    """Square, resized RGB image (before normalisation)."""
    w, h = im.size
    if cfg.mode == "pad":
        s = max(w, h)
        canvas = Image.new("RGB", (s, s), (cfg.pad_value,) * 3)
        canvas.paste(im, ((s - w) // 2, (s - h) // 2))
        return canvas.resize((cfg.size, cfg.size), Image.BICUBIC)
    if cfg.mode == "crop":
        s = min(w, h)
        scale = cfg.size / s
        im = im.resize((max(cfg.size, round(w * scale)), max(cfg.size, round(h * scale))), Image.BICUBIC)
        w, h = im.size
        left, top = (w - cfg.size) // 2, (h - cfg.size) // 2
        return im.crop((left, top, left + cfg.size, top + cfg.size))
    raise ValueError(cfg.mode)


def to_tensor(im: Image.Image, mean, std) -> torch.Tensor:
    a = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)
    m = torch.tensor(mean).view(3, 1, 1)
    s = torch.tensor(std).view(3, 1, 1)
    return (a - m) / s


def foreground_grid(im: Image.Image, cfg: PreprocessConfig, grid: int = 16) -> np.ndarray:
    """Fraction of non-background pixels in each cell of a grid x grid partition (float32, [grid*grid])."""
    a = np.asarray(im, dtype=np.uint8)
    fg = (a.min(axis=2) < cfg.fg_threshold).astype(np.float32)
    ps = cfg.size // grid
    fg = fg[: ps * grid, : ps * grid].reshape(grid, ps, grid, ps).mean(axis=(1, 3))
    return fg.reshape(-1)


class ImageDataset(torch.utils.data.Dataset):
    """Returns CLIP tensor, DINO tensor and foreground grid for each path."""

    def __init__(self, paths: list, cfg: PreprocessConfig, grid: int = 16):
        self.paths = paths
        self.cfg = cfg
        self.grid = grid

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        im = geometric(load_rgb(self.paths[i]), self.cfg)
        return (
            to_tensor(im, CLIP_MEAN, CLIP_STD),
            to_tensor(im, IMAGENET_MEAN, IMAGENET_STD),
            torch.from_numpy(foreground_grid(im, self.cfg, self.grid)),
        )
