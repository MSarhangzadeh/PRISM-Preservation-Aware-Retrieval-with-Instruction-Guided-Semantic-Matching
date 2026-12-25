"""Image measurements used as comparative evidence (Round III): CIELAB lightness / chroma over non-white pixels.

Single implementation shared by the offline FashionIQ tables (scripts/r3_attr_tables.py), PinPoint
(scripts/pinpoint_features.py) and the online pipeline (uploaded references).
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from prism.encoders.preprocess import PreprocessConfig, geometric


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """rgb uint8 [..., 3] -> CIELAB (D65) float32 [..., 3]."""
    c = rgb.astype(np.float32) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]], np.float32)
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883], np.float32)
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], -1)


def lab_stats_image(im: Image.Image, pre: PreprocessConfig) -> np.ndarray:
    """[L* mean, L* median, chroma mean, foreground fraction] over non-white pixels of the pad-to-square image."""
    a = np.asarray(geometric(im.convert("RGB"), pre), dtype=np.uint8)
    fg = a.min(axis=2) < pre.fg_threshold
    if fg.sum() < 50:
        return np.array([np.nan, np.nan, np.nan, fg.mean()], np.float32)
    lab = srgb_to_lab(a[fg])
    chroma = np.sqrt(lab[:, 1] ** 2 + lab[:, 2] ** 2)
    return np.array([lab[:, 0].mean(), np.median(lab[:, 0]), chroma.mean(), fg.mean()], np.float32)
