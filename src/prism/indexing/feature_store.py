"""On-disk feature cache.

One store per (encoder config, preprocessing config). Keyed by `stable_hash` of both, so any change
to model or preprocessing produces a new directory (cache invalidation by construction).

Layout  artifacts/features/<key>/
    meta.json            configs + asin list order + per-array shapes/dtypes
    clip_global.npy      [N, 768]      float32  (L2-normalised)
    clip_lastin.npy      [N, 257, 1024] float16 (input to CLIP's last block; dense variants derived on GPU)
    dino_cls.npy         [N, 768]      float32  (L2-normalised)
    dino_patch.npy       [N, 256, 768] float16  (L2-normalised)
    fg.npy               [N, 256]      float16  (foreground fraction per patch)
    done.npy             [N]           bool     (resumability)

Arrays are numpy memmaps: extraction writes in place and can resume after interruption.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from prism.utils import PROJECT_ROOT, stable_hash

ARRAYS = {
    "clip_global": ((768,), np.float32),
    "clip_lastin": ((257, 1024), np.float16),
    "dino_cls": ((768,), np.float32),
    "dino_patch": ((256, 768), np.float16),
    "fg": ((256,), np.float16),
    "done": ((), np.bool_),
}


@dataclass
class FeatureStore:
    root: Path
    asins: list[str]
    meta: dict

    @staticmethod
    def key(enc_cfg: dict, pre_cfg: dict) -> str:
        return stable_hash({"enc": enc_cfg, "pre": pre_cfg})

    @classmethod
    def create_or_open(cls, enc_cfg: dict, pre_cfg: dict, asins: list[str], base: Path | None = None) -> "FeatureStore":
        base = base or PROJECT_ROOT / "artifacts" / "features"
        root = base / cls.key(enc_cfg, pre_cfg)
        root.mkdir(parents=True, exist_ok=True)
        mp = root / "meta.json"
        if mp.exists():
            meta = json.loads(mp.read_text())
            old = meta["asins"]
            oldset = set(old)
            new = [a for a in asins if a not in oldset]  # append-only: existing rows never move
            if new:
                cls._grow(root, len(old), len(old) + len(new))
                meta["asins"] = old + new
                mp.write_text(json.dumps(meta))
        else:
            meta = {"enc": enc_cfg, "pre": pre_cfg, "asins": asins}
            for name, (shape, dt) in ARRAYS.items():
                np.lib.format.open_memmap(root / f"{name}.npy", mode="w+", dtype=dt, shape=(len(asins), *shape))
            mp.write_text(json.dumps(meta))
        return cls(root, meta["asins"], meta)

    @staticmethod
    def _grow(root: Path, n_old: int, n_new: int) -> None:
        for name, (shape, dt) in ARRAYS.items():
            old = np.load(root / f"{name}.npy", mmap_mode="r")
            new = np.lib.format.open_memmap(root / f"{name}.new.npy", mode="w+", dtype=dt, shape=(n_new, *shape))
            new[:n_old] = old[:n_old]
            if name == "done":
                new[n_old:] = False
            new.flush()
            del old, new
            (root / f"{name}.new.npy").replace(root / f"{name}.npy")

    def array(self, name: str, mode: str = "r") -> np.memmap:
        return np.load(self.root / f"{name}.npy", mmap_mode=mode)

    def index(self) -> dict[str, int]:
        return {a: i for i, a in enumerate(self.asins)}

    def size_bytes(self) -> int:
        return sum((self.root / f"{n}.npy").stat().st_size for n in ARRAYS)
