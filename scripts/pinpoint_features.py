#!/usr/bin/env python
"""PinPoint feature extraction with the SAME frozen encoders / preprocessing as FashionIQ.

--pass index : every index image -> artifacts/pinpoint/{clip_g,dino_cls}.npy [N,768] fp16, fg.npy [N,256] fp16,
               lab.npy [N,4] (L* mean, L* median, chroma mean, foreground fraction), done.npy; plus the CLIP
               last-block input of the query images (query_lastin.npy [Nq,257,1024] fp16) for LinCIR.
--pass dense : ClearCLIP dense features [256,768] fp16 for the images listed in artifacts/pinpoint/dense_needed.txt
               (the union of the Stage I top-K pools) -> dense.npy memmap + dense_index.json.
Missing images (download failures) are recorded and get NaN rows.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from PIL import Image

from prism.encoders.models import ClipEncoder, DinoEncoder, EncoderConfig
from prism.encoders.preprocess import CLIP_MEAN, CLIP_STD, IMAGENET_MEAN, IMAGENET_STD, PreprocessConfig, foreground_grid, geometric, load_rgb, to_tensor
from prism.attributes.measure import srgb_to_lab
from prism.evaluation.harness import load_config
from prism.utils import PROJECT_ROOT, get_logger

log = get_logger("pp_feat")
PP = PROJECT_ROOT / "data" / "pinpoint"
OUT = PROJECT_ROOT / "artifacts" / "pinpoint"




class DS(torch.utils.data.Dataset):
    def __init__(self, sigs, pre, with_lab=True):
        self.sigs, self.pre, self.with_lab = sigs, pre, with_lab

    def __len__(self):
        return len(self.sigs)

    def __getitem__(self, i):
        p = PP / "images" / f"{self.sigs[i]}.jpg"
        try:
            im = geometric(load_rgb(p), self.pre)
            ok = True
        except Exception:
            im = Image.new("RGB", (self.pre.size, self.pre.size), (255, 255, 255))
            ok = False
        a = np.asarray(im, dtype=np.uint8)
        lab = np.full(4, np.nan, np.float32)
        if ok and self.with_lab:
            fg = a.min(axis=2) < self.pre.fg_threshold
            if fg.sum() >= 50:
                L = srgb_to_lab(a[fg])
                c = np.sqrt(L[:, 1] ** 2 + L[:, 2] ** 2)
                lab = np.array([L[:, 0].mean(), np.median(L[:, 0]), c.mean(), fg.mean()], np.float32)
        return (to_tensor(im, CLIP_MEAN, CLIP_STD), to_tensor(im, IMAGENET_MEAN, IMAGENET_STD),
                torch.from_numpy(foreground_grid(im, self.pre)), torch.from_numpy(lab), ok, i)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pass", dest="which", choices=["index", "dense"], required=True)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    cfg = load_config()
    pre = PreprocessConfig(**cfg["preprocess"])
    enc = EncoderConfig(**cfg["encoders"])
    OUT.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    clip = ClipEncoder(enc, dev)
    sigs = [s for s in (PP / "pinpoint-dataset" / "index_signatures.txt").read_text().split() if len(s) == 32]
    t0 = time.time()
    if args.which == "index":
        N = len(sigs)
        mm = {n: np.lib.format.open_memmap(OUT / f"{n}.npy", mode="w+", dtype=np.float16 if n != "lab" else np.float32, shape=s)
              for n, s in (("clip_g", (N, 768)), ("dino_cls", (N, 768)), ("fg", (N, 256)), ("lab", (N, 4)))}
        ok_all = np.zeros(N, bool)
        dino = DinoEncoder(enc, dev)
        dl = torch.utils.data.DataLoader(DS(sigs, pre), batch_size=args.batch, num_workers=args.workers, pin_memory=True)
        for xc, xd, fg, lab, ok, idx in dl:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                g, _ = clip.encode_image(xc.to(dev, non_blocking=True))
                dc, _ = dino.encode_image(xd.to(dev, non_blocking=True))
            idx = idx.numpy()
            mm["clip_g"][idx] = g.half().cpu().numpy()
            mm["dino_cls"][idx] = dc.half().cpu().numpy()
            mm["fg"][idx] = fg.numpy().astype(np.float16)
            mm["lab"][idx] = lab.numpy()
            ok_all[idx] = ok.numpy()
        for m in mm.values():
            m.flush()
        np.save(OUT / "ok.npy", ok_all)
        (OUT / "index_signatures.json").write_text(json.dumps(sigs))
        # query images: CLIP last-block input for LinCIR's unnormalised reference embedding
        import pandas as pd

        df = pd.read_parquet(PP / "pinpoint-dataset" / "pinpoint_licensed.parquet")
        qs = sorted(set(df.query_image_signature))
        ql = np.lib.format.open_memmap(OUT / "query_lastin.npy", mode="w+", dtype=np.float16, shape=(len(qs), 257, 1024))
        dl = torch.utils.data.DataLoader(DS(qs, pre, with_lab=False), batch_size=32, num_workers=4)
        for xc, _, _, _, ok, idx in dl:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                _, lastin = clip.encode_image(xc.to(dev), return_lastin=True)
            ql[idx.numpy()] = lastin.half().cpu().numpy()
        ql.flush()
        (OUT / "query_signatures.json").write_text(json.dumps(qs))
        rep = {"n_index": N, "n_ok": int(ok_all.sum()), "n_query_images": len(qs), "seconds": time.time() - t0, "gpu": torch.cuda.get_device_name(0)}
    else:
        need = [s for s in (OUT / "dense_needed.txt").read_text().split() if s]
        mm = np.lib.format.open_memmap(OUT / "dense.npy", mode="w+", dtype=np.float16, shape=(len(need), 256, 768))
        dl = torch.utils.data.DataLoader(DS(need, pre, with_lab=False), batch_size=64, num_workers=args.workers, pin_memory=True)
        for xc, _, _, _, ok, idx in dl:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                _, lastin = clip.encode_image(xc.to(dev, non_blocking=True), return_lastin=True)
                d = clip.dense_from_lastin(lastin, "clearclip")
            mm[idx.numpy()] = d.half().cpu().numpy()
        mm.flush()
        (OUT / "dense_index.json").write_text(json.dumps({s: i for i, s in enumerate(need)}))
        rep = {"n_dense": len(need), "seconds": time.time() - t0, "gpu": torch.cuda.get_device_name(0)}
    (OUT / f"features_{args.which}_report.json").write_text(json.dumps(rep, indent=1))
    log.info(rep)


if __name__ == "__main__":
    main()
