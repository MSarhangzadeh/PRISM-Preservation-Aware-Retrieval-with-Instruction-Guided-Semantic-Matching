#!/usr/bin/env python
"""Download the PinPoint index images from the official Pinterest CDN URLs listed by the dataset README.

Resumable (skips files already present), 16 polite workers, 3 retries with back-off, no retry on 403/404/410.
Writes data/pinpoint/images/{signature}.jpg and data/pinpoint/download_report.json (feasibility gate D19:
>= 95 % of the needed images must be available).

    python scripts/pinpoint_download.py [--workers 16]
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "data" / "pinpoint"
UA = "Mozilla/5.0 (research dataset download; PinPoint benchmark evaluation)"


def url(sig: str) -> str:
    return f"https://i.pinimg.com/736x/{sig[:2]}/{sig[2:4]}/{sig[4:6]}/{sig}.jpg"


def fetch(sig: str) -> tuple[str, str]:
    out = ROOT / "images" / f"{sig}.jpg"
    if out.exists() and out.stat().st_size > 0:
        return sig, "exists"
    for attempt in range(3):
        try:
            req = urllib.request.Request(url(sig), headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=30) as r:
                data = r.read()
            tmp = out.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.rename(out)
            return sig, "ok"
        except urllib.error.HTTPError as e:
            if e.code in (403, 404, 410):
                return sig, f"http{e.code}"
            time.sleep(2 ** attempt)
        except Exception:
            time.sleep(2 ** attempt)
    return sig, "failed"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    (ROOT / "images").mkdir(parents=True, exist_ok=True)
    sigs = [s for s in (ROOT / "pinpoint-dataset" / "index_signatures.txt").read_text().split() if len(s) == 32]
    status: dict[str, int] = {}
    failed = []
    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        for i, (sig, st) in enumerate(ex.map(fetch, sigs)):
            status[st] = status.get(st, 0) + 1
            if st not in ("ok", "exists"):
                failed.append((sig, st))
            if (i + 1) % 5000 == 0:
                print(f"{i + 1}/{len(sigs)} {status} {time.time() - t0:.0f}s", flush=True)
    rep = {"n_index": len(sigs), "status": status, "available_frac": (status.get("ok", 0) + status.get("exists", 0)) / len(sigs), "failed": failed,
           "seconds": time.time() - t0}
    (ROOT / "download_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "failed"}))


if __name__ == "__main__":
    main()
