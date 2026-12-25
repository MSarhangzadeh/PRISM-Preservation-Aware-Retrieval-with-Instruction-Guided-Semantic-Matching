#!/usr/bin/env python3
"""Download FashionIQ images from the OFFICIAL url lists (hongwang600/fashion-iq-metadata).

The official FashionIQ README (XiaoxiaoGuo/fashion-iq) points to these lists as the
image source. Amazon returns HTTP 200 with a generic placeholder for dead products;
the metadata repo ships examples of those placeholders in `image_url/broken_links/`.
We hash-match every download against those exemplars and record the outcome in a
manifest instead of silently keeping placeholder images.

Resumable: existing files are skipped (and re-hashed into the manifest).
Stdlib only so it can run before the project environment exists.

Usage: python scripts/download_fashioniq_images.py --root data/fashioniq --workers 48
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import hashlib
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def load_url_lists(root: Path) -> dict[str, tuple[str, str]]:
    """asin -> (url, category). First occurrence wins (duplicates across lists share an image)."""
    out: dict[str, tuple[str, str]] = {}
    for cat in ("dress", "shirt", "toptee"):
        for line in (root / "image_url" / f"asin2url.{cat}.txt").read_text().splitlines():
            if not line.strip():
                continue
            asin, url = [x.strip() for x in line.split("\t") if x.strip()]
            out.setdefault(asin, (url, cat))
    return out


def placeholder_hashes(root: Path) -> set[str]:
    return {hashlib.md5(p.read_bytes()).hexdigest() for p in (root / "broken_link_examples").glob("*.jpg")}


def fetch(asin: str, url: str, dst: Path, retries: int = 4) -> tuple[str, str, int, str]:
    if dst.exists() and dst.stat().st_size > 0:
        b = dst.read_bytes()
        return asin, "cached", len(b), hashlib.md5(b).hexdigest()
    err = ""
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research dataset fetch)"})
            with urllib.request.urlopen(req, timeout=20) as r:
                b = r.read()
            if len(b) < 200:
                raise ValueError(f"tiny response {len(b)}B")
            tmp = dst.with_suffix(".part")
            tmp.write_bytes(b)
            os.replace(tmp, dst)
            return asin, "ok", len(b), hashlib.md5(b).hexdigest()
        except urllib.error.HTTPError as e:
            err = f"HTTPError {e.code}"
            if e.code in (403, 404, 410):  # permanent: dead product image, do not retry
                break
            time.sleep(1.5 * (attempt + 1))
        except Exception as e:  # noqa: BLE001 - we log every failure in the manifest
            err = f"{type(e).__name__}: {str(e)[:80]}"
            time.sleep(1.5 * (attempt + 1))
    return asin, f"fail[{err}]", 0, ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("data/fashioniq"))
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--priority", type=Path, default=None, help="text file of asins to fetch first")
    args = ap.parse_args()
    root: Path = args.root
    img_dir = root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    urls = load_url_lists(root)
    bad = placeholder_hashes(root)
    print(f"{len(urls)} unique asins; {len(bad)} placeholder hashes", flush=True)

    rows = []
    t0 = time.time()
    with cf.ThreadPoolExecutor(args.workers) as ex:
        order = list(urls)
        if args.priority is not None:
            pri = [a for a in args.priority.read_text().split() if a in urls]
            pset = set(pri)
            order = pri + [a for a in order if a not in pset]
        futs = {ex.submit(fetch, a, urls[a][0], img_dir / f"{a}.jpg"): a for a in order}
        for i, f in enumerate(cf.as_completed(futs), 1):
            asin, status, size, md5 = f.result()
            if md5 in bad:
                status = status + "+placeholder"
            rows.append((asin, urls[asin][1], urls[asin][0], status, size, md5))
            if i % 2000 == 0:
                nfail = sum(r[3].startswith("fail") for r in rows)
                nph = sum("placeholder" in r[3] for r in rows)
                print(f"{i}/{len(urls)}  fail={nfail} placeholder={nph}  {time.time()-t0:.0f}s", flush=True)
    rows.sort()
    with open(root / "download_manifest.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["asin", "first_category", "url", "status", "bytes", "md5"])
        w.writerows(rows)
    nfail = sum(r[3].startswith("fail") for r in rows)
    nph = sum("placeholder" in r[3] for r in rows)
    print(f"DONE {len(rows)} rows; fail={nfail}; placeholder={nph}; {time.time()-t0:.0f}s", flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
