"""GPU integration test: the ONLINE v3 pipeline (demo) reproduces the OFFLINE v3 evaluation ranks exactly.

The offline caches were computed in fp16 on GPU, so exact agreement is required on the GPU path. (On the CPU path
the text encoder and dense features run in fp32; 1 of 45 sampled val queries then moves by one rank — E-R3-10.)
"""
import random

import numpy as np
import pytest
import torch

from prism.utils import PROJECT_ROOT

RANKS = PROJECT_ROOT / "outputs" / "results" / "val_r3_ranks.npz"
V3 = "R3-A7 final candidate (absolute comparatives + unspecified agreement)"

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or not RANKS.exists(), reason="needs CUDA and the offline v3 val ranks")


def test_online_v3_matches_offline_on_gpu():
    from prism.datasets.splits import build_all_splits
    from prism.evaluation.harness import load_config
    from prism.pipeline import Gallery, Models

    off = np.load(RANKS)[f"{V3}||toptee"]
    sp = build_all_splits(load_config(), which=("val",))[0]["val_toptee"]
    g = Gallery(Models("cuda"), "toptee")
    qis = random.Random(1).sample(range(len(sp.queries)), 8) + [300]  # 300 = the query that flips on the CPU path
    for qi in qis:
        q = sp.queries[qi]
        res = g.query(g.gallery_ref(g.asins.index(q.reference)), (q.captions[0], q.captions[1] if len(q.captions) > 1 else ""), K=100, run_v1=False)
        t = g.asins.index(q.target)
        online = res.v3.index(t) + 1 if t in res.v3 else None
        expected = int(off[qi]) if off[qi] <= 100 else None
        assert online == expected, (q.qid, online, expected)
