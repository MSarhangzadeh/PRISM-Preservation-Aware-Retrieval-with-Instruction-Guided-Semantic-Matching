"""Real-model integration tests (skipped without GPU or feature cache)."""
import random

import numpy as np
import pytest
import torch

from prism.utils import PROJECT_ROOT

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU")


@pytest.fixture(scope="module")
def setup():
    from prism.datasets.fashioniq import FashionIQ
    from prism.encoders.models import ClipEncoder, DinoEncoder, EncoderConfig
    from prism.evaluation.harness import load_config, open_store

    cfg = load_config()
    try:
        store = open_store(cfg)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no complete feature store: {e}")
    enc = EncoderConfig(**cfg["encoders"])
    return cfg, store, FashionIQ(PROJECT_ROOT / cfg["data"]["fashioniq_root"]), ClipEncoder(enc), DinoEncoder(enc)


def test_cached_features_match_fresh_encoding(setup):
    from prism.encoders.preprocess import ImageDataset, PreprocessConfig

    cfg, store, fiq, clip, dino = setup
    random.seed(0)
    rows = sorted(random.sample(range(len(store.asins)), 24))
    paths = [fiq.image_path(store.asins[i]) for i in rows]
    ds = ImageDataset(paths, PreprocessConfig(**cfg["preprocess"]))
    xc = torch.stack([ds[i][0] for i in range(len(ds))]).cuda()
    xd = torch.stack([ds[i][1] for i in range(len(ds))]).cuda()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        g, lastin = clip.encode_image(xc, return_lastin=True)
        c, p = dino.encode_image(xd)
    np.testing.assert_allclose(store.array("clip_global")[rows], g.cpu().numpy(), atol=2e-3)
    np.testing.assert_allclose(store.array("dino_cls")[rows], c.cpu().numpy(), atol=2e-3)
    cos = (torch.from_numpy(store.array("dino_patch")[rows].astype(np.float32)).cuda() * p).sum(-1)
    assert float(cos.min()) > 0.995
    # dense CLIP derived from the cached last-block input equals dense from the fresh pass
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        d_cache = clip.dense_from_lastin(torch.from_numpy(store.array("clip_lastin")[rows]).cuda(), "clearclip")
        d_fresh = clip.dense_from_lastin(lastin, "clearclip")
    cos_d = (d_cache * d_fresh).sum(-1)
    # fp16 storage of the last-block input causes small per-patch deviations (worst patch ~0.993)
    assert float(cos_d.mean()) > 0.999 and float(cos_d.min()) > 0.99, (float(cos_d.mean()), float(cos_d.min()))
    # global features are unit norm
    assert np.allclose(np.linalg.norm(store.array("clip_global")[rows], axis=1), 1, atol=1e-3)


def test_dense_variants_differ_and_are_normalised(setup):
    cfg, store, fiq, clip, dino = setup
    x = torch.from_numpy(store.array("clip_lastin")[:4]).cuda()
    outs = {}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for v in ["vanilla", "valueonly", "maskclip", "clearclip"]:
            outs[v] = clip.dense_from_lastin(x, v).float()
            assert outs[v].shape == (4, 256, 768)
            assert torch.allclose(outs[v].norm(dim=-1), torch.ones(4, 256, device="cuda"), atol=1e-3)
    assert float((outs["vanilla"] - outs["clearclip"]).abs().mean()) > 1e-3


def test_pseudo_token_path_matches_encode_text(setup):
    """Injecting the word embedding of '$' itself must reproduce encode_text (causal mask intact)."""
    from prism.retrieval.textual_inversion import PSEUDO_TOKEN_ID, encode_with_pseudo

    cfg, store, fiq, clip, dino = setup
    m = clip.model
    prompts = ["a photo of $ that is red and has long sleeves", "a photo of $"]
    tok = clip.tokenizer(prompts).cuda()
    ident = m.token_embedding(torch.tensor([PSEUDO_TOKEN_ID], device="cuda")).expand(len(prompts), -1)
    with torch.no_grad():
        a = torch.nn.functional.normalize(encode_with_pseudo(m, tok, ident).float(), dim=-1)
        b = torch.nn.functional.normalize(m.encode_text(tok).float(), dim=-1)
    assert float((a * b).sum(-1).min()) > 0.9999


def test_unnormalised_reference_from_cache(setup):
    from prism.encoders.preprocess import ImageDataset, PreprocessConfig
    from prism.retrieval.textual_inversion import ref_unnormalised

    cfg, store, fiq, clip, dino = setup
    rows = [0, 7, 99]
    ds = ImageDataset([fiq.image_path(store.asins[i]) for i in rows], PreprocessConfig(**cfg["preprocess"]))
    x = torch.stack([ds[i][0] for i in range(len(ds))]).cuda()
    with torch.no_grad():
        direct = clip.model.encode_image(x).float()
        cached = ref_unnormalised(clip.model, torch.from_numpy(store.array("clip_lastin")[rows]).cuda())
    cos = torch.nn.functional.cosine_similarity(direct, cached)
    assert float(cos.min()) > 0.9999
    assert float(((cached.norm(dim=-1) / direct.norm(dim=-1)) - 1).abs().max()) < 5e-3
