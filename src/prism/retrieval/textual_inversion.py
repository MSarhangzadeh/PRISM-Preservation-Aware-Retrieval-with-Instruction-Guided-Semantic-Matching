"""Textual-inversion Stage I: LinCIR / SEARLE-XL / Pic2Word mapping networks + PDV-F fusion.

Provenance and verification: docs/round2/agentA_stage1.md (Agent A inspected the official code):
  * LinCIR (Gu et al., CVPR 2024) `lincir_large.pt` from the official NAVER HF repo
    `navervision/zeroshot-cir-models` (sha256 5ba98d52…); SEARLE-XL (Baldrati et al., ICCV 2023)
    `SEARLE_ViT-L14.pt` from the official GitHub release (sha256 0ce31fb8…). Both φ: 768→3072→3072→768
    MLP (GELU, dropout off at eval). Pic2Word: third-party mirror only (provenance unverified).
  * φ consumes the UNNORMALISED projected CLS embedding (LinCIR utils.py l.94; l2_normalize flag off
    by default). Our cache stores L2-normalised globals, so the unnormalised vector is recomputed
    from the cached last-block input (cos ≥ 0.99998 to a direct forward).
  * FashionIQ protocol of SEARLE/LinCIR validate.py: captions stripped of ".?, ", prompts
    "a photo of $ that {c1} and {c2}" and the reversed order, normalised average.
  * Pseudo-token injection reimplemented on the open_clip text tower with the causal mask (LinCIR's
    HF helper silently drops the causal mask under transformers ≥ 5 — never use it here).
  * PDV-F (Tursun et al., arXiv 2502.07215, Alg. 1, App. B):
      q = normalise((1−β)(img + α_I·pdv) + β(base + α_T·pdv)),  pdv = comp − base,
    where base = encoding of "a photo of $". For unit vectors this is a 3-term linear score.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from prism.utils import PROJECT_ROOT

CKPTS = {
    "lincir": ("lincir_large.pt", "5ba98d52db7a5e9a78f9ba7436991235477b89544caf246e4659642bf9b409bd"),
    "searle": ("SEARLE_ViT-L14.pt", "0ce31fb8eecaad95cdf60287dbad2ac9f968d79b74559f11b462701ce4693b95"),
}
PSEUDO_TOKEN_ID = 259  # '$' in the CLIP BPE vocabulary (open_clip and OpenAI clip agree)


class Phi(nn.Module):
    """SEARLE-XL / LinCIR mapping network (state-dict keys layers.{0,3,6}.*)."""

    def __init__(self, d: int = 768, h: int = 3072):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Dropout(0.5), nn.Linear(h, h), nn.GELU(), nn.Dropout(0.5), nn.Linear(h, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


def sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_phi(method: str, device: str = "cuda", verify: bool = True) -> Phi:
    fname, digest = CKPTS[method]
    path = PROJECT_ROOT / "artifacts" / "checkpoints" / fname
    if verify and sha256(path) != digest:
        raise RuntimeError(f"checksum mismatch for {path}")
    phi = Phi()
    phi.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["Phi"])
    return phi.eval().to(device)


@torch.no_grad()
def ref_unnormalised(clip_model, lastin: torch.Tensor) -> torch.Tensor:
    """Unnormalised projected CLS embedding [B,768] from cached last-block input [B,257,1024]."""
    v = clip_model.visual
    h = v.transformer.resblocks[-1](lastin.float())
    pooled, _ = v._pool(h)
    return pooled @ v.proj


@torch.no_grad()
def encode_with_pseudo(clip_model, tokens: torch.Tensor, pseudo: torch.Tensor, token_id: int = PSEUDO_TOKEN_ID) -> torch.Tensor:
    """open_clip text path with the word embedding at the first placeholder replaced by `pseudo`."""
    m = clip_model
    x = m.token_embedding(tokens)
    pos = (tokens == token_id).int().argmax(dim=1)
    x = x.clone()
    x[torch.arange(x.shape[0]), pos] = pseudo.to(x.dtype)
    x = x + m.positional_embedding.to(x.dtype)
    x = m.transformer(x, attn_mask=m.attn_mask)
    x = m.ln_final(x)
    return x[torch.arange(x.shape[0]), tokens.argmax(dim=-1)] @ m.text_projection


def _strip(c: str) -> str:
    return c.strip().strip(".?, ").strip()


@torch.no_grad()
def composed_queries(
    clip_encoder, phi: Phi, ref_u: torch.Tensor, captions: list[tuple[str, ...]], batch: int = 256, base: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unit-norm (comp, base) for each query (SEARLE/LinCIR FashionIQ protocol, both caption orders).

    Both caption orders are encoded in ONE text-encoder pass. `base` ("a photo of $") depends only on
    the reference image; pass a precomputed (offline) value to skip its encoding online."""
    model, tok = clip_encoder.model, clip_encoder.tokenizer
    dev = ref_u.device
    comps, bases = [], []
    for i in range(0, len(captions), batch):
        caps = captions[i : i + batch]
        p = phi(ref_u[i : i + batch].float())
        c1 = [_strip(c[0]) for c in caps]
        c2 = [_strip(c[1]) if len(c) > 1 else "" for c in caps]

        def enc_pairs(prompts, pseudo):
            with torch.autocast("cuda", dtype=torch.float16, enabled=torch.device(dev).type == "cuda"):
                e = encode_with_pseudo(model, tok(prompts).to(dev), pseudo)
            return F.normalize(e.float(), dim=-1)

        n = len(caps)
        prompts = [f"a photo of $ that {x} and {y}" for x, y in zip(c1, c2)] + [f"a photo of $ that {y} and {x}" for x, y in zip(c1, c2)]
        if base is None:
            prompts += ["a photo of $"] * n
            ab = enc_pairs(prompts, p.repeat(3, 1))
            bases.append(ab[2 * n :])
        else:
            ab = enc_pairs(prompts, p.repeat(2, 1))
            bases.append(base[i : i + batch])
        comps.append(F.normalize(ab[:n] + ab[n : 2 * n], dim=-1))
    return torch.cat(comps), torch.cat(bases)


def pdv_f(base: torch.Tensor, comp: torch.Tensor, img: torch.Tensor, a_i: float = 1.1, a_t: float = 1.0, beta: float = 0.6) -> torch.Tensor:
    pdv = comp - base
    return F.normalize((1 - beta) * (img + a_i * pdv) + beta * (base + a_t * pdv), dim=-1)
