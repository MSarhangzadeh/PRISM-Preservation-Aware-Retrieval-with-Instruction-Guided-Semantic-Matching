"""Compute and cache every Stage II component for a split's candidate pools.

Everything that depends on the heavy dense features is computed ONCE per (split, first-stage
config, K) and kept as per-patch maps, so that change masks, fallback thresholds, correspondence
strategies and fusion weights can be explored by cheap recombination (and identical candidate
pools are guaranteed for every reranker compared on the same cache).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from prism.localization.instruction import phrase_is_localizable, split_phrases
from prism.localization.masks import phrase_relevance
from prism.retrieval.bank import SplitBank
from prism.retrieval.first_stage import TextCache, clip_sum, format_texts, ranks_from_scores
from prism.verification.edit import edit_directional, phrase_evidence
from prism.verification.preserve import grid_distance, match_scores, patch_sim

STRATEGIES = ("aligned", "nn", "local", "mnn")


@dataclass
class ComponentCache:
    name: str
    category: str
    K: int
    pool: torch.Tensor  # [Q,K] gallery indices in first-stage order
    tgt_idx: torch.Tensor  # [Q]
    rank1_full: torch.Tensor  # [Q] 1-based first-stage rank of target in the full gallery
    s1: torch.Tensor  # [Q,K] first-stage score
    s_img: torch.Tensor
    s_txt: torch.Tensor
    s_dino: torch.Tensor
    e_dir: torch.Tensor
    e_loc_abs: torch.Tensor  # phrase evidence in candidate
    e_loc_ref: torch.Tensor  # [Q] phrase evidence in reference
    fg_r: torch.Tensor  # [Q,P]
    fg_c: torch.Tensor  # [Q,K,P] fp16
    match: dict  # strategy -> (r2c [Q,K,P] fp16, c2r [Q,K,P] fp16)
    z_r: torch.Tensor  # [Q,J,P] fp16 reference phrase relevance
    z_c: torch.Tensor  # [Q,K,J,P] fp16 candidate phrase relevance
    phrase_valid: torch.Tensor  # [Q,J] bool
    phrase_lex: torch.Tensor  # [Q,J] bool (lexicon-localisable)
    phrases: list
    instructions: list
    meta: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)  # Round II components (attributes, ...) keyed by name

    @property
    def target_in_pool(self) -> torch.Tensor:
        return (self.pool == self.tgt_idx[:, None]).any(1)

    def to(self, device: str) -> "ComponentCache":
        for k, v in self.__dict__.items():
            if torch.is_tensor(v):
                setattr(self, k, v.to(device))
            elif k == "match":
                self.match = {s: (a.to(device), b.to(device)) for s, (a, b) in v.items()}
            elif k == "extra":
                self.extra = {n: (t.to(device) if torch.is_tensor(t) else t) for n, t in v.items()}
        return self


def build_phrases(instructions: list[str], J: int) -> tuple[list[list[str]], torch.Tensor, torch.Tensor]:
    phrases, valid, lex = [], torch.zeros(len(instructions), J, dtype=torch.bool), torch.zeros(len(instructions), J, dtype=torch.bool)
    for i, ins in enumerate(instructions):
        ps = list(dict.fromkeys(split_phrases(ins)))[:J]
        phrases.append(ps)
        for j, p in enumerate(ps):
            valid[i, j] = True
            lex[i, j] = phrase_is_localizable(p)
    return phrases, valid, lex


@torch.no_grad()
def compute_components(
    bank: SplitBank,
    clip_encoder,
    text_cache: TextCache,
    fs_cfg: dict,
    K: int = 100,
    J: int = 6,
    dense_variant: str = "clearclip",
    phrase_template: str = "{phrase}",
    radius: float = 3.0,
    batch: int = 16,
    strategies: tuple[str, ...] = STRATEGIES,
    store_device: str | None = None,
    s_full: torch.Tensor | None = None,
) -> ComponentCache:
    """`store_device="cpu"` keeps the large per-candidate outputs (fg_c, match maps, z_c) in host
    memory, which makes large K feasible on a shared GPU; results are identical."""
    dev = bank.device
    sdev = store_device or dev
    T = text_cache.encode(format_texts(bank, fs_cfg.get("text_template", "{caption}")), dev)
    if s_full is None:  # v1 Stage I; Round II passes precomputed Stage I scores [Q,G]
        s_full = clip_sum(bank, T, fs_cfg["alpha"])
    rank_full = ranks_from_scores(s_full)
    rank1 = rank_full[torch.arange(len(T), device=dev), torch.as_tensor(bank.tgt_idx, device=dev)] + 1
    s1, pool = s_full.topk(K, dim=1)
    del s_full, rank_full

    phrases, valid, lex = build_phrases(bank.instructions, J)
    flat = [phrase_template.format(phrase=p) for ps in phrases for p in ps]
    E = text_cache.encode(flat, dev) if flat else torch.zeros(0, 768, device=dev)
    Tp = torch.zeros(len(phrases), J, E.shape[1], device=dev)
    o = 0
    for i, ps in enumerate(phrases):
        Tp[i, : len(ps)] = E[o : o + len(ps)]
        o += len(ps)
    valid, lex = valid.to(dev), lex.to(dev)

    # dense CLIP for the whole gallery (variant derived from cached last-block input)
    Dc = torch.empty(bank.n_gallery, 256, 768, dtype=torch.float16, device=sdev)  # host-resident when sdev="cpu"
    for i in range(0, bank.n_gallery, 64):  # small chunks: the q-q attention transient scales with chunk size
        with torch.autocast("cuda", dtype=torch.float16):
            Dc[i : i + 64] = clip_encoder.dense_from_lastin(bank.clip_lastin[i : i + 64].to(dev, non_blocking=True), dense_variant).half().to(sdev)
    if sdev != dev:
        bank.clip_lastin = None  # no longer needed; frees GPU memory for large K
        torch.cuda.empty_cache()

    Q = len(T)
    G = bank.clip_g
    ref = bank.ref_idx
    out = {k: torch.empty(Q, K, device=dev) for k in ["s_img", "s_txt", "s_dino", "e_dir", "e_loc_abs"]}
    e_loc_ref = torch.empty(Q, device=dev)
    fg_c = torch.empty(Q, K, 256, dtype=torch.float16, device=sdev)
    match = {s: (torch.empty(Q, K, 256, dtype=torch.float16, device=sdev), torch.empty(Q, K, 256, dtype=torch.float16, device=sdev)) for s in strategies}
    z_r = torch.empty(Q, J, 256, dtype=torch.float16, device=dev)
    z_c = torch.empty(Q, K, J, 256, dtype=torch.float16, device=sdev)
    dist = grid_distance(dev)
    for b0 in range(0, Q, batch):
        sl = slice(b0, min(Q, b0 + batch))
        P = pool[sl]
        r = ref[sl]
        cg = G[P]  # [B,K,D]
        rg = G[r]
        out["s_img"][sl] = torch.einsum("bd,bkd->bk", rg, cg)
        out["s_txt"][sl] = torch.einsum("bd,bkd->bk", T[sl], cg)
        out["s_dino"][sl] = torch.einsum("bd,bkd->bk", bank.dino_g[r], bank.dino_g[P])
        out["e_dir"][sl] = edit_directional(T[sl], rg, cg)
        fgr, fgc = bank.fg[r], bank.fg[P]
        fg_c[sl] = fgc.half().to(sdev)
        # phrase relevance + evidence
        if Dc.device.type == "cpu":
            Dr, Dcand = Dc[r.cpu()].to(dev), Dc[P.cpu()].to(dev)
        else:
            Dr, Dcand = Dc[r], Dc[P]
        z_r[sl] = phrase_relevance(Dr, fgr, Tp[sl]).half()
        z_c[sl] = phrase_relevance(Dcand, fgc, Tp[sl][:, None].expand(-1, K, -1, -1)).half().to(sdev)
        out["e_loc_abs"][sl] = phrase_evidence(Dcand, fgc, Tp[sl], valid[sl])
        e_loc_ref[sl] = phrase_evidence(Dr, fgr, Tp[sl], valid[sl])
        # DINO patch correspondences
        dp = bank.dino_patch
        if dp.device != torch.device(dev) and dp.device.type == "cpu":
            S = patch_sim(dp[r.cpu()].to(dev), dp[P.cpu()].to(dev))
        else:
            S = patch_sim(dp[r], dp[P])
        for s in strategies:
            a, c = match_scores(S, fgr, fgc, s, dist, radius=radius)
            match[s][0][sl] = a.half().to(sdev)
            match[s][1][sl] = c.half().to(sdev)
        del S
    return ComponentCache(
        name=bank.split.name,
        category=bank.split.category,
        K=K,
        pool=pool,
        tgt_idx=torch.as_tensor(bank.tgt_idx, device=dev),
        rank1_full=rank1,
        s1=s1,
        e_loc_ref=e_loc_ref,
        fg_r=bank.fg[ref],
        fg_c=fg_c,
        match=match,
        z_r=z_r,
        z_c=z_c,
        phrase_valid=valid,
        phrase_lex=lex,
        phrases=phrases,
        instructions=bank.instructions,
        meta={"fs_cfg": fs_cfg, "K": K, "J": J, "dense_variant": dense_variant, "phrase_template": phrase_template, "radius": radius},
        **out,
    )


def load_component_cache(path, device: str = "cuda") -> ComponentCache:
    d = torch.load(path, map_location="cpu", weights_only=False)
    return ComponentCache(**d).to(device)


def slice_cache(cc: ComponentCache, K: int) -> ComponentCache:
    """Restrict a cache to the first K pool positions (Stage I order) — pools are nested in K."""
    assert K <= cc.K
    d = dict(cc.__dict__)
    for k in ("pool", "s1", "s_img", "s_txt", "s_dino", "e_dir", "e_loc_abs", "fg_c", "z_c"):
        d[k] = d[k][:, :K]
    d["match"] = {s: (a[:, :K], b[:, :K]) for s, (a, b) in cc.match.items()}
    d["K"] = K
    d["meta"] = {**cc.meta, "K": K, "sliced_from": cc.K}
    d["extra"] = {n: (t[:, :K] if torch.is_tensor(t) and t.dim() >= 2 and t.shape[1] == cc.K else t) for n, t in cc.extra.items()}
    return ComponentCache(**d)
