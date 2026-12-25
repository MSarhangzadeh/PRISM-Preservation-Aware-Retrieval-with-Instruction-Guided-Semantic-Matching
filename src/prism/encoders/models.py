"""Frozen CLIP and DINOv2 encoders.

CLIP: OpenAI ViT-L/14 via open_clip **with QuickGELU** (the OpenAI weights were trained with
QuickGELU; open_clip's default `ViT-L-14` config uses GELU and warns about the mismatch —
using it silently degrades features). Same backbone as Pic2Word / SEARLE / LinCIR.

Dense CLIP features (for instruction-guided localisation and localised edit verification) are
computed training-free by modifying ONLY the last transformer block, following the line of work
showing that CLIP's final-layer patch tokens are poorly localised (MaskCLIP, ClearCLIP):
  * "vanilla":   standard final tokens  -> ln_post -> proj
  * "maskclip":  official MaskCLIP (Zhou et al., ECCV 2022): value path only, residual AND FFN kept:
                 v = out_proj(v(ln_1(x))) + x;  v = v + FFN(ln_2(v))
  * "valueonly": value path without residual/FFN = ClearCLIP repo's "MaskCLIP" option with
                 ignore_residual=True. (Round I called this variant "maskclip" — corrected in Round II
                 after Agent B compared against the official code; see DECISIONS.md D11.)
  * "clearclip": q-q self attention:  out_proj(softmax(q q^T) v)  (no residual, no FFN) — matches the
                 official ClearCLIP last block exactly (verified by Agent B).
All variants are then passed through ln_post and the visual projection into the joint space.

DINOv2: ViT-B/14 with registers (torch.hub facebookresearch/dinov2, `dinov2_vitb14_reg`). Registers
remove the high-norm artefact tokens that otherwise corrupt patch-level matching (Darcet et al.).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class EncoderConfig:
    clip_model: str = "ViT-L-14-quickgelu"
    clip_pretrained: str = "openai"
    dino_model: str = "dinov2_vitb14_reg"
    dense_variant: str = "clearclip"

    def as_dict(self) -> dict:
        return self.__dict__.copy()


class ClipEncoder(torch.nn.Module):
    def __init__(self, cfg: EncoderConfig, device: str = "cuda"):
        super().__init__()
        import open_clip

        self.cfg = cfg
        model, _, _ = open_clip.create_model_and_transforms(cfg.clip_model, pretrained=cfg.clip_pretrained)
        self.model = model.eval().to(device)
        self.tokenizer = open_clip.get_tokenizer(cfg.clip_model)
        self.device = device

    # ----------------------------------------------------------------- text
    @torch.no_grad()
    def encode_text(self, texts: list[str], batch_size: int = 256) -> torch.Tensor:
        out = []
        for i in range(0, len(texts), batch_size):
            tok = self.tokenizer(texts[i : i + batch_size]).to(self.device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.device.startswith("cuda")):
                e = self.model.encode_text(tok)
            out.append(F.normalize(e.float(), dim=-1))
        return torch.cat(out)

    # ---------------------------------------------------------------- image
    @torch.no_grad()
    def encode_image(
        self, x: torch.Tensor, dense: str | None = None, return_lastin: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Returns (global [B,D] normalised, dense [B,P,D] normalised | last-block input [B,1+P,W] | None)."""
        v = self.model.visual
        x = v._embeds(x)
        blocks = v.transformer.resblocks
        for blk in blocks[:-1]:
            x = blk(x)
        x_full = blocks[-1](x)
        pooled, _ = v._pool(x_full)
        g = F.normalize((pooled @ v.proj).float(), dim=-1)
        if return_lastin:
            return g, x
        if dense is None:
            return g, None
        return g, self.dense_from_lastin(x, dense)

    @torch.no_grad()
    def dense_from_lastin(self, x: torch.Tensor, variant: str) -> torch.Tensor:
        """Dense joint-space patch features [B,P,D] (L2-normalised) from the cached last-block input."""
        v = self.model.visual
        last = v.transformer.resblocks[-1]
        x = x.to(next(last.parameters()).dtype) if not torch.is_autocast_enabled() else x
        if variant == "vanilla":
            tok = v.ln_post(last(x))[:, 1:]
        else:
            tok = v.ln_post(self._last_block_dense(last, x, variant)[:, 1:])
        return F.normalize((tok @ v.proj).float(), dim=-1)

    @staticmethod
    def _last_block_dense(blk, x: torch.Tensor, variant: str) -> torch.Tensor:
        a = blk.attn
        h = blk.ln_1(x)
        q, k, vv = F.linear(h, a.in_proj_weight, a.in_proj_bias).chunk(3, dim=-1)
        if variant == "valueonly":
            return a.out_proj(vv)
        if variant == "maskclip":
            v = a.out_proj(vv) + x
            return v + blk.ls_2(blk.mlp(blk.ln_2(v)))
        if variant == "clearclip":
            N, L, C = h.shape
            q_ = q.reshape(N, L, a.num_heads, -1).transpose(1, 2)
            v_ = vv.reshape(N, L, a.num_heads, -1).transpose(1, 2)
            att = (q_ @ q_.transpose(-1, -2)) * a.scale
            o = att.softmax(-1) @ v_
            o = o.transpose(1, 2).reshape(N, L, C)
            return a.out_proj(o)
        raise ValueError(variant)


class DinoEncoder(torch.nn.Module):
    def __init__(self, cfg: EncoderConfig, device: str = "cuda"):
        super().__init__()
        self.model = torch.hub.load("facebookresearch/dinov2", cfg.dino_model, verbose=False).eval().to(device)
        self.device = device

    @torch.no_grad()
    def encode_image(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (CLS [B,D] normalised, patch tokens [B,P,D] normalised)."""
        out = self.model.forward_features(x)
        cls = F.normalize(out["x_norm_clstoken"].float(), dim=-1)
        pt = F.normalize(out["x_norm_patchtokens"].float(), dim=-1)
        return cls, pt
