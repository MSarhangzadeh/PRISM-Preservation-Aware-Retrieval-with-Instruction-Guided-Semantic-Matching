# Round III pre-registration — external confirmation on PinPoint (written BEFORE any PinPoint score)

Committed on branch `round3` on 2026-12-01, before the PinPoint index features exist and before PRISM v3 is
selected. The frozen v3 configuration (file + sha256) is appended in §6 at freeze time, still before any
PinPoint score is computed. Decision record: DECISIONS.md D19. Nothing below may change after the first
PinPoint score; any deviation is reported as a deviation.

## 1. Data
- PinPoint (Mahadev et al., CVPR 2026), repo github.com/pinterest/pinpoint-dataset @ 059d6e4ae191d3f0775cbe2e9cf77baa0e714126,
  `pinpoint_licensed.parquet`, data CC BY 4.0.
- Subset (fixed): `l1_interest ∈ {Women's Fashion, Men's Fashion, Children's Fashion}` ∧ `query_category ∈ {Swap, Negation}`
  ∧ single query image (`query_image_signature2` is "None"). Verified: 1,731 rows (Swap 1,545, Negation 186),
  311 query images.
- Index: all 109,600 signatures of `index_signatures.txt`, downloaded from the official CDN URLs. Images that fail
  to download are never retrievable (scored −∞); the fraction is reported. Feasibility gate: < 95 % available →
  switch to the Fashion200k fallback, pre-registered the same way.
- The query image stays in the index (official protocol). A run with the query image removed from each ranked
  list is a labelled diagnostic only.

## 2. Pipeline adaptations (fixed now, identical for all systems)
- Same frozen encoders and preprocessing as FashionIQ (CLIP ViT-L/14 QuickGELU, DINOv2 ViT-B/14-reg, pad-to-square 224).
- Single instruction → LinCIR prompt "a photo of $ that {instruction}"; PDV-F with the frozen `configs/stage1_v2.json`.
  S0 = 0.3·cos(img, g) + 0.7·cos(text(instruction), g).
- Stage II reranks the top-100 of Stage I v2 (identical pools for every Stage II system).
- Attribute prompts use the first garment noun of the instruction from the fixed list `GARMENT_TERMS` in
  `scripts/pinpoint_run.py`, else "outfit". e_loc phrases = `split_phrases(instruction)` (first 6).
- All Stage II weights are the frozen FashionIQ weights (no PinPoint tuning of any kind).
- Output: top-50 per row, scored with the official metric functions (`utils/metrics.py`) and the official `evaluate.py`.

## 3. Systems
S0; Stage I v2; B1 = PRISM v2 (frozen R7a); B2 = simplified v2 (frozen R7u, uniform attribute agreement);
B3 = v2 without attribute agreement (frozen R7); v3 = PRISM v3 (frozen, §6).

## 4. Hypotheses (primary metric mAP@10; "supported" = 95 % CI of the paired difference excludes 0 in the stated direction)
Primary (Holm–Bonferroni over the two, α = 0.05, using the bootstrap p = share of replicates on the wrong side × 2):
- **P3**  v3 > Stage I v2 (identical pools).
- **P4**  v3 > PRISM v2 (B1) (identical pools).
Secondary (reported with CIs, no multiplicity claim):
- P1  Stage I v2 > S0.
- P2  PRISM v2 > Stage I v2.
- P5  NegRecall@10 on the 186 Negation rows: v3 < PRISM v2 (lower is better).
- P6  v3 > B2 (simplified v2).
- P7  Benchmark-vs-architecture separation: (B1 − B2) mAP@10 on rows with an explicit preservation phrase
      (regex `same|keep|keeping|similar|still|retain|preserv`) minus the same difference on rows without one.
Descriptive: any-positive R@10, mAP@10 on Swap / Negation rows, query-image-removed diagnostic, garment-word
distribution, share of rows with parsed requirements.

## 5. Statistics and stopping
- Paired bootstrap, 2,000 replicates, resampling the 311 query-image clusters (paraphrase rows are correlated).
- One run. Re-running is allowed only after a crash or a verified bug that affects all systems equally; any such
  re-run, and its reason, is reported. No system, weight, prompt, parser rule or garment list is changed after the
  first PinPoint score.
- Internal FashionIQ numbers for v3 on devC / val are EXPLORATORY (both splits were inspected in earlier rounds).

## 6. Frozen PRISM v3 configuration
Frozen 2026-12-01, BEFORE any PinPoint feature or score existed: `configs/prism_v3_frozen.json`
(sha256 64d0ff42c5ad06bb7d5fa81fa79cfd1502411989755fe6c3d7250b6422dbefb7). System: R3-A7 final candidate (absolute comparatives + unspecified agreement); weights {"s1": 1.0, "e_loc": 0.2, "s_dino": 0.2, "e_A3abs": 0.75, "p_unspec": 0.5}; Lab measurements for lightness /
colourfulness; affirmative prompts for negated ontology values; K = 100. devA (in-sample) 48.94,
devB 48.91 (frozen v2 47.80, simplified v2 47.72, Stage I v2 46.88). Hypothesis P3/P4 refer to this file.
Note: the central v3 hypothesis components were NOT selected — the reference-relative hinge (devB −0.12 vs absolute)
and edit-gated preservation (gate weight tuned to 0) are reported as negative findings (EXPERIMENTS E-R3-4/5).
