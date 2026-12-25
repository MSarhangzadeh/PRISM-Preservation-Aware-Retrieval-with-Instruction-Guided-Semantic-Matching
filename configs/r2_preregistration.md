# Round II pre-registration — devC confirmation (written BEFORE any devC result exists)

Date: 2026-11-30. devC manifest sha256 34387df73735814e7aa15b10b7b680e19fd79f2c6b5576e7def1ffb1f60f7db5
(configs/devC_manifest.json). Frozen systems: configs/prism_v2_frozen.json, configs/stage1_v2.json,
configs/r2_systems_frozen.json, configs/prism_frozen.json / ablations_frozen.json (v1). All weights were
tuned on devA; devB was used as secondary development data. devC is evaluated ONCE with these files.

Metric: macro Avg = (R@10 + R@50)/2 over dress/shirt/toptee; paired bootstrap (2,000 resamples within
category) 95% CI. A hypothesis is "supported" if the CI excludes 0 in the predicted direction.

| ID | Hypothesis (devC) | Systems | devB evidence |
|---|---|---|---|
| C1 | Stage I v2 beats v1 Stage I (R@10, R@50) | pdvf_lincir vs S0 | +4.97 R@10 [4.13, 5.75] |
| C2 | PRISM v2 Stage II improves its own Stage I (identical pools) | R7a vs R0 | +0.92 [+0.61, +1.23] |
| C3 | attribute components add value beyond global CLIP–DINO fusion | R7a vs R2 | +0.53 (R7a 47.80 vs R2 47.27) |
| C4 | instruction-conditioned attribute weights beat UNIFORM weights | R7a vs R7u | +0.08 [−0.13, +0.32] (expected null) |
| C5 | instruction-conditioned attribute weights beat SHUFFLED weights | R7a vs R7s | +0.22 [+0.02, +0.42] |
| C6 | v1 spatial mask beats unmasked dense preservation (v2 pools) | R4 vs R3 | +0.13 [−0.08, +0.36] (expected null) |
| C7 | PRISM v2 beats v1 Stage II on identical v2 pools | R7a vs R4 | +0.34 [+0.03, +0.67] |
| C8 | full PRISM v2 beats full PRISM v1 (each with its own Stage I) | v2 vs v1 A8 | not yet measured |

No result on devC will be used to change any configuration. val (inspected in Round I) is reported
as exploratory only.
