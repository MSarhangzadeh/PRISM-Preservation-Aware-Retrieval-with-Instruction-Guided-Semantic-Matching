<div align="center">

# PRISM

**Preservation-Aware Retrieval with Instruction-Guided Semantic Matching**

[Paper](docs/PRISM_Paper.pdf) · [Program report](PRISM_Program_Report.pdf) · [Results](#results) · [Quick start](#quick-start) · [Reproduction](#reproduction)

Ida Fallah Ardalani · Mohammad Sarhangzadeh · Amirreza M. Shebly  
Bilkent University · CS 533 Information Retrieval Systems

</div>

> “The shirt is black in color with white skulls” + “is darker in color”

Given a reference shirt and this instruction, a search engine can return the original shirt because it looks so similar. PRISM checks the requested changes separately from visual resemblance. In the example below, the annotated target moves from **rank 21 to 2**, while the unchanged reference falls from **4 to 12**.

![PRISM retrieves a shortlist, checks instruction satisfaction and visual agreement, then reranks the candidates.](docs/figures/architecture.png)

## How it works

1. **Retrieve 100 candidates.** [LinCIR and PDV-F](src/prism/retrieval/) combine the reference and instruction in frozen CLIP space. The shortlist sets a hard limit on which targets can be promoted.
2. **Check the edit.** A [rule-based parser](src/prism/attributes/intent.py) identifies required values, exclusions and comparisons. Attribute predictions, colour measurements and ClearCLIP patches provide visual evidence.
3. **Rank the matches.** [PRISM](src/prism/reranking/intent_scoring.py) compares unmentioned attributes and DINOv2 image features with the reference. It standardises five signals within each shortlist and combines them using [fixed weights](configs/prism_v3_frozen.json).

PRISM requires no additional model training or LLM calls at inference. The experiments use pretrained encoders and weights selected on FashionIQ training queries.

## Results

### FashionIQ

We evaluated 6,016 validation queries with the reference retained. The three rankings below share the same candidates. Recall is averaged equally over dress, shirt and top & tee. **Avg** is the mean of the two recall cutoffs.

| Ranking | Recall@10 | Recall@50 | Avg |
|:--|--:|--:|--:|
| Stage I · PDV-F with LinCIR | 31.58% | 51.25% | 41.42% |
| Global CLIP–DINOv2 fusion | 31.37% | 50.87% | 41.12% |
| **PRISM** | **32.68%** | **53.54%** | **43.11%** |

PRISM improves Avg over global fusion by **1.99 percentage points** (paired 95% bootstrap interval 1.56–2.45). The FashionIQ analysis is exploratory because validation results informed development. The [paper](docs/PRISM_Paper.pdf) includes the wider benchmark comparison.

### What changes in the ranked list?

![FashionIQ examples comparing global fusion and PRISM for exclusion, comparison and a failure case. Green outlines mark annotated targets and dashes mark references.](docs/figures/retrieval.png)

The green outline marks the annotated target. The dashed outline marks the original image. These examples were selected to illustrate large rank changes in both directions.

| Query | Global fusion → PRISM | What happened |
|:--|:--:|:--|
| Longer sleeves, no collar | **14 → 4** | The target enters the top five when both constraints are checked. |
| Longer, darker print | **11 → 2** | The target preserves the sleeveless cut while matching the requested changes. |
| Pink, sleeveless and shorter | **4 → 13** | Reference agreement favours competing pink tops. FashionIQ credits only the annotated target. |

### PinPoint

On the [pre-registered fashion subset](configs/r3_preregistration.md), we used 1,731 queries from 311 reference images with the configuration frozen.

| Ranking | P@1 ↑ | mAP@10 ↑ | Negative recall@10 ↓ |
|:--|--:|--:|--:|
| Stage I | **0.0878** | 0.0859 | **0.1893** |
| PRISM | 0.0803 | **0.0960** | 0.1898 |

PRISM improved mAP@10 by **0.0101** (95% interval 0.0050–0.0166). Precision at rank one fell, and the evidence for better exclusion remains inconclusive.

<details>
<summary><strong>Ablations, reference bias and inference cost</strong></summary>

Removing structured instruction evidence reduced FashionIQ Avg by 1.65 points. Shuffling requirements across queries reduced it by 2.96 points. Selective preservation showed no clear advantage over randomly selected attribute families.

<p align="center"><img src="docs/figures/ablation.png" width="660" alt="Frequency of returning the original reference at rank one and in the top ten across four systems"></p>

Removing both reference terms reduced the frequency of returning the unchanged reference first from 37.3% to 25.8%. Recall@10 cannot detect a swap between the first and second results.

On a Tesla T4 with 3,817 cached dress images, median query latency was 29.0 ms and the 95th percentile was 43.7 ms across 200 single-query runs. Peak GPU memory was 4.5 GB. Moving dense features to host memory raised median latency to 78.7 ms.

</details>

## Quick start

Run the release check with Python 3.11 or later. It uses the standard library and requires no GPU, data or model downloads.

```bash
git clone https://github.com/MSarhangzadeh/PRISM-Preservation-Aware-Retrieval-with-Instruction-Guided-Semantic-Matching.git prism
cd prism
python check_release.py
```

Expected output: `5 frozen file checks and 11 parser tests passed.`

Try the parser on an instruction from the test suite:

```bash
PYTHONPATH=src python -c "from prism.attributes.intent import parse_intent; print(sorted(parse_intent('has blue stripes and not purple and is darker').keys()))"
```

```text
['+color:blue', '+pattern:striped', '-color:purple', 'cmp:lightness:-1']
```

## Reproduction

The paper's final system is **R3-A7**. [The program report](PRISM_Program_Report.pdf) maps each stage to its implementation and explains the output files. The scripts under `demo/` are development interfaces for earlier configurations.

### Setup for experiments

Use a CUDA-compatible PyTorch build for your machine. The original environment used CUDA 12.8 and Python 3.11. The following commands assume a POSIX shell.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0 torchvision==0.26.0
python -m pip install -r requirements.txt
export PYTHONPATH=src:scripts
python -m pytest -q
```

Datasets, model weights, derived features and experiment outputs are excluded. Obtain them under their respective terms. The original cache for FashionIQ alone required tens of GB. Some analysis and demo scripts expect precomputed files from earlier development runs.

### FashionIQ

Place official FashionIQ captions, image splits and images under `data/fashioniq/` following `src/prism/datasets/fashioniq.py`. Use the [FashionIQ annotations](https://github.com/XiaoxiaoGuo/fashion-iq). The original experiments recovered missing images from the Plachta/FashionIQ mirror. The external LinCIR and SEARLE checkpoints belong in `artifacts/checkpoints/` as `lincir_large.pt` and `SEARLE_ViT-L14.pt`. See the model loaders for the expected checksums.

With data and checkpoints available, use the frozen configurations. The v2 steps build the shared shortlist and component caches for the final verifier.

```bash
python scripts/extract_features.py --splits val,devA,devB,devC
python scripts/run_stage1_v2.py --mode eval --split val
python scripts/build_components_v2.py --split val --K 100
python scripts/r3_attr_tables.py
python scripts/r3_study.py --mode eval --split val
python scripts/r3_generators.py --split val
```

Read the R3-A7 row. The reported validation scores are 32.68% R@10, 53.54% R@50 and 43.11% Avg. The reference remains in the gallery. Scores are averaged equally over the three garment categories. Results depend on gallery availability. The validation analysis was exploratory.

### PinPoint

Obtain the [official PinPoint](https://github.com/pinterest/pinpoint-dataset) dataset metadata and evaluation code under `data/pinpoint/pinpoint-dataset/`. Review `configs/r3_preregistration.md` before running the frozen evaluation. Image retrieval and feature extraction require substantial disk space and network access.

```bash
python scripts/pinpoint_download.py
python scripts/pinpoint_features.py --pass index
python scripts/pinpoint_run.py --stage stage1
python scripts/pinpoint_features.py --pass dense
python scripts/pinpoint_run.py --stage stage2
python scripts/pinpoint_score.py
```

The paper reports mAP@10 of 0.0960 for the fashion subset, compared with 0.0859 for Stage I. See [the two-page program report](PRISM_Program_Report.pdf) for the software structure and limitations.

### Where to find the outputs

| Path under `outputs/results/` | Contents |
|:--|:--|
| `val_r3_study.json` | FashionIQ retrieval metrics, subgroup analyses and paired comparisons |
| `val_r3_ranks.npz` | Per-query ranks by category and method |
| `pinpoint/pinpoint_hypotheses.json` | PinPoint hypothesis tests |

The published results are documented in the [project paper](docs/PRISM_Paper.pdf). The program package excludes third-party datasets, checkpoints and generated feature caches.
