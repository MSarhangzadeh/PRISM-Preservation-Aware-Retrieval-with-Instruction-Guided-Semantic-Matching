# PRISM program report

The system takes a reference garment and a relative description as input and returns a ranked list of gallery images. It uses frozen models throughout. The final configuration is R3-A7. The repository also includes earlier research scripts used to construct baselines.

## Data flow

1. The dataset and encoder modules under src/prism load category splits, prepare white-padded images and cache CLIP and DINOv2 features. The retrieval module constructs a query and scores the gallery. Stage I retains the top 100 candidates.
2. The attributes module defines the clothing vocabulary, parses each caption into requirements and measures visual attributes. The reranking module evaluates these requirements and combines the scores with local evidence and reference agreement. The frozen weights are in configs/prism_v3_frozen.json.
3. The evaluation module computes target ranks, recall and paired comparisons. The scripts directory contains the FashionIQ and PinPoint experiments, generator comparisons and latency measurements. Run instructions and data prerequisites are in README.md.
4. The tests directory contains synthetic unit tests and integration checks that require local features or GPU access. The demo directory contains development interfaces for earlier versions. The frozen experiment scripts are the entry points for the paper.

## Interpreting results

The primary comparison retains the reference and holds the candidate list fixed. A target outside the shortlist cannot be promoted. The parser is specific to English fashion queries. Runtime depends on feature placement, available hardware and gallery size. Cached features, third-party datasets, model weights and private development records are excluded from this package.
