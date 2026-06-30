# Efficient Label-Noise Detection in ImageNet-1K

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-Academic-informational.svg)](#license)

A multi-stage pipeline for identifying mislabeled samples in the ImageNet-1K training set. Combines model ensembling, similarity analysis, and VLM verification to discover label errors with **78% precision** at a rate of **~60,000 errors per GPU-hour**.

## Table of Contents

- [Pipeline Overview](#pipeline-overview)
- [Results](#results)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Models Used](#models-used)
- [Human Review Workflow](#human-review-workflow)
- [Configuration](#configuration)
- [Evaluation Metrics](#evaluation-metrics)
- [License](#license)

## Pipeline Overview

```
Stage 1: Model-Based Screening          Stage 2: Similarity Analysis
┌──────────────────────────────┐        ┌──────────────────────────────┐
│ 4 classifiers on 1.28M imgs  │        │ ConvNeXt-B features (1024D)  │
│ · Confidence scoring         │        │ · FAISS Flat index           │
│ · Entropy analysis           │        │ · Train/val conflict detect  │
│ · Ensemble KL divergence     │        │ · Intra-class outlier detect │
│ → Top-50K candidates         │        │ → 49K conflicts + 65K outliers│
└──────────────┬───────────────┘        └──────────────┬───────────────┘
               │                                       │
               └──────────────┬────────────────────────┘
                              │ merge + deduplicate
                              ▼
               ┌──────────────────────────────┐
               │ Stage 3: VLM Verification     │
               │ · OpenCLIP ViT-B/32           │
               │ · Zero-shot + prompt ensemble │
               │ · Confidence gap ranking      │
               │ → 142,885 ranked candidates   │
               └──────────────┬───────────────┘
                              │
                              ▼
               ┌──────────────────────────────┐
               │ Human Review (HTML tool)      │
               │ · 4-button decisions          │
               │ · Keyboard shortcuts (1-4,J)  │
               │ · Real-time progress + CSV    │
               │ → 156 confirmed errors        │
               └──────────────────────────────┘
```

Stages 1 and 2 run independently on the full training set; their outputs are merged before Stage 3. Stage 3 performs VLM verification on the combined candidate pool, producing a ranked list for prioritized human review.

## Results

| Metric | Value |
|---|---|
| Images analyzed | 1,281,167 (full ImageNet-1K train) |
| Candidates flagged (Stage 1+2 merged) | 142,885 |
| Samples manually reviewed | 200 |
| **Confirmed label errors** | **156** |
| **Precision** | **78.0%** |
| Estimated errors in full pool | ~111,500 |
| GPU consumption | 1.86 GPU-hours (RTX 4090) |
| Human effort | 1.5 hours |
| Efficiency | ~60,000 errors / GPU-hour |

Key output files in [`example_results/`](example_results/):

| File | Description |
|---|---|
| `final_label_errors.csv` | 156 confirmed label errors |
| `review_sheet_20260630_2210.csv` | 200 reviewer decisions |
| `stage3_vlm_verification.csv` | 142,885 VLM verification results |
| `stage1_screening.csv` | Stage 1 output (50K) |
| `stage2_conflicts.csv` | Stage 2 train/val conflicts (49K) |
| `stage2_outliers.csv` | Stage 2 intra-class outliers (65K) |
| `review.html` | Interactive review demo |

## Quick Start

### Prerequisites

- Python 3.10+, CUDA 12.1+
- ImageNet-1K dataset (train + val)
- ~24 GB GPU memory (tested on RTX 4090)

### Installation

```bash
git clone <repo-url>
cd CV-Project
pip install -r requirements.txt
```

### Configure Dataset Paths

```bash
export IMAGENET_TRAIN="/path/to/imagenet/train"
export IMAGENET_VAL="/path/to/imagenet/val"
```

Or edit `config.py` directly.

### Run

```bash
# Full pipeline (all 3 stages)
python pipeline.py

# Individual stages
python scripts/run_screening.py
python scripts/run_similarity.py
python scripts/run_verification.py --input outputs/results/stage1_screening.csv
```

Stage 1 inference results are cached after the first run; subsequent runs skip re-computation.

## Project Structure

```
├── pipeline.py                     # Main orchestrator
├── config.py                       # Centralized configuration
├── requirements.txt
│
├── src/
│   ├── data/
│   │   ├── dataset.py              # DataLoader with path tracking
│   │   ├── download.py             # Dataset validation
│   │   └── imagenet_zh.py          # EN→ZH class name translations
│   ├── screening/
│   │   ├── model_based.py          # Stage 1: ensemble inference & scoring
│   │   └── ensemble.py             # Disagreement metrics
│   ├── similarity/
│   │   ├── feature_extraction.py   # ConvNeXt-B feature extraction
│   │   └── analysis.py             # Stage 2: FAISS search & detection
│   ├── verification/
│   │   ├── vlm.py                  # Stage 3: OpenCLIP verification
│   │   └── manual_review.py        # Review stats & final export
│   └── utils/
│       ├── metrics.py              # Resource & detection metrics
│       └── logging_utils.py        # Logging setup
│
├── scripts/
│   ├── run_screening.py            # Standalone Stage 1
│   ├── run_similarity.py           # Standalone Stage 2
│   ├── run_verification.py         # Standalone Stage 3
│   ├── export_review_package.py    # Build interactive HTML review page
│   └── setup_imagenet.sh           # Dataset setup helper
│
├── example_results/                # Key result files (CSV + HTML)
│   ├── final_label_errors.csv      # 156 confirmed label errors
│   ├── review_sheet_*.csv          # Human review records
│   ├── stage1_screening.csv        # Stage 1 output
│   ├── stage2_conflicts.csv        # Stage 2 train/val conflicts
│   ├── stage2_outliers.csv         # Stage 2 intra-class outliers
│   ├── stage3_vlm_verification.csv # Stage 3 VLM verification (143K)
│   └── review.html                 # Interactive review demo
│
└── outputs/                        # Runtime outputs (auto-generated)
    ├── cache/                      # Cached features & model weights
    ├── results/                    # Stage outputs & review sheets
    └── logs/                       # Pipeline run logs
```

## Models Used

| Stage | Model | Source |
|---|---|---|
| 1 — Screening | ResNet-50, ViT-B/16, ConvNeXt-Base, EfficientNet-V2-S | torchvision (ImageNet-1K weights) |
| 2 — Similarity | ConvNeXt-Base (1024-dim features) | torchvision |
| 3 — Verification | OpenCLIP ViT-B/32 | LAION-2B (`laion2b_s34b_b79k`) |

All models are used off-the-shelf without fine-tuning.

## Human Review Workflow

### 1. Export Review Package

```bash
python scripts/export_review_package.py \
    --input outputs/results/stage3_vlm_verification.csv \
    --output outputs/review_package \
    --samples 200
# Produces: outputs/review_package.zip (~20 MB)
```

### 2. Review in Browser

Extract the zip, open `review.html`, and classify each image:

| Button | Meaning |
|---|---|
| **CORRECT\*2** | Pipeline alert correct, CLIP label correct → confirmed noise |
| **CORRECT** | Pipeline alert correct, but CLIP label incorrect |
| **INCORRECT** | Pipeline alert wrong → false alarm |
| **UNCLEAR** | Cannot determine |

Keyboard shortcuts: `1`–`4` for decisions, `J` to jump to first unreviewed sample.

### 3. Analyze Results

Place the completed CSV in the project directory and run:

```bash
python -c "
import pandas as pd
from src.verification.manual_review import compute_review_statistics, export_final_errors

df = pd.read_csv('review_sheet_YYYYMMDD_HHMM.csv', comment='#')
stats = compute_review_statistics(df)
for k, v in stats.items():
    print(f'  {k}: {v}')

export_final_errors(df, 'outputs/results/final_label_errors.csv')
"
```

## Configuration

All parameters are in `config.py` (see `PipelineConfig` dataclass):

| Group | Key Parameters |
|---|---|
| Screening | `models`, `confidence_threshold` (0.65), `top_k_uncertain` (50,000) |
| Similarity | `feature_extractor`, `index_type` (Flat), `similarity_threshold` (0.95) |
| VLM | `model_name` (ViT-B-32), `pretrained` (laion2b_s34b_b79k) |
| Paths | `imagenet_train`, `imagenet_val`, `output_dir` |

## Evaluation Metrics

| Metric | Formula |
|---|---|
| Precision | (CORRECT\*2 + CORRECT) / Total reviewed |
| Errors / GPU-hour | Confirmed errors ÷ GPU time |
| Errors / human-hour | Confirmed errors ÷ Review time |

## License

This project is for academic and research purposes. ImageNet requires separate access through [image-net.org](https://image-net.org/).

