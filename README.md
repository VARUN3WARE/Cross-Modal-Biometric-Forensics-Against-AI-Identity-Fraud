# Cross-Modal Biometric Forensics Against AI Identity Fraud

Detect AI-generated / inconsistent identities by fusing **face**, **voice**, and **metadata** signals — not by scoring any single modality in isolation.

## Research Question

> Can we detect AI identity fraud by measuring **cross-modal inconsistencies** (e.g. face attributes disagreeing with voice attributes) rather than relying on face-only deepfake detectors?

## Approach

We build a **Cross-Modal Consistency Network**:

1. **Face branch** — ArcFace embeddings + age/gender attributes  
2. **Voice branch** — ECAPA-TDNN embeddings + voice attributes  
3. **Metadata branch** — EXIF / simulated PRNU features  
4. **Fusion MLP** — lightweight classifier: `Real Identity` vs `Synthetic / Inconsistent`

## Project Layout

```text
├── configs/              # experiment configs
├── data/                 # toy dataset (generated locally, not committed)
├── experiments/          # run outputs, ROC plots, metrics
├── notebooks/            # exploratory analysis
├── scripts/              # CLI entrypoints
└── src/
    ├── toy_dataset_generator.py
    ├── feature_extraction.py
    ├── models/           # fusion MLP
    ├── fusion/           # training / evaluation / ablations
    └── utils/
```

## Quick Start (local CPU/GPU)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1) Build the toy dataset (~100 real + 100 inconsistent pairs)
python scripts/generate_toy_dataset.py

# 2) Extract multimodal features (InsightFace / SpeechBrain when available;
#    CPU-safe fallbacks otherwise)
python scripts/extract_features.py

# 3) Train fusion ablations and write ROC / metrics
python scripts/train_fusion.py
```

Outputs land under `experiments/runs/<timestamp>/` and `experiments/figures/<timestamp>/`.

> **Note:** This repo uses a **toy dataset** by design. We do **not** pull full CelebA / VoxCeleb. The generator creates lightweight face images and audio clips so the full pipeline runs on a laptop without multi-GB downloads.

## Evaluation

Compare modality ablations on the same split:

| Setting              | Metrics      |
|----------------------|--------------|
| Face only            | Accuracy, AUC, ROC |
| Face + Voice         | Accuracy, AUC, ROC |
| Face + Voice + Meta  | Accuracy, AUC, ROC |

## Status

- [x] Project scaffold  
- [x] Toy dataset generator  
- [x] Feature extraction (ArcFace / ECAPA with laptop fallbacks)  
- [x] Fusion MLP + training loop  
- [x] Ablation study + ROC/AUC reporting  

## Citation

If you use this codebase, please cite the project title:

**Cross-Modal Biometric Forensics Against AI Identity Fraud**
