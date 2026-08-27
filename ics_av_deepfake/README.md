# ICS-AV × LipSyncTimit Integration

Implementation of **Intra-modal and Cross-modal Synchronization for Audio-visual Deepfake Detection and Temporal Localization** (ICCV 2025) adapted for your LipSyncTimit manifest.

Paper: [ICCV Open Access PDF](https://openaccess.thecvf.com/content/ICCV2025/papers/Anshul_Intra-modal_and_Cross-modal_Synchronization_for_Audio-visual_Deepfake_Detection_and_Temporal_ICCV_2025_paper.pdf)

Official code (not fully released yet): [AshutoshAnshul/ics-av-deepfake](https://github.com/AshutoshAnshul/ics-av-deepfake)

## What the paper does

Two-stage pipeline:

| Stage | Input | Goal |
|-------|-------|------|
| **1 — Pretrain** | Real videos only | Learn **VV**, **AA**, **VA** temporal sync with Gaussian-target MSE |
| **2 — Classify** | Real + fake (frozen stage-1) | Fuse cross-modal features → binary deepfake score |

Key hyperparameters from the paper: `τ=15`, segment size `15`, Gaussian `σ=1.5`, sparse-encoder variant for faster training.

## Your dataset mapping

Your `manifest.csv` (9,696 clips):

| Split | Count | Role in ICS-AV |
|-------|------:|----------------|
| Real (`label=1`, `RealVideo`) | 606 | **Stage-1 pretraining only** |
| FakeVideo-FakeAudio | 3,030 | Stage-2 + eval (FVFA-like) |
| FakeVideo-LRS2Audio | 3,030 | Stage-2 + eval (fake video, real audio) |
| FakeVideo-OriginalAudio | 3,030 | Stage-2 + eval (fake video, original audio) |

Speaker-aware splits (`train`/`val`/`test`) from your manifest builder are preserved.

## Project layout

```
ics_av_deepfake/
├── config.yaml           # paths + paper hyperparameters
├── manifest.csv          # copied from your export
├── train_pretrain.py     # stage 1
├── train_classify.py     # stage 2
├── evaluate.py           # AP/AUC + per-category breakdown
└── ics_av/
    ├── dataset.py        # manifest → frames + log-mel
    ├── encoders.py       # visual ResNet-18 + audio ViT-lite
    ├── sync_model.py     # decoder / sparse-encoder sync heads
    ├── gaussian_targets.py
    ├── pretrain.py       # VV + AA + VA (Eq. 5)
    └── classifier.py     # alternating cross-attention (Fig. 3)
```

## Setup

1. Edit `config.yaml`:

```yaml
paths:
  dataset_root: /path/to/LipSyncTimitDataset   # folder containing relpaths from manifest
```

Manifest `relpath` values look like:
`LipSyncTimit_compression23/FakeVideo-FakeAudio/Diff2Lip/...`

2. Install deps (Colab or local GPU):

```bash
cd /Users/partiksuryavanshi/Downloads/btp/ics_av_deepfake
pip install -r requirements.txt
```

## Training

```bash
# Stage 1 — real videos only (~606 train speakers' real clips)
python train_pretrain.py --config config.yaml

# Stage 2 — binary classifier, frozen pretrain
python train_classify.py --config config.yaml --pretrain-ckpt runs/pretrain/pretrain_final.pt

# Evaluation with cross-manipulation groups
python evaluate.py --split test
```

## Paper ↔ code mapping

| Paper section | Module |
|---------------|--------|
| Sec. 3.1 Gaussian targets (Eq. 2–5) | `ics_av/gaussian_targets.py`, `pretrain.py` |
| Fig. 1a three sync models (VV, AA, VA) | `pretrain.py` |
| Fig. 2 sparse encoder / decoder | `sync_model.py` (`variant` in config) |
| Fig. 3 classification fusion | `classifier.py` |
| Fig. 4 localization (BA-TFD+) | **Not yet implemented** — add if you need partial-forgery localization |

## Differences from the full paper (practical scaffold)

This repo is a **working integration scaffold** for your BTP project:

- Encoders are lightweight ResNet-18 + conv-Transformer audio (paper uses AV-HuBERT ResNet-18 + ViT). Swap in AV-HuBERT weights when available.
- Official repo is still "code to be released soon"; watch [ics-av-deepfake](https://github.com/AshutoshAnshul/ics-av-deepfake) for encoder checkpoints.
- Temporal localization module (Fig. 4) can be added on top of the same frozen pretrain features.

## Suggested BTP experiments

1. **Cross-manipulation**: train on 3 fake categories, leave one out (mirrors FakeAVCeleb protocol in paper Tab. 1).
2. **Ablation**: compare `sparse_encoder` vs `decoder` sync variants (paper: ~2h vs ~8h per epoch on A100).
3. **Ablation**: disable VV/AA during pretrain to verify intra-modal sync helps AUC (paper Sec. 4.3).
4. **Per-generator**: use manifest `generator` column (Wav2Lip, Diff2Lip, IP_LAP, etc.) for generalization analysis.

## Colab quick start

```python
!cd /content/drive/MyDrive/btp/ics_av_deepfake && pip install -q -r requirements.txt
# set config paths.dataset_root to extracted LipSyncTimit root
!python train_pretrain.py
!python train_classify.py
!python evaluate.py --split test
```
