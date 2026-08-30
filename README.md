# Audio-Visual Deepfake Detection & Temporal Localization (BTech Project)

[![ICCV 2025 Reference](https://img.shields.io/badge/Paper-ICCV%202025-blue.svg)](https://openaccess.thecvf.com/content/ICCV2025/papers/Anshul_Intra-modal_and_Cross-modal_Synchronization_for_Audio-visual_Deepfake_Detection_and_Temporal_ICCV_2025_paper.pdf)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)

An implementation and adaptation of **Intra-modal and Cross-modal Synchronization for Audio-visual Deepfake Detection and Temporal Localization (ICS-AV)** (ICCV 2025) applied to the **LipSyncTIMIT** dataset.

> **Scope:** This project implements the paper's Sec. 3.1 (intra-/cross-modal synchronization pretraining) and Sec. 3.2 (deepfake classification) only. The paper's Sec. 3.3 temporal localization module (boundary/confidence maps, BA-TFD+-style fusion, NMS) is **not implemented**. Additionally, this project pretrains and classifies on the same dataset (LipSyncTIMIT, via its own train/val/test splits), whereas the paper pretrains on VoxCeleb2/LRS2 and evaluates classification cross-dataset on FakeAVCeleb/KoDF/DFDC. Reported metrics here are therefore **not directly comparable** to the paper's benchmark numbers — this is a paper-faithful implementation of the *methodology* in Sections 3.1–3.2, evaluated under a different experimental protocol with lighter-weight encoder backbones (see `ics_av/encoders.py`).

---

## 📌 Project Overview

Deepfake generation methods often introduce subtle desynchronizations within and across audio and visual modalities. This project leverages a two-stage pipeline:

1. **Stage 1 — Self-Supervised Pretraining (Real Videos Only)**:
   - Learns intra-modal (**Visual-Visual**, **Audio-Audio**) and cross-modal (**Visual-Audio**) synchronization.
   - Utilizes Gaussian-target Mean Squared Error (MSE) modeling with temporal segments ($\tau=15$, $\sigma=1.5$).
   - Supports both `decoder` and `sparse_encoder` sync model variants.

2. **Stage 2 — Binary Classification (Real + Fake Videos)**:
   - Freezes Stage 1 pre-trained synchronization encoders.
   - Fuses multi-modal features via alternating cross-attention mechanisms to generate a unified deepfake confidence score.

---

## 📂 Repository Structure

```
.
├── ics_av_deepfake/
│   ├── config.yaml           # Global paths & hyperparameter configurations
│   ├── manifest.csv          # LipSyncTIMIT dataset manifest (9,696 video clips)
│   ├── requirements.txt      # Python dependencies
│   ├── train_pretrain.py     # Stage 1 pretraining script
│   ├── train_classify.py     # Stage 2 classifier training script
│   ├── evaluate.py           # Evaluation script (AUC/AP metrics & per-category analysis)
│   ├── Colab_ICS_AV_Training.ipynb # Google Colab notebook for GPU execution
│   └── ics_av/
│       ├── dataset.py        # Video frame & Log-Mel spectrogram data loader
│       ├── encoders.py       # Visual (ResNet-18) & Audio (ViT-lite) feature extractors
│       ├── sync_model.py     # Synchronization decoders & sparse-encoders
│       ├── gaussian_targets.py# Gaussian target generation for temporal sync
│       ├── pretrain.py       # Intra & Cross-modal pretraining objectives
│       ├── classifier.py     # Cross-attention fusion classification head
│       └── utils.py          # Utility helpers & checkpoint management
├── LipSyncTimit_Manifest_Builder (1).ipynb # Manifest creation & split builder
├── Intra-Modal_and_Cross-Modal_Synchronization_for_Audio-Visual_Deepfake_Detection_and_Temporal_Localization.pdf # ICCV 2025 Paper
├── Joint_Audio-Visual_Deepfake_Detection.pdf # Related Work / Reference Paper
└── README.md
```

---

## 📊 Dataset Mapping (LipSyncTIMIT)

The dataset manifest (`ics_av_deepfake/manifest.csv`) contains **9,696 clips** organized as follows:

| Subset | Clip Count | Role in Training / Evaluation |
| :--- | :---: | :--- |
| **Real** (`label=1`, `RealVideo`) | 606 | **Stage-1 Pretraining** & Stage-2 Real baseline |
| **FakeVideo-FakeAudio** | 3,030 | Stage-2 Classifier & Evaluation |
| **FakeVideo-LRS2Audio** | 3,030 | Stage-2 Classifier & Evaluation |
| **FakeVideo-OriginalAudio** | 3,030 | Stage-2 Classifier & Evaluation |

Speaker-aware disjoint splits (`train`, `val`, `test`) ensure robust validation across unseen speakers and manipulation tools (e.g., Wav2Lip, Diff2Lip, IP_LAP).

---

## 🚀 Quick Start Guide

### 1. Installation

Clone the repository and install required Python dependencies:

```bash
git clone https://github.com/pratik-0302/Btech-project.git
cd Btech-project/ics_av_deepfake
pip install -r requirements.txt
```

### 2. Configuration

Edit `ics_av_deepfake/config.yaml` to point `dataset_root` to your local LipSyncTIMIT directory:

```yaml
paths:
  dataset_root: /path/to/LipSyncTimitDataset
```

### 3. Execution Pipeline

```bash
# Step 1: Pretrain Stage 1 on real video clips
python train_pretrain.py --config config.yaml

# Step 2: Train Stage 2 Binary Classifier (frozen pretrain weights)
python train_classify.py --config config.yaml --pretrain-ckpt runs/pretrain/pretrain_final.pt

# Step 3: Evaluate model performance on unseen test split
python evaluate.py --split test
```

---

## 📑 References & Acknowledgments

- **ICS-AV Paper**: [Intra-modal and Cross-modal Synchronization for Audio-visual Deepfake Detection and Temporal Localization](https://openaccess.thecvf.com/content/ICCV2025/papers/Anshul_Intra-modal_and_Cross-modal_Synchronization_for_Audio-visual_Deepfake_Detection_and_Temporal_ICCV_2025_paper.pdf) (ICCV 2025)
- **Official Repository**: [AshutoshAnshul/ics-av-deepfake](https://github.com/AshutoshAnshul/ics-av-deepfake)
