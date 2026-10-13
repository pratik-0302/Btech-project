#!/usr/bin/env python3
"""Evaluate ICS-AV classifier with cross-manipulation breakdown on LipSyncTimit."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm import tqdm

from ics_av.classifier import DeepfakeClassifier
from ics_av.pretrain import PretrainModel
from ics_av.utils import load_checkpoint, load_config, make_loader


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ICS-AV evaluation")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--pretrain-ckpt", default="runs/pretrain/best.pt")
    p.add_argument("--classifier-ckpt", default="runs/classify/classifier_best.pt")
    p.add_argument("--split", default="test")
    dev_default = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--device", default=dev_default)
    return p.parse_args()


@torch.no_grad()
def collect_scores(
    pretrain: PretrainModel,
    classifier: DeepfakeClassifier,
    loader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    pretrain.eval()
    classifier.eval()

    scores: list[float] = []
    labels: list[int] = []
    categories: list[str] = []

    for batch in tqdm(loader, desc="Evaluating"):
        frames = batch["frames"].to(device)
        mel = batch["mel"].to(device)
        feats = pretrain.infer_stage2_features(frames, mel)
        logits = classifier(feats)
        probs = torch.sigmoid(logits).cpu().numpy()

        scores.extend(probs.tolist())
        labels.extend(batch["labels"].numpy().astype(int).tolist())
        categories.extend([m["category"] for m in batch["meta"]])

    return np.array(scores), np.array(labels), categories


def metrics_for_mask(scores: np.ndarray, labels: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    s = scores[mask]
    y = labels[mask]
    if len(np.unique(y)) < 2:
        return {"ap": float("nan"), "auc": float("nan"), "n": int(mask.sum())}
    return {
        "ap": float(average_precision_score(y, s)),
        "auc": float(roc_auc_score(y, s)),
        "n": int(mask.sum()),
    }


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    device = torch.device(args.device)

    sync_cfg = cfg["sync"]
    model_cfg = cfg["model"]

    pretrain = PretrainModel(
        feature_dim=model_cfg["feature_dim"],
        tau=sync_cfg["tau"],
        segment_size=sync_cfg["segment_size"],
        sigma=sync_cfg["sigma"],
        variant=sync_cfg["variant"],
        sync_layers=model_cfg["sync_layers"],
        n_mels=cfg["data"]["n_mels"],
    ).to(device)
    _pretrain_ckpt = load_checkpoint(Path(args.pretrain_ckpt), map_location=device)
    pretrain.load_state_dict(_pretrain_ckpt.get("model_state_dict", _pretrain_ckpt.get("model_state")))

    classifier = DeepfakeClassifier(
        feature_dim=model_cfg["feature_dim"],
        levels=model_cfg["classifier_levels"],
        num_frames=model_cfg.get("classifier_num_frames", cfg["data"]["num_frames"]),
    ).to(device)
    classifier.load_state_dict(
        load_checkpoint(Path(args.classifier_ckpt), map_location=device)["model_state"]
    )

    loader = make_loader(cfg, split=args.split, shuffle=False, batch_size=8)
    scores, labels, categories = collect_scores(pretrain, classifier, loader, device)

    overall = metrics_for_mask(scores, labels, np.ones(len(labels), dtype=bool))
    print(f"\nOverall ({args.split}): AP={overall['ap']:.3f} AUC={overall['auc']:.3f} n={overall['n']}")

    groups = cfg["eval"]["manipulation_groups"]
    cats = np.array(categories)
    for name, cat in groups.items():
        # Evaluate each fake manipulation category against RealVideo
        mask = (cats == cat) | (cats == "RealVideo")
        m = metrics_for_mask(scores, labels, mask)
        fake_count = int((labels[mask] == 0).sum())
        real_count = int((labels[mask] == 1).sum())
        print(f"  {name:12s} ({cat} vs Real): AP={m['ap']:.3f} AUC={m['auc']:.3f} n={m['n']} (fakes={fake_count}, reals={real_count})")

    real_mask = cats == "RealVideo"
    real_scores = scores[real_mask]
    real_acc = float((real_scores >= 0.5).mean()) if len(real_scores) > 0 else 0.0
    print(f"  {'RealVideo':12s}: n={real_mask.sum()} Real-Recall/Accuracy={real_acc:.3f} (mean_prob={real_scores.mean():.3f})")


if __name__ == "__main__":
    main()
