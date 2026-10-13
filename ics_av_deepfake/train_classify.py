#!/usr/bin/env python3
"""Stage 2: deepfake classification with frozen sync-pretrained encoders."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from ics_av.classifier import DeepfakeClassifier
from ics_av.pretrain import PretrainModel
from ics_av.utils import load_checkpoint, load_config, make_loader, save_checkpoint


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ICS-AV stage-2 classification")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--pretrain-ckpt", default="runs/pretrain/best.pt")
    p.add_argument("--seed", type=int, default=42)
    dev_default = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--device", default=dev_default)
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def infer_features(pretrain: PretrainModel, batch: dict, device: torch.device) -> dict[str, torch.Tensor]:
    frames = batch["frames"].to(device)
    mel = batch["mel"].to(device)
    return pretrain.infer_stage2_features(frames, mel)


def run_epoch(
    pretrain: PretrainModel,
    classifier: DeepfakeClassifier,
    loader,
    device: torch.device,
    optimizer=None,
    pos_weight: torch.Tensor | None = None,
) -> dict[str, float]:
    train_mode = optimizer is not None
    classifier.train(train_mode)
    pretrain.eval()

    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight) if pos_weight is not None else nn.BCEWithLogitsLoss()
    total_loss = 0.0
    correct = 0
    total = 0
    real_correct = 0
    real_total = 0
    fake_correct = 0
    fake_total = 0

    for batch in loader:
        features = infer_features(pretrain, batch, device)
        logits = classifier(features)
        labels = batch["labels"].to(device)

        loss = bce(logits, labels)
        if train_mode:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        total_loss += float(loss.item())

        preds = (torch.sigmoid(logits) >= 0.5).long()
        labels_long = labels.long()
        correct += int((preds == labels_long).sum().item())
        total += labels.numel()

        real_mask = (labels_long == 1)
        fake_mask = (labels_long == 0)
        real_total += int(real_mask.sum().item())
        fake_total += int(fake_mask.sum().item())
        real_correct += int((preds[real_mask] == 1).sum().item()) if real_total > 0 else 0
        fake_correct += int((preds[fake_mask] == 0).sum().item()) if fake_total > 0 else 0

    avg_loss = total_loss / max(len(loader), 1)
    acc = correct / max(total, 1)
    real_acc = real_correct / max(real_total, 1) if real_total > 0 else 0.0
    fake_acc = fake_correct / max(fake_total, 1) if fake_total > 0 else 0.0
    balanced_acc = 0.5 * (real_acc + fake_acc)
    return {
        "loss": avg_loss,
        "acc": acc,
        "real_acc": real_acc,
        "fake_acc": fake_acc,
        "balanced_acc": balanced_acc,
    }


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    device = torch.device(args.device)

    set_seed(args.seed)

    sync_cfg = cfg["sync"]
    model_cfg = cfg["model"]
    train_cfg = cfg["train_classify"]

    pretrain = PretrainModel(
        feature_dim=model_cfg["feature_dim"],
        tau=sync_cfg["tau"],
        segment_size=sync_cfg["segment_size"],
        sigma=sync_cfg["sigma"],
        variant=sync_cfg["variant"],
        sync_layers=model_cfg["sync_layers"],
        n_mels=cfg["data"]["n_mels"],
    ).to(device)

    ckpt = load_checkpoint(Path(args.pretrain_ckpt), map_location=device)
    # Stage-1 checkpoints are written by train_pretrain.py's save_training_state
    # (key: "model_state_dict"). Fall back to the older "model_state" key for
    # any checkpoint saved before this format change.
    pretrain.load_state_dict(ckpt.get("model_state_dict", ckpt.get("model_state")))

    if train_cfg.get("freeze_pretrain", True):
        for p in pretrain.parameters():
            p.requires_grad = False

    classifier = DeepfakeClassifier(
        feature_dim=model_cfg["feature_dim"],
        levels=model_cfg["classifier_levels"],
        num_frames=model_cfg.get("classifier_num_frames", cfg["data"]["num_frames"]),
    ).to(device)

    train_loader = make_loader(cfg, split="train", shuffle=True, batch_size=train_cfg["batch_size"])
    val_loader = make_loader(cfg, split="val", shuffle=False, batch_size=train_cfg["batch_size"])

    # Compute pos_weight for class imbalance (LipSyncTimit ~15:1 Fake:Real ratio)
    pos_weight = None
    if "pos_weight" in train_cfg and train_cfg["pos_weight"] is not None:
        pos_weight = torch.tensor([float(train_cfg["pos_weight"])], device=device)

    opt = AdamW(classifier.parameters(), lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"])
    # Cosine scheduler annealed over the actual number of epochs
    scheduler = CosineAnnealingLR(opt, T_max=train_cfg["epochs"], eta_min=1e-5)
    out_dir = Path(cfg["paths"]["output_dir"]) / "classify"
    out_dir.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    best_balanced_acc = 0.0
    for epoch in range(1, train_cfg["epochs"] + 1):
        tr_stats = run_epoch(pretrain, classifier, train_loader, device, optimizer=opt, pos_weight=pos_weight)
        val_stats = run_epoch(pretrain, classifier, val_loader, device, optimizer=None, pos_weight=pos_weight)
        scheduler.step()
        print(
            f"Epoch {epoch:3d} | "
            f"train_loss={tr_stats['loss']:.4f} train_bacc={tr_stats['balanced_acc']:.3f} | "
            f"val_loss={val_stats['loss']:.4f} val_acc={val_stats['acc']:.3f} "
            f"val_bacc={val_stats['balanced_acc']:.3f} (real={val_stats['real_acc']:.2f}, fake={val_stats['fake_acc']:.2f}) | "
            f"lr={opt.param_groups[0]['lr']:.2e}"
        )

        # Track best model by lowest validation loss (avoids majority-class collapse)
        if val_stats["loss"] < best_val_loss:
            best_val_loss = val_stats["loss"]
            best_balanced_acc = val_stats["balanced_acc"]
            save_checkpoint(
                out_dir / "classifier_best.pt",
                model_state=classifier.state_dict(),
                pretrain_ckpt=str(args.pretrain_ckpt),
                val_loss=val_stats["loss"],
                val_acc=val_stats["acc"],
                val_balanced_acc=val_stats["balanced_acc"],
                config=cfg,
            )

    print(f"Best val loss: {best_val_loss:.4f} (balanced acc: {best_balanced_acc:.3f})")


if __name__ == "__main__":
    main()
