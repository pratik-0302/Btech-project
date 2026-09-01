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
) -> tuple[float, float]:
    train_mode = optimizer is not None
    classifier.train(train_mode)
    pretrain.eval()

    bce = nn.BCEWithLogitsLoss()
    total_loss = 0.0
    correct = 0
    total = 0

    for batch in loader:
        features = infer_features(pretrain, batch, device)
        logits = classifier(features)
        labels = batch["labels"].to(device)

        if train_mode:
            loss = bce(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())

        preds = (torch.sigmoid(logits) >= 0.5).long()
        correct += int((preds == labels.long()).sum().item())
        total += labels.numel()

    avg_loss = total_loss / max(len(loader), 1) if train_mode else 0.0
    acc = correct / max(total, 1)
    return avg_loss, acc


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

    opt = AdamW(classifier.parameters(), lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"])
    # Matches the authors' reference (model/class_model.py::
    # ClassificationModel.configure_optimizers): AdamW + CosineAnnealingLR.
    scheduler = CosineAnnealingLR(opt, T_max=1000, eta_min=1e-5)
    out_dir = Path(cfg["paths"]["output_dir"]) / "classify"
    out_dir.mkdir(parents=True, exist_ok=True)

    best_acc = 0.0
    for epoch in range(1, train_cfg["epochs"] + 1):
        tr_loss, tr_acc = run_epoch(pretrain, classifier, train_loader, device, optimizer=opt)
        _, val_acc = run_epoch(pretrain, classifier, val_loader, device, optimizer=None)
        scheduler.step()
        print(
            f"Epoch {epoch} | train_loss={tr_loss:.4f} train_acc={tr_acc:.3f} val_acc={val_acc:.3f} lr={opt.param_groups[0]['lr']:.2e}"
        )

        if val_acc >= best_acc:
            best_acc = val_acc
            save_checkpoint(
                out_dir / "classifier_best.pt",
                model_state=classifier.state_dict(),
                pretrain_ckpt=str(args.pretrain_ckpt),
                val_acc=val_acc,
                config=cfg,
            )

    print(f"Best val accuracy: {best_acc:.3f}")


if __name__ == "__main__":
    main()
