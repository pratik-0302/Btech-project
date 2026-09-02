#!/usr/bin/env python3
"""Tiny overfit experiment (behavioral validation, no architecture/training-code changes).

Uses the actual project code (ics_av.*) unmodified, against fixed deterministic
manifest subsets. Standalone script, not part of the tracked project.

Run on a GPU (e.g. Colab) -- on CPU, a single VisualEncoder forward pass at the
real config (T=64, 224x224, with the Conv3d frontend) takes ~114s/sample, making
a 60-epoch run infeasible (30+ hours). On a T4/A100 this should take minutes.

Usage:
    python overfit_experiment.py \
        --project-dir /content/Btech-project/ics_av_deepfake \
        --dataset-root /content/LipSyncTimitDataset \
        --stage1-manifest /content/overfit_stage1_manifest.csv \
        --stage2-manifest /content/overfit_stage2_manifest.csv \
        --device cuda
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--project-dir", default="/Users/partiksuryavanshi/Downloads/btp/ics_av_deepfake")
    p.add_argument("--dataset-root", default=None, help="Override config.yaml's paths.dataset_root")
    p.add_argument("--stage1-manifest", default="/tmp/overfit_stage1_manifest.csv")
    p.add_argument("--stage2-manifest", default="/tmp/overfit_stage2_manifest.csv")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--epochs1", type=int, default=60)
    p.add_argument("--epochs2", type=int, default=60)
    return p.parse_args()


ARGS = parse_args()
PROJECT_DIR = Path(ARGS.project_dir)
sys.path.insert(0, str(PROJECT_DIR))

from ics_av.pretrain import PretrainModel
from ics_av.classifier import DeepfakeClassifier
from ics_av.dataset import LipSyncTimitDataset
from ics_av.utils import load_config, collate_batch
from ics_av.gaussian_targets import cross_modal_target, intra_modal_target_renormalized
from torch.utils.data import DataLoader


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    device = torch.device(ARGS.device)
    print(f"Using device: {device}")
    cfg = load_config(PROJECT_DIR / "config.yaml")
    if ARGS.dataset_root:
        cfg["paths"]["dataset_root"] = ARGS.dataset_root
    sync_cfg, model_cfg, data_cfg = cfg["sync"], cfg["model"], cfg["data"]

    print("=" * 70)
    print("EXACT CONFIG USED (unchanged from config.yaml)")
    print("=" * 70)
    print(f"feature_dim={model_cfg['feature_dim']}, tau={sync_cfg['tau']}, "
          f"segment_size={sync_cfg['segment_size']}, num_frames={data_cfg['num_frames']}, "
          f"sync_layers={model_cfg['sync_layers']}, classifier_levels={model_cfg['classifier_levels']}, "
          f"sigma={sync_cfg['sigma']}, intra_target_renormalize={sync_cfg['intra_target_renormalize']}, "
          f"variant={sync_cfg['variant']}")
    print(f"n_mels={data_cfg['n_mels']}, hop_length={data_cfg['hop_length']}, "
          f"frame_size={data_cfg['frame_size']}, sample_rate={data_cfg['sample_rate']}")

    set_seed(42)

    # ---------------- STAGE 1 ----------------
    print()
    print("=" * 70)
    print("STAGE 1: tiny overfit on 16 fixed real videos")
    print("=" * 70)

    stage1_manifest = Path(ARGS.stage1_manifest)
    ds1 = LipSyncTimitDataset(
        manifest_csv=stage1_manifest,
        dataset_root=cfg["paths"]["dataset_root"],
        split=None,
        filters=None,
        num_frames=data_cfg["num_frames"],
        frame_size=data_cfg["frame_size"],
        sample_rate=data_cfg["sample_rate"],
        n_mels=data_cfg["n_mels"],
        hop_length=data_cfg["hop_length"],
    )
    print(f"Stage-1 dataset size: {len(ds1)}")
    loader1 = DataLoader(ds1, batch_size=4, shuffle=False, collate_fn=collate_batch)

    model = PretrainModel(
        feature_dim=model_cfg["feature_dim"],
        tau=sync_cfg["tau"],
        segment_size=sync_cfg["segment_size"],
        sigma=sync_cfg["sigma"],
        variant=sync_cfg["variant"],
        sync_layers=model_cfg["sync_layers"],
        n_mels=data_cfg["n_mels"],
        intra_target_renormalize=sync_cfg["intra_target_renormalize"],
    ).to(device)

    n_trainable_stage1 = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Stage-1 trainable parameter count: {n_trainable_stage1}")

    opt1 = AdamW(model.parameters(), lr=cfg["train_pretrain"]["lr"], weight_decay=cfg["train_pretrain"]["weight_decay"])
    sched1 = ReduceLROnPlateau(opt1, factor=0.5, patience=3, min_lr=1e-8)

    EPOCHS1 = ARGS.epochs1
    history1 = []

    # Pre-cache one fixed batch for fixed-example prediction tracking
    fixed_batch = next(iter(DataLoader(ds1, batch_size=4, shuffle=False, collate_fn=collate_batch)))
    fixed_frames = fixed_batch["frames"].to(device)
    fixed_mel = fixed_batch["mel"].to(device)

    nan_or_inf_detected = False
    grad_norms_log = []

    for epoch in range(1, EPOCHS1 + 1):
        model.train()
        epoch_total, epoch_va, epoch_vv, epoch_aa = 0.0, 0.0, 0.0, 0.0
        n_batches = 0
        max_grad_norm = 0.0

        for batch in loader1:
            frames = batch["frames"].to(device)
            mel = batch["mel"].to(device)

            outputs = model(frames, mel)
            for k, v in outputs.items():
                if torch.isnan(v).any() or torch.isinf(v).any():
                    nan_or_inf_detected = True
                    print(f"  !!! NaN/Inf detected in {k} at epoch {epoch}")

            losses = model.compute_loss(outputs)
            loss = losses["loss"]
            if not torch.isfinite(loss):
                nan_or_inf_detected = True
                print(f"  !!! Non-finite loss at epoch {epoch}: {loss.item()}")

            opt1.zero_grad(set_to_none=True)
            loss.backward()

            total_norm = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    total_norm += p.grad.data.norm(2).item() ** 2
            total_norm = total_norm ** 0.5
            max_grad_norm = max(max_grad_norm, total_norm)
            if not (total_norm == total_norm):  # NaN check
                nan_or_inf_detected = True

            opt1.step()

            epoch_total += loss.item()
            epoch_va += losses["l_va"].item()
            epoch_vv += losses["l_vv"].item()
            epoch_aa += losses["l_aa"].item()
            n_batches += 1

        epoch_total /= n_batches
        epoch_va /= n_batches
        epoch_vv /= n_batches
        epoch_aa /= n_batches
        sched1.step(epoch_total)
        lr = opt1.param_groups[0]["lr"]
        grad_norms_log.append(max_grad_norm)

        history1.append({
            "epoch": epoch, "total": epoch_total, "va": epoch_va, "vv": epoch_vv, "aa": epoch_aa,
            "lr": lr, "grad_norm": max_grad_norm,
        })

        if epoch == 1 or epoch % 5 == 0 or epoch == EPOCHS1:
            print(f"Epoch {epoch:3d} | total={epoch_total:.6f} va={epoch_va:.6f} vv={epoch_vv:.6f} "
                  f"aa={epoch_aa:.6f} lr={lr:.2e} grad_norm={max_grad_norm:.4f}")

    print()
    print(f"Initial total loss (epoch 1): {history1[0]['total']:.6f}")
    print(f"Final total loss (epoch {EPOCHS1}): {history1[-1]['total']:.6f}")
    print(f"Relative reduction: {(1 - history1[-1]['total']/history1[0]['total'])*100:.2f}%")
    print(f"NaN/Inf detected at any point: {nan_or_inf_detected}")
    print(f"Max grad norm across training: {max(grad_norms_log):.4f}, min: {min(grad_norms_log):.6f}")

    # ---- Fixed-example prediction analysis ----
    print()
    print("=" * 70)
    print("SYNCHRONIZATION PREDICTIONS ON FIXED EXAMPLES (post-training)")
    print("=" * 70)
    model.eval()
    tau = sync_cfg["tau"]
    shifts = list(range(-tau, tau + 1))
    with torch.no_grad():
        outputs_final = model(fixed_frames, fixed_mel)
        target_va = cross_modal_target(tau, sync_cfg["sigma"], device)
        target_intra = intra_modal_target_renormalized(tau, sync_cfg["sigma"], device)

        for ex_idx in range(fixed_frames.size(0)):
            gamma_va = outputs_final["gamma_va"][ex_idx]  # (T, 2tau+1)
            # average over T for a per-example shift distribution summary
            gamma_va_avg = gamma_va.mean(dim=0)
            target_argmax = int(target_va.argmax().item()) - tau
            pred_argmax = int(gamma_va_avg.argmax().item()) - tau
            shifts_tensor = torch.tensor(shifts, dtype=torch.float32, device=device)
            expected_shift_target = float((shifts_tensor * target_va).sum().item())
            expected_shift_pred = float((shifts_tensor * gamma_va_avg).sum().item())

            print(f"\n--- Example {ex_idx} (VA / cross-modal) ---")
            print(f"  target dist (rounded, every 3rd shift): "
                  + ", ".join(f"j={shifts[i]:+d}:{target_va[i].item():.3f}" for i in range(0, len(shifts), 3)))
            print(f"  pred   dist (rounded, every 3rd shift): "
                  + ", ".join(f"j={shifts[i]:+d}:{gamma_va_avg[i].item():.3f}" for i in range(0, len(shifts), 3)))
            print(f"  argmax(target)={target_argmax:+d}   argmax(prediction)={pred_argmax:+d}")
            print(f"  expected_shift(target)={expected_shift_target:+.4f}   expected_shift(prediction)={expected_shift_pred:+.4f}")
            print(f"  prediction peak concentration (max prob): {gamma_va_avg.max().item():.4f} "
                  f"(uniform baseline = {1/len(shifts):.4f})")

    # ---- Save Stage-1 checkpoint for Stage-2 ----
    stage1_ckpt_path = Path("overfit_stage1_ckpt.pt")
    torch.save({"model_state_dict": model.state_dict()}, stage1_ckpt_path)
    print(f"\nStage-1 checkpoint saved to {stage1_ckpt_path}")

    # ---------------- STAGE 2 ----------------
    print()
    print("=" * 70)
    print("STAGE 2: tiny overfit classifier on 8 real + 8 fake fixed samples")
    print("=" * 70)

    stage2_manifest = Path(ARGS.stage2_manifest)
    ds2 = LipSyncTimitDataset(
        manifest_csv=stage2_manifest,
        dataset_root=cfg["paths"]["dataset_root"],
        split=None,
        filters=None,
        num_frames=data_cfg["num_frames"],
        frame_size=data_cfg["frame_size"],
        sample_rate=data_cfg["sample_rate"],
        n_mels=data_cfg["n_mels"],
        hop_length=data_cfg["hop_length"],
    )
    print(f"Stage-2 dataset size: {len(ds2)} (labels: {ds2.df['label'].tolist()})")
    loader2 = DataLoader(ds2, batch_size=4, shuffle=False, collate_fn=collate_batch)

    pretrain2 = PretrainModel(
        feature_dim=model_cfg["feature_dim"],
        tau=sync_cfg["tau"],
        segment_size=sync_cfg["segment_size"],
        sigma=sync_cfg["sigma"],
        variant=sync_cfg["variant"],
        sync_layers=model_cfg["sync_layers"],
        n_mels=data_cfg["n_mels"],
    ).to(device)
    ckpt = torch.load(stage1_ckpt_path, map_location=device, weights_only=False)
    pretrain2.load_state_dict(ckpt["model_state_dict"])

    for p in pretrain2.parameters():
        p.requires_grad = False
    pretrain2.eval()
    n_trainable_frozen = sum(1 for p in pretrain2.parameters() if p.requires_grad)
    print(f"Stage-1 model frozen: trainable params = {n_trainable_frozen} (expect 0)")

    classifier = DeepfakeClassifier(
        feature_dim=model_cfg["feature_dim"],
        levels=model_cfg["classifier_levels"],
        num_frames=model_cfg["classifier_num_frames"],
    ).to(device)
    n_trainable_clf = sum(p.numel() for p in classifier.parameters() if p.requires_grad)
    print(f"Classifier trainable parameter count: {n_trainable_clf}")

    opt2 = AdamW(classifier.parameters(), lr=cfg["train_classify"]["lr"], weight_decay=cfg["train_classify"]["weight_decay"])
    sched2 = CosineAnnealingLR(opt2, T_max=1000, eta_min=1e-5)
    bce = nn.BCEWithLogitsLoss()

    EPOCHS2 = ARGS.epochs2
    history2 = []
    nan_or_inf_detected2 = False

    for epoch in range(1, EPOCHS2 + 1):
        classifier.train()
        epoch_loss = 0.0
        n_batches = 0
        correct = 0
        total = 0
        max_grad_norm2 = 0.0
        all_probs, all_labels = [], []

        for batch in loader2:
            frames = batch["frames"].to(device)
            mel = batch["mel"].to(device)
            labels = batch["labels"].to(device)

            with torch.no_grad():
                feats = pretrain2.infer_stage2_features(frames, mel)

            logits = classifier(feats)
            if not torch.isfinite(logits).all():
                nan_or_inf_detected2 = True
                print(f"  !!! Non-finite logits at epoch {epoch}")

            loss = bce(logits, labels)
            if not torch.isfinite(loss):
                nan_or_inf_detected2 = True

            opt2.zero_grad(set_to_none=True)
            loss.backward()

            total_norm = 0.0
            for p in classifier.parameters():
                if p.grad is not None:
                    total_norm += p.grad.data.norm(2).item() ** 2
            total_norm = total_norm ** 0.5
            max_grad_norm2 = max(max_grad_norm2, total_norm)

            opt2.step()

            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).long()
            correct += int((preds == labels.long()).sum().item())
            total += labels.numel()
            all_probs.extend(probs.detach().tolist())
            all_labels.extend(labels.detach().tolist())

            epoch_loss += loss.item()
            n_batches += 1

        epoch_loss /= n_batches
        sched2.step()
        acc = correct / total
        lr2 = opt2.param_groups[0]["lr"]
        history2.append({"epoch": epoch, "loss": epoch_loss, "acc": acc, "lr": lr2, "grad_norm": max_grad_norm2})

        if epoch == 1 or epoch % 5 == 0 or epoch == EPOCHS2:
            print(f"Epoch {epoch:3d} | bce_loss={epoch_loss:.6f} acc={acc:.3f} lr={lr2:.2e} grad_norm={max_grad_norm2:.4f}")

    print()
    print(f"Initial BCE loss (epoch 1): {history2[0]['loss']:.6f}")
    print(f"Final BCE loss (epoch {EPOCHS2}): {history2[-1]['loss']:.6f}")
    print(f"Final tiny-set accuracy: {history2[-1]['acc']:.4f}")
    print(f"NaN/Inf detected at any point (stage 2): {nan_or_inf_detected2}")

    # Final per-sample predictions
    print()
    print("=" * 70)
    print("FINAL PER-SAMPLE PREDICTIONS (Stage 2, full tiny set, eval mode)")
    print("=" * 70)
    classifier.eval()
    with torch.no_grad():
        all_probs_final, all_labels_final = [], []
        for batch in loader2:
            frames = batch["frames"].to(device)
            mel = batch["mel"].to(device)
            labels = batch["labels"].to(device)
            feats = pretrain2.infer_stage2_features(frames, mel)
            logits = classifier(feats)
            probs = torch.sigmoid(logits)
            all_probs_final.extend(probs.tolist())
            all_labels_final.extend(labels.tolist())

    for i, (p, l) in enumerate(zip(all_probs_final, all_labels_final)):
        pred_label = 1 if p >= 0.5 else 0
        correct_mark = "OK" if pred_label == int(l) else "WRONG"
        print(f"  sample {i:2d}: true_label={int(l)} prob={p:.4f} pred_label={pred_label}  [{correct_mark}]")

    final_acc = sum(1 for p, l in zip(all_probs_final, all_labels_final) if (p >= 0.5) == bool(l)) / len(all_labels_final)
    print(f"\nFinal eval-mode accuracy on tiny set: {final_acc:.4f}")

    try:
        from sklearn.metrics import average_precision_score, roc_auc_score
        if len(set(all_labels_final)) > 1:
            ap = average_precision_score(all_labels_final, all_probs_final)
            auc = roc_auc_score(all_labels_final, all_probs_final)
            print(f"AP={ap:.4f} AUC={auc:.4f} (on the 16-sample tiny set itself, not held-out)")
        else:
            print("AP/AUC not meaningful: only one class present.")
    except Exception as e:
        print(f"AP/AUC computation skipped: {e}")

    # ---------------- SUMMARY ----------------
    print()
    print("=" * 70)
    print("FULL LOSS CURVES")
    print("=" * 70)
    print("Stage-1 (epoch, total, va, vv, aa, lr, grad_norm):")
    for h in history1:
        print(f"  {h['epoch']:3d}  {h['total']:.6f}  {h['va']:.6f}  {h['vv']:.6f}  {h['aa']:.6f}  {h['lr']:.2e}  {h['grad_norm']:.4f}")
    print()
    print("Stage-2 (epoch, bce_loss, acc, lr, grad_norm):")
    for h in history2:
        print(f"  {h['epoch']:3d}  {h['loss']:.6f}  {h['acc']:.3f}  {h['lr']:.2e}  {h['grad_norm']:.4f}")

    return history1, history2, final_acc, nan_or_inf_detected, nan_or_inf_detected2


if __name__ == "__main__":
    main()
