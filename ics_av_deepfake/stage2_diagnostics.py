#!/usr/bin/env python3
"""Stage-2 overfit-failure diagnostics (behavioral validation only, no
architecture/training-code changes). Uses the actual project code
(ics_av.*) unmodified, reusing the saved Stage-1 checkpoint and the fixed
16-sample Stage-2 manifest from the earlier overfit experiment.

Usage:
    python stage2_diagnostics.py \
        --project-dir /content/Btech-project/ics_av_deepfake \
        --dataset-root /content/LipSyncTimitDataset \
        --stage2-manifest /content/overfit_stage2_manifest.csv \
        --stage1-ckpt /content/overfit_stage1_ckpt.pt \
        --device cuda
"""
from __future__ import annotations

import argparse
import hashlib
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--project-dir", default="/Users/partiksuryavanshi/Downloads/btp/ics_av_deepfake")
    p.add_argument("--dataset-root", default=None)
    p.add_argument("--stage2-manifest", default="/tmp/overfit_stage2_manifest.csv")
    p.add_argument("--stage1-ckpt", default="overfit_stage1_ckpt.pt")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--epochs-long", type=int, default=100)
    return p.parse_args()


ARGS = parse_args()
PROJECT_DIR = Path(ARGS.project_dir)
sys.path.insert(0, str(PROJECT_DIR))

from ics_av.pretrain import PretrainModel
from ics_av.classifier import DeepfakeClassifier
from ics_av.dataset import LipSyncTimitDataset
from ics_av.utils import load_config, collate_batch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def tensor_hash(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().numpy().tobytes()).hexdigest()[:16]


def stats(t: torch.Tensor) -> dict:
    tf = t.detach().float().flatten()
    return {
        "mean": tf.mean().item(),
        "std": tf.std().item(),
        "l2": tf.norm(2).item(),
        "min": tf.min().item(),
        "max": tf.max().item(),
    }


def pairwise_dist_matrix(x: torch.Tensor) -> torch.Tensor:
    # x: (N, D) -- flattened per-sample representation
    return torch.cdist(x, x, p=2)


def group_distance_stats(dist: torch.Tensor, labels: list[int]) -> dict:
    labels_t = torch.tensor(labels)
    real_idx = (labels_t == 1).nonzero(as_tuple=True)[0]
    fake_idx = (labels_t == 0).nonzero(as_tuple=True)[0]

    def mean_offdiag(idx_a, idx_b, same=False):
        vals = []
        for i in idx_a.tolist():
            for j in idx_b.tolist():
                if same and i == j:
                    continue
                vals.append(dist[i, j].item())
        return sum(vals) / len(vals) if vals else float("nan")

    return {
        "within_real": mean_offdiag(real_idx, real_idx, same=True),
        "within_fake": mean_offdiag(fake_idx, fake_idx, same=True),
        "real_vs_fake": mean_offdiag(real_idx, fake_idx, same=False),
    }


def main():
    device = torch.device(ARGS.device)
    print(f"Using device: {device}")
    cfg = load_config(PROJECT_DIR / "config.yaml")
    if ARGS.dataset_root:
        cfg["paths"]["dataset_root"] = ARGS.dataset_root
    sync_cfg, model_cfg, data_cfg = cfg["sync"], cfg["model"], cfg["data"]

    set_seed(42)

    ds2 = LipSyncTimitDataset(
        manifest_csv=Path(ARGS.stage2_manifest),
        dataset_root=cfg["paths"]["dataset_root"],
        split=None,
        filters=None,
        num_frames=data_cfg["num_frames"],
        frame_size=data_cfg["frame_size"],
        sample_rate=data_cfg["sample_rate"],
        n_mels=data_cfg["n_mels"],
        hop_length=data_cfg["hop_length"],
    )
    N = len(ds2)
    print(f"Stage-2 dataset size: {N}")
    full_loader = DataLoader(ds2, batch_size=N, shuffle=False, collate_fn=collate_batch)
    full_batch = next(iter(full_loader))
    frames = full_batch["frames"].to(device)
    mel = full_batch["mel"].to(device)
    labels = full_batch["labels"].to(device)
    meta = full_batch["meta"]

    # ============================================================
    # DIAGNOSTIC 4 — DATA PIPELINE (uniqueness)
    # ============================================================
    print()
    print("=" * 70)
    print("DIAGNOSTIC 4: DATA PIPELINE UNIQUENESS")
    print("=" * 70)
    print(f"{'idx':>3} {'video_id':>9} {'label':>5} {'video_hash':>18} {'audio_hash':>18}  path")
    video_hashes, audio_hashes = [], []
    for i in range(N):
        vh = tensor_hash(frames[i])
        ah = tensor_hash(mel[i])
        video_hashes.append(vh)
        audio_hashes.append(ah)
        m = meta[i]
        print(f"{i:>3} {str(m.get('video_id')):>9} {int(m['label']):>5} {vh:>18} {ah:>18}  {m['path']}")

    n_unique_video = len(set(video_hashes))
    n_unique_audio = len(set(audio_hashes))
    print(f"\nUnique video tensors: {n_unique_video}/{N}")
    print(f"Unique audio tensors: {n_unique_audio}/{N}")
    if n_unique_video < N or n_unique_audio < N:
        print("  !!! WARNING: duplicate tensors detected among the 16 samples")
    else:
        print("  OK: all 16 video and audio tensors are distinct.")

    # ============================================================
    # DIAGNOSTIC 5 — LABELS
    # ============================================================
    print()
    print("=" * 70)
    print("DIAGNOSTIC 5: LABEL VERIFICATION")
    print("=" * 70)
    labels_list = labels.detach().cpu().tolist()
    print("labels (in order):", labels_list)
    print("unique(labels):", sorted(set(labels_list)))
    print("count(label=0):", sum(1 for l in labels_list if l == 0))
    print("count(label=1):", sum(1 for l in labels_list if l == 1))
    print("labels.requires_grad:", labels.requires_grad, "(expect False)")
    print("labels dtype:", labels.dtype)
    # cross-check against meta
    meta_labels = [int(m["label"]) for m in meta]
    match = meta_labels == [int(l) for l in labels_list]
    print("labels tensor matches dataset meta labels exactly:", match)

    # ============================================================
    # Load frozen Stage-1 model + build classifier
    # ============================================================
    pretrain = PretrainModel(
        feature_dim=model_cfg["feature_dim"], tau=sync_cfg["tau"], segment_size=sync_cfg["segment_size"],
        sigma=sync_cfg["sigma"], variant=sync_cfg["variant"], sync_layers=model_cfg["sync_layers"],
        n_mels=data_cfg["n_mels"],
    ).to(device)
    ckpt = torch.load(ARGS.stage1_ckpt, map_location=device, weights_only=False)
    pretrain.load_state_dict(ckpt["model_state_dict"])
    for p in pretrain.parameters():
        p.requires_grad = False
    pretrain.eval()

    classifier = DeepfakeClassifier(
        feature_dim=model_cfg["feature_dim"], levels=model_cfg["classifier_levels"],
        num_frames=model_cfg["classifier_num_frames"],
    ).to(device)

    # ============================================================
    # DIAGNOSTIC 6 — FROZEN STAGE-1 VERIFICATION
    # ============================================================
    print()
    print("=" * 70)
    print("DIAGNOSTIC 6: FROZEN STAGE-1 VERIFICATION")
    print("=" * 70)
    n_trainable_pretrain = sum(1 for p in pretrain.parameters() if p.requires_grad)
    print(f"Stage-1 trainable params: {n_trainable_pretrain} (expect 0)")
    print(f"Stage-1 model.training: {pretrain.training} (expect False)")
    n_trainable_clf = sum(1 for p in classifier.parameters() if p.requires_grad)
    n_total_clf = sum(1 for p in classifier.parameters())
    print(f"Classifier trainable params: {n_trainable_clf}/{n_total_clf} (expect all True)")

    # ============================================================
    # Extract frozen features (Diagnostic 1)
    # ============================================================
    with torch.no_grad():
        feats = pretrain.infer_stage2_features(frames, mel)
    visual, audio, cross_modal = feats["visual"], feats["audio"], feats["cross_modal"]

    print()
    print("=" * 70)
    print("DIAGNOSTIC 1: FROZEN FEATURE DIFFERENCES")
    print("=" * 70)

    def report_representation(name, tensor, labels_list):
        flat = tensor.reshape(tensor.size(0), -1)
        print(f"\n--- {name} : shape {tuple(tensor.shape)}, flattened to {tuple(flat.shape)} ---")
        for i in range(flat.size(0)):
            s = stats(tensor[i])
            print(f"  sample {i:2d} (label={labels_list[i]}): mean={s['mean']:+.5f} std={s['std']:.5f} l2={s['l2']:.4f}")
        dist = pairwise_dist_matrix(flat.float())
        g = group_distance_stats(dist, labels_list)
        print(f"  mean within-real distance: {g['within_real']:.4f}")
        print(f"  mean within-fake distance: {g['within_fake']:.4f}")
        print(f"  mean real-vs-fake distance: {g['real_vs_fake']:.4f}")
        separation_ratio = g['real_vs_fake'] / ((g['within_real'] + g['within_fake']) / 2 + 1e-8)
        print(f"  separation ratio (real-vs-fake / avg-within): {separation_ratio:.4f} (>1 means real/fake more separated than within-class)")
        return dist, g

    report_representation("visual (v_feat)", visual, labels_list)
    report_representation("audio (a_feat)", audio, labels_list)
    report_representation("cross_modal (z0, pre-linear_av)", cross_modal, labels_list)

    av_proj = classifier.linear_av(cross_modal)
    v_proj = classifier.linear_v(visual)
    a_proj = classifier.linear_a(audio)
    report_representation("av (z0 after linear_av)", av_proj, labels_list)

    # final classifier input immediately before the head (post-fusion, pre-head)
    level_feats = classifier.fusion(av_proj, v_proj, a_proj)
    stacked = torch.cat(level_feats, dim=-1)
    report_representation("final classifier input (post-fusion, pre-head)", stacked, labels_list)

    # ============================================================
    # DIAGNOSTIC 7 — LAYER-BY-LAYER FORWARD TRACE (1 real + 1 fake)
    # ============================================================
    print()
    print("=" * 70)
    print("DIAGNOSTIC 7: CLASSIFIER FORWARD PATH (1 real, 1 fake sample)")
    print("=" * 70)
    real_i = labels_list.index(1)
    fake_i = labels_list.index(0)
    print(f"Using sample {real_i} (real) and sample {fake_i} (fake)")

    def trace_one(idx, tag):
        print(f"\n--- Trace for sample {idx} ({tag}) ---")
        z0_i = cross_modal[idx:idx+1]
        v_i = visual[idx:idx+1]
        a_i = audio[idx:idx+1]
        print(f"  z0 (cross_modal)      shape={tuple(z0_i.shape)} mean={z0_i.mean().item():+.5f} std={z0_i.std().item():.5f}")

        av_i = classifier.linear_av(z0_i)
        vv_i = classifier.linear_v(v_i)
        aa_i = classifier.linear_a(a_i)
        print(f"  after linear_av       shape={tuple(av_i.shape)} mean={av_i.mean().item():+.5f} std={av_i.std().item():.5f}")

        output = av_i
        for lvl, (v_dec, a_dec, readout) in enumerate(zip(
            classifier.fusion.v_decoders, classifier.fusion.a_decoders, classifier.fusion.readouts
        )):
            output = v_dec(output, vv_i)
            output = a_dec(output, aa_i)
            r = readout(output)
            print(f"  level {lvl} cross-attn out  mean={output.mean().item():+.5f} std={output.std().item():.5f}")
            print(f"  level {lvl} readout         mean={r.mean().item():+.5f} std={r.std().item():.5f} shape={tuple(r.shape)}")

        level_feats_i = classifier.fusion(av_i, vv_i, aa_i)
        stacked_i = torch.cat(level_feats_i, dim=-1)
        print(f"  concat                shape={tuple(stacked_i.shape)} mean={stacked_i.mean().item():+.5f} std={stacked_i.std().item():.5f}")

        x = stacked_i.transpose(1, 2).contiguous()
        x = classifier.head.linear_transform(x)
        print(f"  linear_transform      shape={tuple(x.shape)} mean={x.mean().item():+.5f} std={x.std().item():.5f}")
        x = classifier.head.relu(classifier.head.conv1(x))
        print(f"  conv1                 shape={tuple(x.shape)} mean={x.mean().item():+.5f} std={x.std().item():.5f}")
        x = classifier.head.relu(classifier.head.conv2(x))
        print(f"  conv2                 shape={tuple(x.shape)} mean={x.mean().item():+.5f} std={x.std().item():.5f}")
        x = classifier.head.relu(classifier.head.conv3(x))
        print(f"  conv3                 shape={tuple(x.shape)} mean={x.mean().item():+.5f} std={x.std().item():.5f}")
        x = classifier.head.relu(classifier.head.conv4(x))
        print(f"  conv4                 shape={tuple(x.shape)} mean={x.mean().item():+.5f} std={x.std().item():.5f}")
        x = classifier.head.flatten(x)
        x = classifier.head.relu(classifier.head.fc1(x))
        print(f"  fc1                   shape={tuple(x.shape)} mean={x.mean().item():+.5f} std={x.std().item():.5f}")
        logit = classifier.head.fc2(x).squeeze(-1)
        print(f"  fc2 (logit)           value={logit.item():+.5f}  prob={torch.sigmoid(logit).item():.5f}")
        return logit.item()

    with torch.no_grad():
        classifier.eval()
        logit_real = trace_one(real_i, "REAL")
        logit_fake = trace_one(fake_i, "FAKE")
    classifier.train()
    print(f"\nPre-training logit difference (real - fake): {logit_real - logit_fake:+.5f}")

    # ============================================================
    # DIAGNOSTIC 3 — LOGITS BEFORE TRAINING
    # ============================================================
    print()
    print("=" * 70)
    print("DIAGNOSTIC 3: LOGITS BEFORE TRAINING (epoch 0)")
    print("=" * 70)

    def log_all_logits(tag):
        classifier.eval()
        with torch.no_grad():
            feats_now = pretrain.infer_stage2_features(frames, mel)
            logits_now = classifier(feats_now)
            probs_now = torch.sigmoid(logits_now)
        classifier.train()
        print(f"\n--- {tag} ---")
        print(f"{'sample':>6} {'label':>5} {'logit':>10} {'prob':>8}")
        for i in range(N):
            print(f"{i:>6} {labels_list[i]:>5} {logits_now[i].item():>+10.5f} {probs_now[i].item():>8.5f}")
        real_mask = torch.tensor([l == 1 for l in labels_list])
        fake_mask = ~real_mask
        real_logit_mean = logits_now[real_mask].mean().item()
        fake_logit_mean = logits_now[fake_mask].mean().item()
        real_prob_mean = probs_now[real_mask].mean().item()
        fake_prob_mean = probs_now[fake_mask].mean().item()
        print(f"real mean logit={real_logit_mean:+.5f}  fake mean logit={fake_logit_mean:+.5f}  separation={real_logit_mean-fake_logit_mean:+.5f}")
        print(f"real mean prob ={real_prob_mean:.5f}  fake mean prob ={fake_prob_mean:.5f}")
        return logits_now, probs_now

    log_all_logits("BEFORE TRAINING")

    # ============================================================
    # DIAGNOSTIC 2 — PARAMETER UPDATE (one training step)
    # ============================================================
    print()
    print("=" * 70)
    print("DIAGNOSTIC 2: PARAMETER UPDATE (one training step)")
    print("=" * 70)

    opt = AdamW(classifier.parameters(), lr=cfg["train_classify"]["lr"], weight_decay=cfg["train_classify"]["weight_decay"])
    bce = nn.BCEWithLogitsLoss()

    groups = {
        "linear_av": [classifier.linear_av],
        "linear_v": [classifier.linear_v],
        "linear_a": [classifier.linear_a],
        "v_decoders": list(classifier.fusion.v_decoders),
        "a_decoders": list(classifier.fusion.a_decoders),
        "level readouts": list(classifier.fusion.readouts),
        "linear_transform": [classifier.head.linear_transform],
        "conv1": [classifier.head.conv1],
        "conv2": [classifier.head.conv2],
        "conv3": [classifier.head.conv3],
        "conv4": [classifier.head.conv4],
        "fc1": [classifier.head.fc1],
        "fc2": [classifier.head.fc2],
    }

    params_before = {name: p.detach().clone() for name, p in classifier.named_parameters()}

    classifier.train()
    with torch.no_grad():
        feats_step = pretrain.infer_stage2_features(frames, mel)
    logits_step = classifier(feats_step)
    loss_step = bce(logits_step, labels.float())
    opt.zero_grad(set_to_none=True)
    loss_step.backward()

    grad_norms = {name: (p.grad.norm().item() if p.grad is not None else None) for name, p in classifier.named_parameters()}
    opt.step()

    print(f"Loss on this step: {loss_step.item():.6f}\n")
    print(f"{'group':<18} {'#params':>8} {'grad_norm(sum)':>16} {'|before|(sum)':>14} {'|after|(sum)':>14} {'update_norm(sum)':>18}")
    for gname, modules in groups.items():
        g_grad, g_before, g_after, g_update, n_params = 0.0, 0.0, 0.0, 0.0, 0
        for mod in modules:
            for pname, p in mod.named_parameters():
                full_name = None
                for cname, cp in classifier.named_parameters():
                    if cp is p:
                        full_name = cname
                        break
                if full_name is None:
                    continue
                before = params_before[full_name]
                after = p.detach()
                g_grad += (grad_norms[full_name] or 0.0) ** 2
                g_before += before.norm().item() ** 2
                g_after += after.norm().item() ** 2
                g_update += (after - before).norm().item() ** 2
                n_params += 1
        print(f"{gname:<18} {n_params:>8} {g_grad**0.5:>16.6f} {g_before**0.5:>14.6f} {g_after**0.5:>14.6f} {g_update**0.5:>18.8f}")

    any_zero_grad = any(v == 0.0 for v in grad_norms.values() if v is not None)
    any_none_grad = any(v is None for v in grad_norms.values())
    print(f"\nAny parameter with exactly zero gradient: {any_zero_grad}")
    print(f"Any parameter with no gradient at all (None): {any_none_grad}")

    # ============================================================
    # DIAGNOSTIC 8 — LONGER RUN (100 epochs), reusing this classifier
    # (already had 1 step applied above -- continue training from here,
    # consistent with "reuse the existing Stage-1 checkpoint" for stage 1;
    # classifier continues from its current (post-diagnostic-2-step) state)
    # ============================================================
    print()
    print("=" * 70)
    print(f"DIAGNOSTIC 8: LONGER RUN ({ARGS.epochs_long} epochs)")
    print("=" * 70)

    scheduler = CosineAnnealingLR(opt, T_max=1000, eta_min=1e-5)
    real_mask = torch.tensor([l == 1 for l in labels_list], device=device)
    fake_mask = ~real_mask

    history = []
    for epoch in range(1, ARGS.epochs_long + 1):
        classifier.train()
        with torch.no_grad():
            feats_e = pretrain.infer_stage2_features(frames, mel)
        logits_e = classifier(feats_e)
        loss_e = bce(logits_e, labels.float())
        opt.zero_grad(set_to_none=True)
        loss_e.backward()
        opt.step()
        scheduler.step()

        with torch.no_grad():
            probs_e = torch.sigmoid(logits_e)
            preds_e = (probs_e >= 0.5).long()
            acc_e = (preds_e == labels.long()).float().mean().item()
            real_logit_mean = logits_e[real_mask].mean().item()
            fake_logit_mean = logits_e[fake_mask].mean().item()

        lr_now = opt.param_groups[0]["lr"]
        history.append({
            "epoch": epoch, "loss": loss_e.item(), "acc": acc_e, "lr": lr_now,
            "real_logit": real_logit_mean, "fake_logit": fake_logit_mean,
            "separation": real_logit_mean - fake_logit_mean,
        })

        if epoch in (1, 5, 10, 20) or epoch % 10 == 0 or epoch == ARGS.epochs_long:
            print(f"Epoch {epoch:3d} | bce={loss_e.item():.6f} acc={acc_e:.3f} lr={lr_now:.2e} "
                  f"real_logit={real_logit_mean:+.4f} fake_logit={fake_logit_mean:+.4f} sep={real_logit_mean-fake_logit_mean:+.4f}")

        if epoch in (1, 5, 10, 20):
            log_all_logits(f"AFTER EPOCH {epoch}")

    print()
    print("=" * 70)
    print("DIAGNOSTIC 8 SUMMARY")
    print("=" * 70)
    print(f"Initial loss: {history[0]['loss']:.6f}  Final loss: {history[-1]['loss']:.6f}")
    print(f"Initial acc:  {history[0]['acc']:.3f}   Final acc:  {history[-1]['acc']:.3f}")
    print(f"Final real/fake logit separation: {history[-1]['separation']:+.4f}")

    print()
    print("Full 100-epoch curve (epoch, bce, acc, lr, real_logit, fake_logit, separation):")
    for h in history:
        print(f"  {h['epoch']:3d}  {h['loss']:.6f}  {h['acc']:.3f}  {h['lr']:.2e}  {h['real_logit']:+.4f}  {h['fake_logit']:+.4f}  {h['separation']:+.4f}")

    # ============================================================
    # DECISION RULE
    # ============================================================
    print()
    print("=" * 70)
    print("DECISION RULE EVALUATION")
    print("=" * 70)
    final_acc = history[-1]["acc"]
    final_loss = history[-1]["loss"]
    if final_loss < 0.3 and final_acc > 0.9:
        print("BCE fell substantially and accuracy approached 100%: Stage-2 was simply slow to optimize.")
    elif abs(final_loss - 0.693) < 0.02:
        print("BCE remains ~0.693 after the long run: investigate feature signal / data flow / classifier implementation.")
    else:
        print(f"Intermediate outcome: final_loss={final_loss:.4f}, final_acc={final_acc:.3f} -- inspect curve manually.")


if __name__ == "__main__":
    main()
