#!/usr/bin/env python3
"""End-to-end sanity test on a tiny real data subset. Not full training.

Exercises: Dataset -> DataLoader -> VisualEncoder -> AudioEncoder ->
VV/AA/VA synchronization -> pretraining loss -> backward -> checkpoint
save/load -> stage-2 frozen feature extraction -> classifier ->
classification loss -> backward, for both sync variants (decoder,
sparse_encoder). Prints environment info and PASS/FAIL for each stage.

Usage (from ics_av_deepfake/):
    python sanity_check.py --config config.yaml --n-samples 4 --device cuda
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW

from ics_av.classifier import DeepfakeClassifier
from ics_av.pretrain import PretrainModel
from ics_av.utils import collate_batch, load_config, save_checkpoint, load_checkpoint
from ics_av.dataset import LipSyncTimitDataset
from torch.utils.data import DataLoader

PASS = "PASS"
FAIL = "FAIL"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ICS-AV Colab sanity check (no full training)")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--n-samples", type=int, default=4, help="tiny subset size for the sanity test")
    p.add_argument("--batch-size", type=int, default=2)
    dev_default = "cuda" if torch.cuda.is_available() else "cpu"
    p.add_argument("--device", default=dev_default)
    p.add_argument("--ckpt-out", default="runs/sanity/sanity_pretrain.pt")
    return p.parse_args()


def print_env() -> None:
    print("=" * 70)
    print("ENVIRONMENT")
    print("=" * 70)
    print(f"Python: {sys.version.split()[0]}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version (torch build): {torch.version.cuda}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        props = torch.cuda.get_device_properties(0)
        print(f"GPU total memory: {props.total_memory / 1024**3:.2f} GB")
    else:
        print("No GPU detected by torch.cuda.is_available().")
    print()


def check(name: str, cond: bool, detail: str = "") -> bool:
    status = PASS if cond else FAIL
    print(f"[{status}] {name}" + (f" -- {detail}" if detail else ""))
    return cond


def has_nan_or_inf(t: torch.Tensor) -> bool:
    return bool(torch.isnan(t).any().item() or torch.isinf(t).any().item())


def run_variant(variant: str, cfg: dict, dataset_root: Path, manifest: Path, device: torch.device,
                 n_samples: int, batch_size: int, ckpt_out: Path) -> bool:
    print("=" * 70)
    print(f"VARIANT: {variant}")
    print("=" * 70)
    all_ok = True

    sync_cfg = cfg["sync"]
    model_cfg = cfg["model"]
    data_cfg = cfg["data"]

    # ---- 1. Dataset / DataLoader on a tiny REAL-only subset ----
    try:
        ds = LipSyncTimitDataset(
            manifest_csv=manifest,
            dataset_root=dataset_root,
            split=None,  # tiny sanity run: don't filter by split, just take real videos
            filters={"category": "RealVideo", "label": "1"},
            num_frames=data_cfg["num_frames"],
            frame_size=data_cfg["frame_size"],
            sample_rate=data_cfg["sample_rate"],
            n_mels=data_cfg["n_mels"],
            hop_length=data_cfg["hop_length"],
        )
        ds.df = ds.df.iloc[: n_samples].reset_index(drop=True)
        ok = check("Dataset construction (RealVideo filter)", len(ds) > 0, f"n={len(ds)}")
        all_ok &= ok
    except Exception as e:
        check("Dataset construction (RealVideo filter)", False, repr(e))
        traceback.print_exc()
        return False

    try:
        loader = DataLoader(ds, batch_size=min(batch_size, len(ds)), shuffle=False, collate_fn=collate_batch)
        batch = next(iter(loader))
        frames, mel, labels = batch["frames"], batch["mel"], batch["labels"]
        ok = check(
            "DataLoader batch shapes",
            frames.dim() == 5 and mel.dim() == 3 and labels.dim() == 1,
            f"frames={tuple(frames.shape)} mel={tuple(mel.shape)} labels={tuple(labels.shape)}",
        )
        all_ok &= ok
        ok = check("No NaN/Inf in loaded frames/mel", not has_nan_or_inf(frames) and not has_nan_or_inf(mel))
        all_ok &= ok
    except Exception as e:
        check("DataLoader batch fetch", False, repr(e))
        traceback.print_exc()
        return False

    frames = frames.to(device)
    mel = mel.to(device)
    labels = labels.to(device)

    # ---- 2. Build pretrain model (encoders + VV/AA/VA sync) ----
    try:
        model = PretrainModel(
            feature_dim=model_cfg["feature_dim"],
            tau=sync_cfg["tau"],
            segment_size=sync_cfg["segment_size"],
            sigma=sync_cfg["sigma"],
            variant=variant,
            sync_layers=model_cfg["sync_layers"],
            n_mels=data_cfg["n_mels"],
            intra_target_renormalize=sync_cfg.get("intra_target_renormalize", False),
        ).to(device)
        check("PretrainModel construction", True)
    except Exception as e:
        check("PretrainModel construction", False, repr(e))
        traceback.print_exc()
        return False

    # ---- 3. Forward: encoders + VV/AA/VA ----
    try:
        model.train()
        outputs = model(frames, mel)
        v, a = outputs["visual"], outputs["audio"]
        gamma_vv, gamma_aa, gamma_va = outputs["gamma_vv"], outputs["gamma_aa"], outputs["gamma_va"]

        tau = sync_cfg["tau"]
        expected_shift = 2 * tau + 1
        b, tv = frames.size(0), frames.size(1)

        ok = check(
            "VisualEncoder output shape (B,Tv,f)",
            v.shape == (b, tv, model_cfg["feature_dim"]),
            f"got {tuple(v.shape)}",
        )
        all_ok &= ok
        ok = check(
            "AudioEncoder output shape aligned to Tv (B,Tv,f)",
            a.shape == (b, tv, model_cfg["feature_dim"]),
            f"got {tuple(a.shape)}",
        )
        all_ok &= ok
        for name, g in [("VV", gamma_vv), ("AA", gamma_aa), ("VA", gamma_va)]:
            ok = check(
                f"{name} sync output shape (B,Tv,2*tau+1={expected_shift})",
                g.shape == (b, tv, expected_shift),
                f"got {tuple(g.shape)}",
            )
            all_ok &= ok
            ok = check(f"{name} output has no NaN/Inf", not has_nan_or_inf(g))
            all_ok &= ok
            row_sums = g.detach().sum(dim=-1)
            ok = check(
                f"{name} softmax rows sum to ~1 (shift-dim normalized)",
                torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-3),
                f"max |sum-1|={float((row_sums - 1).abs().max()):.2e}",
            )
            all_ok &= ok
    except Exception as e:
        check("Stage-1 forward pass (VV/AA/VA)", False, repr(e))
        traceback.print_exc()
        return False

    # ---- 4. Pretraining loss + backward ----
    try:
        losses = model.compute_loss(outputs)
        loss = losses["loss"]
        ok = check("Pretraining loss is finite scalar", torch.isfinite(loss).item(), f"loss={loss.item():.6f}")
        all_ok &= ok

        opt = AdamW(model.parameters(), lr=1e-4)
        opt.zero_grad(set_to_none=True)
        loss.backward()

        ve_grad = model.visual_encoder.proj.weight.grad
        ae_grad = model.audio_encoder.proj.weight.grad
        ok = check(
            "Gradients reach shared VisualEncoder (non-zero, non-NaN)",
            ve_grad is not None and ve_grad.norm().item() > 0 and not has_nan_or_inf(ve_grad),
            f"grad_norm={ve_grad.norm().item():.3e}" if ve_grad is not None else "grad is None",
        )
        all_ok &= ok
        ok = check(
            "Gradients reach shared AudioEncoder (non-zero, non-NaN)",
            ae_grad is not None and ae_grad.norm().item() > 0 and not has_nan_or_inf(ae_grad),
            f"grad_norm={ae_grad.norm().item():.3e}" if ae_grad is not None else "grad is None",
        )
        all_ok &= ok
        opt.step()
        check("Optimizer step on Stage-1 params", True)
    except Exception as e:
        check("Stage-1 loss/backward/optimizer step", False, repr(e))
        traceback.print_exc()
        return False

    # ---- 5. Checkpoint save/load ----
    try:
        ckpt_path = ckpt_out.parent / f"{ckpt_out.stem}_{variant}{ckpt_out.suffix}"
        save_checkpoint(ckpt_path, model_state=model.state_dict(), config=cfg, variant=variant)
        ok = check("Checkpoint saved", ckpt_path.exists(), str(ckpt_path))
        all_ok &= ok

        reloaded = PretrainModel(
            feature_dim=model_cfg["feature_dim"],
            tau=sync_cfg["tau"],
            segment_size=sync_cfg["segment_size"],
            sigma=sync_cfg["sigma"],
            variant=variant,
            sync_layers=model_cfg["sync_layers"],
            n_mels=data_cfg["n_mels"],
        ).to(device)
        ckpt = load_checkpoint(ckpt_path, map_location=device)
        reloaded.load_state_dict(ckpt["model_state"])
        # sanity: reloaded weights match saved weights exactly
        same = all(
            torch.equal(p1, p2)
            for p1, p2 in zip(model.state_dict().values(), reloaded.state_dict().values())
        )
        ok = check("Checkpoint reload matches saved weights exactly", same)
        all_ok &= ok
        model = reloaded  # continue with reloaded model for stage-2, as a real pipeline would
    except Exception as e:
        check("Checkpoint save/load", False, repr(e))
        traceback.print_exc()
        return False

    # ---- 6. Freeze Stage-1 model for Stage-2 ----
    try:
        for p in model.parameters():
            p.requires_grad = False
        model.eval()
        n_trainable = sum(p.requires_grad for p in model.parameters())
        ok = check("All Stage-1 params frozen (requires_grad=False)", n_trainable == 0, f"trainable={n_trainable}")
        all_ok &= ok
    except Exception as e:
        check("Freezing Stage-1 model", False, repr(e))
        traceback.print_exc()
        return False

    # ---- 7. Stage-2 feature extraction (frozen, zero-shift z(0)) ----
    try:
        feats = model.infer_stage2_features(frames, mel)
        v2, a2, z0 = feats["visual"], feats["audio"], feats["cross_modal"]
        ok = check(
            "Stage-2 features shapes (v, a, z0 all (B,Tv,f))",
            v2.shape == (b, tv, model_cfg["feature_dim"])
            and a2.shape == (b, tv, model_cfg["feature_dim"])
            and z0.shape == (b, tv, model_cfg["feature_dim"]),
            f"v={tuple(v2.shape)} a={tuple(a2.shape)} z0={tuple(z0.shape)}",
        )
        all_ok &= ok
        ok = check("Stage-2 features have no NaN/Inf", not any(has_nan_or_inf(x) for x in (v2, a2, z0)))
        all_ok &= ok
    except Exception as e:
        check("Stage-2 feature extraction", False, repr(e))
        traceback.print_exc()
        return False

    # ---- 8. Classifier forward + loss + backward, frozen check ----
    try:
        num_frames_for_head = model_cfg.get("classifier_num_frames", data_cfg["num_frames"])
        classifier = DeepfakeClassifier(
            feature_dim=model_cfg["feature_dim"],
            levels=model_cfg["classifier_levels"],
            num_frames=num_frames_for_head,
        ).to(device)
        classifier.train()

        # frames/mel currently have Tv == num_frames from the dataset config,
        # required by the classifier head's flatten operation.
        logits = classifier(feats)
        ok = check("Classifier output shape (B,)", logits.shape == (b,), f"got {tuple(logits.shape)}")
        all_ok &= ok
        ok = check("Classifier logits finite (no NaN/Inf)", torch.isfinite(logits).all().item())
        all_ok &= ok

        bce = nn.BCEWithLogitsLoss()
        cls_loss = bce(logits, labels.float())
        ok = check("Classification loss is finite scalar", torch.isfinite(cls_loss).item(), f"loss={cls_loss.item():.6f}")
        all_ok &= ok

        clf_opt = AdamW(classifier.parameters(), lr=1e-4)
        clf_opt.zero_grad(set_to_none=True)
        cls_loss.backward()

        clf_grad = classifier.head.fc1.weight.grad
        ok = check(
            "Gradients reach classifier params (non-zero, non-NaN)",
            clf_grad is not None and clf_grad.norm().item() > 0 and not has_nan_or_inf(clf_grad),
        )
        all_ok &= ok

        ve_grad_after = model.visual_encoder.proj.weight.grad
        ok = check(
            "Frozen Stage-1 model received NO gradient from Stage-2 backward",
            ve_grad_after is None,
            f"grad={'None' if ve_grad_after is None else ve_grad_after.norm().item()}",
        )
        all_ok &= ok
        clf_opt.step()
        check("Optimizer step on Stage-2 classifier params", True)
    except Exception as e:
        check("Stage-2 classifier forward/loss/backward", False, repr(e))
        traceback.print_exc()
        return False

    return all_ok


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    device = torch.device(args.device)

    print_env()

    dataset_root = Path(cfg["paths"]["dataset_root"])
    manifest = Path(cfg["paths"]["manifest"])
    if not manifest.is_absolute():
        manifest = Path(__file__).resolve().parent / manifest

    print(f"dataset_root: {dataset_root} (exists={dataset_root.exists()})")
    print(f"manifest: {manifest} (exists={manifest.exists()})")
    print()

    if not manifest.exists():
        print(f"[{FAIL}] manifest.csv not found at {manifest} -- aborting.")
        sys.exit(1)
    if not dataset_root.exists():
        print(f"[{FAIL}] dataset_root not found at {dataset_root} -- aborting.")
        sys.exit(1)

    ckpt_out = Path(args.ckpt_out)
    ckpt_out.parent.mkdir(parents=True, exist_ok=True)

    results = {}
    for variant in ["decoder", "sparse_encoder"]:
        results[variant] = run_variant(
            variant, cfg, dataset_root, manifest, device, args.n_samples, args.batch_size, ckpt_out
        )
        print()

    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    overall = True
    for variant, ok in results.items():
        print(f"[{PASS if ok else FAIL}] variant={variant}")
        overall &= ok

    print()
    if overall:
        print("ALL SANITY CHECKS PASSED. Full training was NOT run (as requested).")
    else:
        print("ONE OR MORE SANITY CHECKS FAILED. See details above. Full training was NOT run.")
    sys.exit(0 if overall else 1)


if __name__ == "__main__":
    main()
