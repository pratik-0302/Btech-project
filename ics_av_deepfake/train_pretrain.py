#!/usr/bin/env python3
"""Stage 1: self-supervised sync pretraining on REAL LipSyncTimit videos only.

Checkpoint-safe for Colab: saves `latest.pt` after every epoch and `best.pt`
whenever held-out validation loss improves, and supports --resume to
continue an interrupted run from the correct epoch with optimizer/scheduler/
best-loss state restored. Model architecture, loss functions, dataset, and
hyperparameters are unchanged from before this feature was added.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from ics_av.pretrain import PretrainModel
from ics_av.utils import (
    load_config,
    make_loader,
    save_training_state,
    load_training_state,
    load_checkpoint,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ICS-AV stage-1 pretraining")
    p.add_argument("--config", default="config.yaml")
    dev_default = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--device", default=dev_default)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--resume",
        nargs="?",
        const="__auto__",
        default=None,
        help="Resume from a checkpoint. Pass a path, or use bare --resume to "
        "auto-resume from <output_dir>/pretrain/latest.pt if it exists.",
    )
    p.add_argument(
        "--max-epochs-override",
        type=int,
        default=None,
        help="Override train_pretrain.epochs from config (useful for a tiny/1-epoch sanity run).",
    )
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def run_validation(model: PretrainModel, loader, device: torch.device) -> float:
    model.eval()
    total = 0.0
    n = 0
    for batch in loader:
        frames = batch["frames"].to(device)
        mel = batch["mel"].to(device)
        outputs = model(frames, mel)
        losses = model.compute_loss(outputs)
        total += float(losses["loss"].item())
        n += 1
    model.train()
    return total / max(n, 1)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    device = torch.device(args.device)

    sync_cfg = cfg["sync"]
    model_cfg = cfg["model"]
    train_cfg = cfg["train_pretrain"]

    set_seed(args.seed)

    model = PretrainModel(
        feature_dim=model_cfg["feature_dim"],
        tau=sync_cfg["tau"],
        segment_size=sync_cfg["segment_size"],
        sigma=sync_cfg["sigma"],
        variant=sync_cfg["variant"],
        sync_layers=model_cfg["sync_layers"],
        n_mels=cfg["data"]["n_mels"],
        intra_target_renormalize=sync_cfg.get("intra_target_renormalize", True),
    ).to(device)

    train_loader = make_loader(
        cfg,
        split="train",
        filters=train_cfg["filter"],
        shuffle=True,
        batch_size=train_cfg["batch_size"],
    )
    # Held-out real-video split for Stage-1 model selection (best.pt). Stage 1
    # is unsupervised (no classification labels used here) -- this is the
    # pretraining sync loss (Eq. 5) evaluated on unseen real videos, not a
    # downstream deepfake-classification metric.
    val_loader = make_loader(
        cfg,
        split="val",
        filters=train_cfg["filter"],
        shuffle=False,
        batch_size=train_cfg["batch_size"],
    )

    opt = AdamW(model.parameters(), lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"])
    # Matches the authors' reference (model/pretrain_model.py::
    # ConsistencyPretrainEncoderModel.configure_optimizers): AdamW +
    # ReduceLROnPlateau monitored on val_loss.
    scheduler = ReduceLROnPlateau(opt, factor=0.5, patience=3, min_lr=1e-8)

    out_dir = Path(cfg["paths"]["output_dir"]) / "pretrain"
    out_dir.mkdir(parents=True, exist_ok=True)
    latest_path = out_dir / "latest.pt"
    best_path = out_dir / "best.pt"

    start_epoch = 1
    best_val_loss = float("inf")

    resume_path: Path | None = None
    if args.resume is not None:
        resume_path = latest_path if args.resume == "__auto__" else Path(args.resume)

    if resume_path is not None:
        if not resume_path.exists():
            raise FileNotFoundError(f"--resume checkpoint not found: {resume_path}")
        ckpt = load_training_state(resume_path, model=model, optimizer=opt, scheduler=scheduler, map_location=device)
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_loss = float(ckpt["best_val_loss"])
        resumed_seed = ckpt.get("seed")
        print(
            f"Resumed from {resume_path} | completed_epoch={ckpt['epoch']} "
            f"best_val_loss={best_val_loss:.4f} original_seed={resumed_seed}"
        )
        if resumed_seed is not None and resumed_seed != args.seed:
            print(
                f"WARNING: checkpoint was trained with seed={resumed_seed}, "
                f"but --seed={args.seed} was passed for this run. Data "
                f"shuffling/augmentation order will differ from the original run."
            )

    total_epochs = args.max_epochs_override or train_cfg["epochs"]
    if start_epoch > total_epochs:
        print(f"start_epoch={start_epoch} > total_epochs={total_epochs}; nothing to do.")
        return

    print(f"Pretraining on {len(train_loader.dataset)} real videos (val: {len(val_loader.dataset)})")
    for epoch in range(start_epoch, total_epochs + 1):
        model.train()
        running = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{total_epochs}"):
            frames = batch["frames"].to(device)
            mel = batch["mel"].to(device)

            outputs = model(frames, mel)
            losses = model.compute_loss(outputs)
            loss = losses["loss"]

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            running += float(loss.item())

        train_avg = running / max(len(train_loader), 1)
        val_avg = run_validation(model, val_loader, device)
        scheduler.step(val_avg)
        print(f"Epoch {epoch} | train_loss={train_avg:.4f} val_loss={val_avg:.4f} lr={opt.param_groups[0]['lr']:.2e}")

        save_training_state(
            latest_path,
            model=model,
            optimizer=opt,
            epoch=epoch,
            best_val_loss=min(best_val_loss, val_avg),
            config=cfg,
            seed=args.seed,
            scheduler=scheduler,
            extra={"train_loss": train_avg, "val_loss": val_avg},
        )

        if val_avg < best_val_loss:
            best_val_loss = val_avg
            save_training_state(
                best_path,
                model=model,
                optimizer=opt,
                epoch=epoch,
                best_val_loss=best_val_loss,
                config=cfg,
                seed=args.seed,
                scheduler=scheduler,
                extra={"train_loss": train_avg, "val_loss": val_avg},
            )
            print(f"  New best val_loss={best_val_loss:.4f} -> saved {best_path}")

    print(f"Done. latest={latest_path} best={best_path} (best_val_loss={best_val_loss:.4f})")


if __name__ == "__main__":
    main()
