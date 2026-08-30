#!/usr/bin/env python3
"""Stage 1: self-supervised sync pretraining on REAL LipSyncTimit videos only."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.optim import AdamW
from tqdm import tqdm

from ics_av.pretrain import PretrainModel
from ics_av.utils import load_config, make_loader, save_checkpoint


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ICS-AV stage-1 pretraining")
    p.add_argument("--config", default="config.yaml")
    dev_default = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--device", default=dev_default)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    device = torch.device(args.device)

    sync_cfg = cfg["sync"]
    model_cfg = cfg["model"]
    train_cfg = cfg["train_pretrain"]

    model = PretrainModel(
        feature_dim=model_cfg["feature_dim"],
        tau=sync_cfg["tau"],
        segment_size=sync_cfg["segment_size"],
        sigma=sync_cfg["sigma"],
        variant=sync_cfg["variant"],
        sync_layers=model_cfg["sync_layers"],
        n_mels=cfg["data"]["n_mels"],
        intra_target_renormalize=sync_cfg.get("intra_target_renormalize", False),
    ).to(device)

    loader = make_loader(
        cfg,
        split="train",
        filters=train_cfg["filter"],
        shuffle=True,
        batch_size=train_cfg["batch_size"],
    )

    opt = AdamW(model.parameters(), lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"])

    out_dir = Path(cfg["paths"]["output_dir"]) / "pretrain"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Pretraining on {len(loader.dataset)} real videos")
    for epoch in range(1, train_cfg["epochs"] + 1):
        model.train()
        running = 0.0
        for batch in tqdm(loader, desc=f"Epoch {epoch}/{train_cfg['epochs']}"):
            frames = batch["frames"].to(device)
            mel = batch["mel"].to(device)

            outputs = model(frames, mel)
            losses = model.compute_loss(outputs)
            loss = losses["loss"]

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            running += float(loss.item())

        avg = running / max(len(loader), 1)
        print(f"Epoch {epoch} | loss={avg:.4f}")

        ckpt = out_dir / f"pretrain_epoch{epoch:03d}.pt"
        save_checkpoint(
            ckpt,
            epoch=epoch,
            model_state=model.state_dict(),
            config=cfg,
        )

    save_checkpoint(out_dir / "pretrain_final.pt", model_state=model.state_dict(), config=cfg)
    print(f"Saved final checkpoint to {out_dir / 'pretrain_final.pt'}")


if __name__ == "__main__":
    main()
