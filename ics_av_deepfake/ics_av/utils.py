"""Training utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader

from .dataset import LipSyncTimitDataset


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def collate_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    frames = torch.stack([b["frames"] for b in batch], dim=0)
    max_ta = max(b["mel"].shape[-1] for b in batch)
    mels = []
    for b in batch:
        mel = b["mel"]
        if mel.shape[-1] < max_ta:
            pad = mel.new_zeros(mel.shape[0], max_ta - mel.shape[-1])
            mel = torch.cat([mel, pad], dim=-1)
        mels.append(mel)
    mel = torch.stack(mels, dim=0)
    labels = torch.tensor([b["label"] for b in batch], dtype=torch.float32)
    return {
        "frames": frames,
        "mel": mel,
        "labels": labels,
        "meta": batch,
    }


def make_loader(
    cfg: dict[str, Any],
    split: str,
    filters: dict[str, str] | None = None,
    shuffle: bool = True,
    batch_size: int | None = None,
) -> DataLoader:
    data_cfg = cfg["data"]
    manifest = Path(cfg["paths"]["manifest"])
    if not manifest.is_absolute():
        manifest = Path(__file__).resolve().parent.parent / manifest

    ds = LipSyncTimitDataset(
        manifest_csv=manifest,
        dataset_root=cfg["paths"]["dataset_root"],
        split=split,
        filters=filters,
        num_frames=data_cfg["num_frames"],
        frame_size=data_cfg["frame_size"],
        sample_rate=data_cfg["sample_rate"],
        n_mels=data_cfg["n_mels"],
        hop_length=data_cfg["hop_length"],
    )

    bs = batch_size or cfg.get("train_pretrain", {}).get("batch_size", 4)
    return DataLoader(
        ds,
        batch_size=bs,
        shuffle=shuffle,
        num_workers=cfg.get("train_pretrain", {}).get("num_workers", 0),
        collate_fn=collate_batch,
        pin_memory=torch.cuda.is_available(),
    )


def save_checkpoint(path: Path, **payload: Any) -> None:
    """Atomic-ish checkpoint save: write to a temp file then rename.

    Writing to a `.tmp` path first and renaming avoids leaving a truncated/
    corrupt checkpoint on disk if the process is killed (e.g. a Colab
    disconnect) mid-write, which would otherwise break --resume.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def load_checkpoint(path: Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    return torch.load(path, map_location=map_location, weights_only=False)


def save_training_state(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_val_loss: float,
    config: dict[str, Any],
    seed: int,
    scheduler: Any = None,
    extra: dict[str, Any] | None = None,
) -> None:
    """Save a full resumable training checkpoint (Stage-1 pretraining).

    Contains everything --resume needs: model/optimizer/scheduler state,
    the epoch just completed, the best validation loss seen so far, the
    full run config, and the random seed the run was started with.
    """
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "epoch": epoch,
        "best_val_loss": best_val_loss,
        "config": config,
        "seed": seed,
    }
    if extra:
        payload.update(extra)
    save_checkpoint(path, **payload)


def load_training_state(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load a checkpoint written by save_training_state and restore in-place.

    Returns the raw checkpoint dict so callers can read back epoch/
    best_val_loss/seed/config. Restores model (always), optimizer and
    scheduler (if provided and present in the checkpoint) in-place.
    """
    ckpt = load_checkpoint(path, map_location=map_location)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    return ckpt
