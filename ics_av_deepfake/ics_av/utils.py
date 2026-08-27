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
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path: Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    return torch.load(path, map_location=map_location)
