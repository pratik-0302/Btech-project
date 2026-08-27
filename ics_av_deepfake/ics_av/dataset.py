"""LipSyncTimit manifest dataset for ICS-AV training."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
import torchaudio
from torch.utils.data import Dataset


def resolve_video_path(row: pd.Series, dataset_root: Path) -> Path:
    """Map Colab-style manifest paths to local dataset root."""
    relpath = row.get("relpath")
    if isinstance(relpath, str) and relpath:
        candidate = dataset_root / relpath
        if candidate.exists():
            return candidate
    filepath = row.get("filepath", "")
    if isinstance(filepath, str) and filepath:
        p = Path(filepath)
        if p.exists():
            return p
        # Strip common Colab prefix and join with root
        parts = p.parts
        if "LipSyncTimitDataset" in parts:
            idx = parts.index("LipSyncTimitDataset")
            candidate = dataset_root.joinpath(*parts[idx + 1 :])
            if candidate.exists():
                return candidate
    raise FileNotFoundError(f"Cannot resolve video path for {row.get('filename')}")


class LipSyncTimitDataset(Dataset):
    def __init__(
        self,
        manifest_csv: str | Path,
        dataset_root: str | Path,
        split: str | None = None,
        filters: dict[str, str] | None = None,
        num_frames: int = 64,
        frame_size: int = 224,
        sample_rate: int = 16000,
        n_mels: int = 80,
        hop_length: int = 160,
    ):
        self.dataset_root = Path(dataset_root)
        self.num_frames = num_frames
        self.frame_size = frame_size
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.hop_length = hop_length

        df = pd.read_csv(manifest_csv)
        df = df[df["ok"].astype(str).str.lower().isin(["true", "1", "yes"])]

        if split is not None:
            df = df[df["split"] == split]

        if filters:
            for key, value in filters.items():
                df = df[df[key].astype(str) == str(value)]

        self.df = df.reset_index(drop=True)
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=512,
            hop_length=hop_length,
            n_mels=n_mels,
        )

    def __len__(self) -> int:
        return len(self.df)

    def _load_frames(self, video_path: Path) -> torch.Tensor:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open {video_path}")

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        indices = np.linspace(0, max(total - 1, 0), self.num_frames, dtype=int)

        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (self.frame_size, self.frame_size))
            frames.append(frame)

        cap.release()

        if not frames:
            frames = [np.zeros((self.frame_size, self.frame_size, 3), dtype=np.uint8)]

        while len(frames) < self.num_frames:
            frames.append(frames[-1])

        arr = np.stack(frames[: self.num_frames], axis=0).astype(np.float32) / 255.0
        arr = np.transpose(arr, (0, 3, 1, 2))  # TCHW
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
        arr = (arr - mean) / std
        return torch.from_numpy(arr)

    def _load_audio(self, video_path: Path) -> torch.Tensor:
        try:
            import av

            container = av.open(str(video_path))
            audio_stream = next((s for s in container.streams if s.type == "audio"), None)
            if audio_stream is not None:
                resampler = av.AudioResampler(format="fltp", layout="mono", rate=self.sample_rate)
                samples = []
                for frame in container.decode(audio_stream):
                    frame.pts = None
                    resample_out = resampler.resample(frame)
                    if resample_out:
                        for r in resample_out:
                            samples.append(r.to_ndarray())
                resample_out = resampler.resample(None)
                if resample_out:
                    for r in resample_out:
                        samples.append(r.to_ndarray())
                if samples:
                    arr = np.concatenate(samples, axis=1).squeeze(0)
                    return torch.from_numpy(arr)
        except Exception:
            pass

        waveform, sr = torchaudio.load(str(video_path))
        if waveform.size(0) > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sr != self.sample_rate:
            waveform = torchaudio.functional.resample(waveform, sr, self.sample_rate)
        return waveform.squeeze(0)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.df.iloc[index]
        video_path = resolve_video_path(row, self.dataset_root)

        frames = self._load_frames(video_path)
        waveform = self._load_audio(video_path)
        mel = torch.log(self.mel_transform(waveform) + 1e-6)

        label = int(row["label"])
        return {
            "frames": frames,
            "mel": mel,
            "label": label,
            "category": row.get("category", ""),
            "generator": row.get("generator", ""),
            "split": row.get("split", ""),
            "video_id": row.get("video_id", index),
            "path": str(video_path),
        }
