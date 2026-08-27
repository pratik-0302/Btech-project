"""Visual and audio encoders (lightweight stand-in for AV-HuBERT ResNet-18 / ViT)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18


class VisualEncoder(nn.Module):
    """Frame-level visual features: (B, Tv, C, H, W) -> (B, Tv, D)."""

    def __init__(self, feature_dim: int = 256):
        super().__init__()
        backbone = resnet18(weights=None)
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.proj = nn.Linear(512, feature_dim)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = frames.shape
        x = frames.reshape(b * t, c, h, w)
        feats = self.backbone(x)
        feats = self.proj(feats)
        return feats.reshape(b, t, -1)


class AudioEncoder(nn.Module):
    """Log-mel spectrogram -> frame-aligned audio features (B, Tv, D)."""

    def __init__(
        self,
        n_mels: int = 80,
        feature_dim: int = 256,
        num_layers: int = 4,
        nhead: int = 4,
    ):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=256,
            nhead=nhead,
            dim_feedforward=512,
            batch_first=True,
            norm_first=True,
            dropout=0.0,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.proj = nn.Linear(256, feature_dim)

    def forward(self, mel: torch.Tensor, target_len: int) -> torch.Tensor:
        """
        mel: (B, n_mels, Ta)
        returns: (B, target_len, D)
        """
        x = mel.unsqueeze(1)  # (B, 1, n_mels, Ta)
        x = self.conv(x)  # (B, 256, H', T')
        x = x.mean(dim=2)  # pool mel bins -> (B, 256, T')
        x = x.transpose(1, 2).contiguous()
        x = self.transformer(x)
        x = self.proj(x)
        x = x.transpose(1, 2).contiguous()
        x = F.interpolate(x, size=target_len, mode="linear", align_corners=False)
        return x.transpose(1, 2).contiguous()
