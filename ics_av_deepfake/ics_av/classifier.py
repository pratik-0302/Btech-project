"""Stage-2 deepfake classifier with alternating cross-attention (Fig. 3)."""

from __future__ import annotations

import torch
import torch.nn as nn


class AlternatingCrossAttention(nn.Module):
    """L levels of (cross-attn with visual, cross-attn with audio)."""

    def __init__(self, dim: int, levels: int = 2, nhead: int = 4):
        super().__init__()
        self.levels = levels
        self.v_decoders = nn.ModuleList()
        self.a_decoders = nn.ModuleList()
        self.projections = nn.ModuleList()
        for _ in range(levels):
            v_layer = nn.TransformerDecoderLayer(
                d_model=dim, nhead=nhead, dim_feedforward=dim * 2, batch_first=True, norm_first=True, dropout=0.0
            )
            a_layer = nn.TransformerDecoderLayer(
                d_model=dim, nhead=nhead, dim_feedforward=dim * 2, batch_first=True, norm_first=True, dropout=0.0
            )
            self.v_decoders.append(nn.TransformerDecoder(v_layer, num_layers=1))
            self.a_decoders.append(nn.TransformerDecoder(a_layer, num_layers=1))
            self.projections.append(nn.Linear(dim, dim))

    def forward(
        self,
        z0: torch.Tensor,
        visual: torch.Tensor,
        audio: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        z = z0
        level_feats: list[torch.Tensor] = []
        for v_dec, a_dec, proj in zip(self.v_decoders, self.a_decoders, self.projections):
            z = v_dec(z, visual)
            z = a_dec(z, audio)
            level_feats.append(proj(z))
        return z, level_feats


class ClassificationHead(nn.Module):
    """1D conv stack + MLP (Sec. 3.2)."""

    def __init__(self, in_channels: int, feature_dim: int):
        super().__init__()
        channels = [2 * feature_dim, feature_dim, feature_dim // 2, feature_dim // 4]
        layers: list[nn.Module] = []
        prev = in_channels
        for ch in channels:
            layers.extend([nn.Conv1d(prev, ch, kernel_size=3, padding=1), nn.ReLU(inplace=True)])
            prev = ch
        self.conv = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc1 = nn.Linear(prev, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L*D, T)
        x = self.conv(x)
        x = self.pool(x).squeeze(-1)
        x = torch.relu(self.fc1(x))
        return self.fc2(x).squeeze(-1)


class DeepfakeClassifier(nn.Module):
    def __init__(self, feature_dim: int = 256, levels: int = 2):
        super().__init__()
        self.fusion = AlternatingCrossAttention(feature_dim, levels=levels)
        self.head = ClassificationHead(in_channels=feature_dim * levels, feature_dim=feature_dim)

    def forward(self, features: dict[str, torch.Tensor]) -> torch.Tensor:
        z0 = features["cross_modal"]
        visual = features["visual"]
        audio = features["audio"]
        _, level_feats = self.fusion(z0, visual, audio)
        stacked = torch.cat(level_feats, dim=-1)  # (B, T, L*D)
        x = stacked.transpose(1, 2).contiguous()  # (B, L*D, T)
        return self.head(x)
