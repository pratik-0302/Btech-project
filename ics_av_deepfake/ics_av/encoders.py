"""Visual and audio encoders (lightweight stand-in for AV-HuBERT ResNet-18 / ViT)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18


class VisualEncoder(nn.Module):
    """Frame-level visual features with an AV-HuBERT-style 3D temporal
    frontend before a ResNet-18 body (matches the authors' reference
    model/resnet_avhubert.py::ResEncoder architecture): (B,Tv,C,H,W) -> (B,Tv,D).

    The 3D frontend (Conv3d -> BatchNorm3d -> ReLU -> MaxPool3d) replaces
    torchvision's standard 2D ResNet stem (conv1/bn1/relu/maxpool) -- only
    layer1..layer4 and avgpool from torchvision's resnet18 are used,
    matching ResEncoder.forward's structure exactly (frontend3D -> per-frame
    2D reshape -> trunk.layer1..4 -> avgpool -> out_proj). The stem and fc
    of the underlying resnet18 are never called and are not registered as
    submodules, so they do not appear in this module's state_dict.
    """

    def __init__(self, feature_dim: int = 256, segment_size: int = 15):
        super().__init__()
        self.frontend3d = nn.Sequential(
            nn.Conv3d(
                3, 64,
                kernel_size=(segment_size, 7, 7),
                stride=(1, 2, 2),
                padding=(segment_size // 2, 3, 3),
            ),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
        )
        backbone = resnet18(weights=None)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.avgpool = backbone.avgpool
        self.proj = nn.Linear(512, feature_dim)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = frames.shape
        x = frames.transpose(1, 2)  # (B,T,C,H,W) -> (B,C,T,H,W)
        x = self.frontend3d(x)  # (B,64,T,H',W'), T preserved (stride=1 on temporal dim)
        _, cf, tf, hf, wf = x.shape
        x = x.transpose(1, 2).reshape(b * tf, cf, hf, wf)  # (B*T,64,H',W')

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)  # (B*T,512,1,1)
        x = x.flatten(1)  # (B*T,512)

        x = self.proj(x)  # (B*T,feature_dim)
        return x.reshape(b, tf, -1)  # (B,T,feature_dim) -- channels-last, project convention preserved


class AudioEncoder(nn.Module):
    """Log-mel spectrogram -> frame-aligned audio features (B, Tv, D).

    Conv stack, Transformer depth/width/heads, mel handling, and the
    target_len interpolation are unchanged. The only addition is
    sinusoidal positional encoding (reference-style sin/cos, matching
    model/vit_encoder.py::PositionalEncoding and
    model/sync_model.py::PositionalEncoding) applied immediately before
    the transformer runs -- previously there was no positional signal of
    any kind here.
    """

    def __init__(
        self,
        n_mels: int = 80,
        feature_dim: int = 256,
        num_layers: int = 4,
        nhead: int = 4,
        max_len: int = 5000,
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

        # Reference-style sinusoidal positional encoding (sin/cos), added
        # before the transformer. Fixed (non-learned) buffer.
        pe = torch.zeros(max_len, 256)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, 256, 2) * -(math.log(10000.0) / 256))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pos_encoding", pe.unsqueeze(0))  # (1, max_len, 256)

    def forward(self, mel: torch.Tensor, target_len: int) -> torch.Tensor:
        """
        mel: (B, n_mels, Ta)
        returns: (B, target_len, D)
        """
        x = mel.unsqueeze(1)  # (B, 1, n_mels, Ta)
        x = self.conv(x)  # (B, 256, H', T')
        x = x.mean(dim=2)  # pool mel bins -> (B, 256, T')
        x = x.transpose(1, 2).contiguous()  # (B, T', 256)
        x = x + self.pos_encoding[:, : x.size(1)]  # add sinusoidal PE
        x = self.transformer(x)
        x = self.proj(x)
        x = x.transpose(1, 2).contiguous()
        x = F.interpolate(x, size=target_len, mode="linear", align_corners=False)
        return x.transpose(1, 2).contiguous()
