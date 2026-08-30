"""Stage-2 deepfake classifier with alternating cross-attention (Fig. 3)."""

from __future__ import annotations

import torch
import torch.nn as nn


class AlternatingCrossAttention(nn.Module):
    """L levels of (cross-attn with visual, cross-attn with audio, FFN) -> x(l) (Fig. 3)."""

    def __init__(self, dim: int, levels: int = 2, nhead: int = 4, ffn_hidden: int | None = None):
        super().__init__()
        self.levels = levels
        hidden = ffn_hidden or dim * 2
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
            # Per-level readout is an FFN (Sec. 3.2: "output z(l) is passed
            # through a feed-forward network to generate features x(l)"),
            # not a single linear projection.
            self.projections.append(
                nn.Sequential(
                    nn.Linear(dim, hidden),
                    nn.ReLU(inplace=True),
                    nn.Linear(hidden, dim),
                )
            )

    def forward(
        self,
        z0: torch.Tensor,
        visual: torch.Tensor,
        audio: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        z = z0
        level_feats: list[torch.Tensor] = []
        for v_dec, a_dec, ffn in zip(self.v_decoders, self.a_decoders, self.projections):
            z = v_dec(z, visual)
            z = a_dec(z, audio)
            level_feats.append(ffn(z))
        return z, level_feats


class ClassificationHead(nn.Module):
    """Linear -> 4x Conv1D blocks -> flatten -> 2x Linear (Sec. 3.2).

    Sec. 3.2: "a linear layer, followed by four blocks of 1-d convolutions,
    each of output channels [2f, f, f/2, f/4]... ReLU activations, flatten
    function, and 2 linear layers of output dimension 128 and 1". Flatten
    (not pooling) is used so the classifier sees every temporal position of
    the L*f-channel fused feature explicitly, preserving frame-level
    synchronization signal instead of averaging it away. This requires a
    fixed number of frames T at both train and eval time (T = num_frames
    from the dataset/config, e.g. 64).
    """

    def __init__(self, in_channels: int, feature_dim: int, num_frames: int):
        super().__init__()
        self.num_frames = num_frames
        # Initial linear layer, applied per-frame on the channel dimension
        # before the 1-D conv stack (channel ordering along T is unchanged).
        self.input_proj = nn.Linear(in_channels, in_channels)

        channels = [2 * feature_dim, feature_dim, feature_dim // 2, feature_dim // 4]
        layers: list[nn.Module] = []
        prev = in_channels
        for ch in channels:
            layers.extend([nn.Conv1d(prev, ch, kernel_size=3, padding=1), nn.ReLU(inplace=True)])
            prev = ch
        self.conv = nn.Sequential(*layers)

        self.flatten = nn.Flatten(start_dim=1)
        self.fc1 = nn.Linear(prev * num_frames, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L*D, T)
        t = x.size(-1)
        if t != self.num_frames:
            raise ValueError(
                f"ClassificationHead expects a fixed T={self.num_frames} frames "
                f"(flatten requires a fixed input size), got T={t}."
            )
        x = self.input_proj(x.transpose(1, 2).contiguous()).transpose(1, 2).contiguous()
        x = self.conv(x)
        x = self.flatten(x)
        x = torch.relu(self.fc1(x))
        return self.fc2(x).squeeze(-1)


class DeepfakeClassifier(nn.Module):
    def __init__(self, feature_dim: int = 256, levels: int = 2, num_frames: int = 64):
        super().__init__()
        self.fusion = AlternatingCrossAttention(feature_dim, levels=levels)
        self.head = ClassificationHead(
            in_channels=feature_dim * levels, feature_dim=feature_dim, num_frames=num_frames
        )

    def forward(self, features: dict[str, torch.Tensor]) -> torch.Tensor:
        z0 = features["cross_modal"]
        visual = features["visual"]
        audio = features["audio"]
        _, level_feats = self.fusion(z0, visual, audio)
        stacked = torch.cat(level_feats, dim=-1)  # (B, T, L*D)
        x = stacked.transpose(1, 2).contiguous()  # (B, L*D, T)
        return self.head(x)
