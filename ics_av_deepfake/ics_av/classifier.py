"""Stage-2 deepfake classifier with alternating cross-attention (Fig. 3).

Architecture ported from the authors' reference implementation
(model/class_model.py::ClassificationModel,
github.com/AshutoshAnshul/ics-av-deepfake) rather than inferred from the
paper's Sec. 3.2 prose alone, per the classification reference-to-code
audit. Deviations from the reference are documented inline at the
specific point they occur.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class AlternatingCrossAttention(nn.Module):
    """K levels of (cross-attn with v, cross-attn with a, Linear readout).

    Exact port of ClassificationModel's decoder_layers_1/decoder_layers_2/
    linear_layers (class_model.py:40-51, 113-117): each level runs
    TransformerDecoderLayer(av, v) then TransformerDecoderLayer(prev, a),
    both post-norm (norm_first=False, PyTorch's default -- the reference
    never sets norm_first) with dropout=0.1 (reference default), then
    projects the level's output through a single bare Linear (no
    activation) collected into a list for later concatenation. The running
    `output` (not the per-level Linear projection) is threaded to the next
    level, matching the reference exactly.
    """

    def __init__(self, dim: int, levels: int = 3, nhead: int = 4, readout_dim: int = 256):
        super().__init__()
        self.levels = levels
        self.v_decoders = nn.ModuleList()
        self.a_decoders = nn.ModuleList()
        self.readouts = nn.ModuleList()
        for _ in range(levels):
            v_layer = nn.TransformerDecoderLayer(
                d_model=dim, nhead=nhead, dim_feedforward=dim * 2,
                dropout=0.1, batch_first=True, norm_first=False,
            )
            a_layer = nn.TransformerDecoderLayer(
                d_model=dim, nhead=nhead, dim_feedforward=dim * 2,
                dropout=0.1, batch_first=True, norm_first=False,
            )
            self.v_decoders.append(nn.TransformerDecoder(v_layer, num_layers=1))
            self.a_decoders.append(nn.TransformerDecoder(a_layer, num_layers=1))
            # Reference: a single bare Linear per level, no activation
            # (class_model.py:49-51), not an FFN.
            self.readouts.append(nn.Linear(dim, readout_dim))

    def forward(
        self,
        av: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
    ) -> list[torch.Tensor]:
        output = av
        level_feats: list[torch.Tensor] = []
        for v_dec, a_dec, readout in zip(self.v_decoders, self.a_decoders, self.readouts):
            output = v_dec(output, v)
            output = a_dec(output, a)
            level_feats.append(readout(output))
        return level_feats


class ClassificationHead(nn.Module):
    """Linear(T,T) over time -> 4x strided Conv1D -> flatten -> 2x Linear.

    Exact port of ClassificationModel's tail (class_model.py:53-69,
    122-134): after concatenating the K level readouts, permute to
    (B,C,T), apply a Linear over the TEMPORAL axis (linear_transform),
    then 4 stride-2 Conv1d+ReLU blocks that progressively downsample T by
    16x (e.g. 64->32->16->8->4), flatten, and project to a single logit
    via 2 linear layers.

    NOTE: `linear_transform` (a Linear mixing values across time
    positions, applied per-channel) is present in the reference code but
    is NOT described anywhere in the paper's Sec. 3.2 prose ("a linear
    layer, followed by four blocks of 1-d convolutions...") -- that prose
    most naturally reads as a per-frame channel-mixing linear, not a
    time-axis one. This is a case where the reference implementation and
    the paper's text plausibly disagree; per project decision, the
    reference's actual time-axis Linear(T,T) is implemented here as
    ground truth, not the paper-prose reading used in an earlier version
    of this file (which had a per-frame Linear on the channel axis
    instead).

    Also note: the reference's padding_mask multiply (class_model.py:122,
    `x = x * (~padding_mask.unsqueeze(-1))`) is NOT implemented here --
    this project's dataset has no valid-length/padding-mask concept
    (every sample is uniformly resampled to a fixed num_frames), so there
    is no mask to multiply by; adding dataset-level padding-mask
    infrastructure is explicitly out of scope for this change.
    """

    def __init__(self, in_channels: int, linear_layer_out: int, num_frames: int):
        super().__init__()
        self.num_frames = num_frames

        # Reference: Linear(max_len, max_len) applied on the time axis
        # after permuting to (B, C, T) -- this project's fixed num_frames
        # is the equivalent of the reference's max_len.
        self.linear_transform = nn.Linear(num_frames, num_frames)

        # Reference conv channel progression (class_model.py:56-59):
        # K*linear_layer_out -> 2*linear_layer_out -> linear_layer_out ->
        # linear_layer_out//2 -> linear_layer_out//4, each stride=2.
        self.conv1 = nn.Conv1d(in_channels, 2 * linear_layer_out, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv1d(2 * linear_layer_out, linear_layer_out, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv1d(linear_layer_out, linear_layer_out // 2, kernel_size=3, stride=2, padding=1)
        self.conv4 = nn.Conv1d(linear_layer_out // 2, linear_layer_out // 4, kernel_size=3, stride=2, padding=1)
        self.relu = nn.ReLU()

        # Reference: conv_output_size = max_len // 16 (+1 if not divisible),
        # since 4 stride-2 convs downsample T by 16x total.
        conv_output_size = num_frames // 16
        if num_frames % 16 != 0:
            conv_output_size += 1
        linear_size = linear_layer_out // 4

        self.flatten = nn.Flatten(start_dim=1)
        self.fc1 = nn.Linear(linear_size * conv_output_size, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, K*linear_layer_out)
        t = x.size(1)
        if t != self.num_frames:
            raise ValueError(
                f"ClassificationHead expects a fixed T={self.num_frames} frames "
                f"(linear_transform and the flatten size require a fixed input size), got T={t}."
            )
        x = x.transpose(1, 2).contiguous()  # (B, K*linear_layer_out, T)
        x = self.linear_transform(x)  # Linear over the TIME axis, shape unchanged
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv3(x))
        x = self.relu(self.conv4(x))
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        return self.fc2(x).squeeze(-1)  # (B,) -- kept as a flat logit (not reference's (B,1))
        # to match this project's existing BCEWithLogitsLoss(logits, labels)
        # call in train_classify.py/evaluate.py, which expects (B,) to
        # match labels' shape; mathematically equivalent to the
        # reference's (B,1) + labels.unsqueeze(1) convention.


class DeepfakeClassifier(nn.Module):
    def __init__(
        self,
        feature_dim: int = 256,
        levels: int = 3,
        num_frames: int = 64,
        linear_layer_out: int | None = None,
    ):
        super().__init__()
        linear_layer_out = linear_layer_out or feature_dim

        # Reference (class_model.py:35): "convert this to nn.Linear(2*d_model,
        # d_model) in case using sparse encoder variant" -- z0 (av) is
        # (B,T,2f) for the sparse_encoder variant, so linear_av projects
        # 2f -> f (d_model). v/a (visual/audio) are already f-wide.
        self.linear_av = nn.Linear(feature_dim * 2, feature_dim)
        self.linear_v = nn.Linear(feature_dim, feature_dim)
        self.linear_a = nn.Linear(feature_dim, feature_dim)

        self.fusion = AlternatingCrossAttention(feature_dim, levels=levels, readout_dim=linear_layer_out)
        self.head = ClassificationHead(
            in_channels=levels * linear_layer_out,
            linear_layer_out=linear_layer_out,
            num_frames=num_frames,
        )

    def forward(self, features: dict[str, torch.Tensor]) -> torch.Tensor:
        z0 = features["cross_modal"]  # (B, T, 2f)
        visual = features["visual"]  # (B, T, f)
        audio = features["audio"]  # (B, T, f)

        av = self.linear_av(z0)  # (B, T, f)
        v = self.linear_v(visual)  # (B, T, f)
        a = self.linear_a(audio)  # (B, T, f)

        level_feats = self.fusion(av, v, a)
        stacked = torch.cat(level_feats, dim=-1)  # (B, T, levels*linear_layer_out)
        return self.head(stacked)
