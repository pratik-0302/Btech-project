"""Synchronization attention models (decoder + sparse encoder variants)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SparseWindowAttention(nn.Module):
    """Window-level conv attention (Fig. 2b, inspired by TriDet [45]).

    Per layer, following Fig. 2b: LayerNorm -> sparse window-conv attention
    (shared depthwise, independent pointwise "Convw" branches gated together)
    -> residual -> GroupNorm -> FFN -> residual. LayerNorm operates on the
    channel dim so it is applied in (B, T, D) layout; the conv branches need
    (B, D, T), so we transpose around them.
    """

    def __init__(self, dim: int, window: int, num_layers: int = 2):
        super().__init__()
        self.window = window
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(
                nn.ModuleDict(
                    {
                        "ln": nn.LayerNorm(dim),
                        "dw": nn.Conv1d(dim, dim, kernel_size=window, padding=window // 2, groups=dim),
                        "pw1": nn.Conv1d(dim, dim, kernel_size=1),
                        "pw2": nn.Conv1d(dim, dim, kernel_size=1),
                        "gn": nn.GroupNorm(8, dim),
                        "ff": nn.Sequential(
                            nn.Linear(dim, dim * 2),
                            nn.ReLU(inplace=True),
                            nn.Linear(dim * 2, dim),
                        ),
                    }
                )
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        h = x
        for layer in self.layers:
            residual = h
            normed = layer["ln"](h)  # (B, T, D) pre-norm, per Fig. 2b
            c = normed.transpose(1, 2).contiguous()  # (B, D, T) for conv branches
            shared = layer["dw"](c)  # shared depthwise output feeds both Convw branches
            signal = layer["pw1"](shared)
            gate = torch.sigmoid(layer["pw2"](shared))
            y = (signal * gate).transpose(1, 2).contiguous()  # (B, T, D)
            y = layer["gn"](y.transpose(1, 2).contiguous()).transpose(1, 2).contiguous()
            h = residual + y
            h = h + layer["ff"](h)
        return h


class DecoderSyncBlock(nn.Module):
    """Cross-attention decoder with band mask (Fig. 2a)."""

    def __init__(self, dim: int, segment_size: int, num_layers: int = 2, nhead: int = 4):
        super().__init__()
        self.segment_size = segment_size
        layer = nn.TransformerDecoderLayer(
            d_model=dim,
            nhead=nhead,
            dim_feedforward=dim * 2,
            batch_first=True,
            norm_first=True,
            dropout=0.0,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=num_layers)

    def _band_mask(self, length: int, device: torch.device) -> torch.Tensor:
        """k-band mask over the (query=primary, key=secondary) cross-attention grid.

        Shape (Tq, Tk) = (length, length): True at (i, j) means primary frame i
        is NOT allowed to attend to secondary frame j. Since primary and shifted
        secondary share the same temporal length Tv, this is a square band mask.
        """
        k = self.segment_size // 2
        idx = torch.arange(length, device=device)
        dist = (idx.unsqueeze(1) - idx.unsqueeze(0)).abs()
        mask = dist > k
        return mask

    def forward(self, primary: torch.Tensor, secondary: torch.Tensor) -> torch.Tensor:
        # Paper: k-band mask restricts primary(query) -> secondary(key/value)
        # cross-attention to a local segment. In nn.TransformerDecoder this is
        # the memory attention, so the mask must be passed as memory_mask, not
        # tgt_mask (which would instead mask self-attention among primary
        # tokens and leave cross-attention to secondary completely unmasked).
        mask = self._band_mask(primary.size(1), primary.device)
        return self.decoder(primary, secondary, memory_mask=mask)


class SynchronizationModel(nn.Module):
    """
    Predict frame-level temporal alignment between primary P and secondary S.

    Output Gamma: (B, Tv, 2*tau+1) softmax over temporal shifts.
    """

    def __init__(
        self,
        feature_dim: int,
        tau: int = 15,
        segment_size: int = 15,
        variant: str = "sparse_encoder",
        sync_layers: int = 2,
    ):
        super().__init__()
        self.tau = tau
        self.segment_size = segment_size
        self.variant = variant

        if variant == "decoder":
            self.block = DecoderSyncBlock(feature_dim, segment_size, sync_layers)
            self.score = nn.Linear(feature_dim, 1)
        elif variant == "sparse_encoder":
            self.block = SparseWindowAttention(feature_dim * 2, segment_size, sync_layers)
            self.score = nn.Linear(feature_dim * 2, 1)
        else:
            raise ValueError(f"Unknown sync variant: {variant}")

    def _shift_secondary(self, secondary: torch.Tensor, shift: int) -> torch.Tensor:
        """Temporally shift the secondary sequence by `shift` frames.

        Boundary handling: the paper does not specify how out-of-range
        frames at the sequence edges should be handled when shifting by up
        to +/-tau. We use edge-replication (repeat the first/last frame to
        fill the vacated positions) rather than e.g. reflect-padding or
        dropping/masking boundary frames from the loss. This is a disclosed
        implementation choice, not a paper-specified behavior: with a short
        clip (e.g. num_frames=64) and tau=15, a non-trivial fraction of
        frames near each edge see a partially or fully replicated secondary
        sequence, which can bias the synchronization score to look
        artificially high near the boundaries. Kept as-is intentionally;
        see the implementation review for the tradeoffs.
        """
        if shift == 0:
            return secondary
        if shift > 0:
            pad = secondary[:, :1, :].expand(-1, shift, -1).contiguous()
            shifted = torch.cat([pad, secondary[:, :-shift, :].contiguous()], dim=1).contiguous()
        else:
            s = -shift
            pad = secondary[:, -1:, :].expand(-1, s, -1).contiguous()
            shifted = torch.cat([secondary[:, s:, :].contiguous(), pad], dim=1).contiguous()
        return shifted

    def forward(self, primary: torch.Tensor, secondary: torch.Tensor) -> torch.Tensor:
        b, t, d = primary.shape
        logits = []
        for shift in range(-self.tau, self.tau + 1):
            s = self._shift_secondary(secondary, shift)
            if self.variant == "decoder":
                out = self.block(primary, s)
                sim = F.cosine_similarity(out, s, dim=-1, eps=1e-8)
                logits.append(sim.unsqueeze(-1))
            else:
                fused = torch.cat([primary, s], dim=-1).contiguous()
                out = self.block(fused)
                logits.append(self.score(out))

        phi = torch.cat(logits, dim=-1).contiguous()  # (B, T, 2*tau+1)
        if self.variant == "sparse_encoder":
            phi = phi.squeeze(-1)
        gamma = torch.softmax(phi, dim=-1)
        return gamma

    def infer_features(self, primary: torch.Tensor, secondary: torch.Tensor) -> torch.Tensor:
        """Cross-modal embedding z^(0) used in stage-2 (decoder output or fused features)."""
        s = self._shift_secondary(secondary, 0)
        if self.variant == "decoder":
            return self.block(primary, s)
        fused = torch.cat([primary, s], dim=-1)
        out = self.block(fused)
        return out[..., : primary.size(-1)]
