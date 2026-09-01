"""Synchronization attention models (decoder + sparse encoder variants)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SparseAttentionEncoder(nn.Module):
    """One layer of window-level sparse attention — exact port of the
    authors' reference implementation (model/transformer.py::SparseAttentionEncoder,
    github.com/AshutoshAnshul/ics-av-deepfake). This is the ground-truth
    reference architecture, verified directly against the authors' source
    (not inferred from Fig. 2b's diagram alone): LayerNorm sharing and
    padding-mask semantics (True=padded/invalid, False=valid) were
    independently confirmed by tracing pretrain_model.py's sync_single_loss
    and SyncModelSparse's shift-padding logic before this was written.

    feature_dim here is the CONCATENATED video+audio width (2 * per-modality
    f), matching how the reference constructs it:
    SparseAttentionEncoder(feature_dim=2*feature_size, kernel_size=segment_size).
    """

    def __init__(self, feature_dim: int, kernel_size: int, num_groups: int = 8):
        super().__init__()
        self.feature_dim = feature_dim
        self.kernel_size = kernel_size
        self.padding = (kernel_size - 1) // 2

        self.ln = nn.LayerNorm(feature_dim // 2)  # single instance, shared between video and audio

        self.shared_conv_q = nn.Conv1d(
            feature_dim // 2, feature_dim // 2, kernel_size,
            padding=self.padding, groups=feature_dim // 2,
        )
        self.shared_conv_v = nn.Conv1d(
            feature_dim // 2, feature_dim // 2, kernel_size,
            padding=self.padding, groups=feature_dim // 2,
        )

        self.pointwise_conv_q = nn.Conv1d(feature_dim, feature_dim, kernel_size=1)
        self.pointwise_conv_v = nn.Conv1d(feature_dim, feature_dim, kernel_size=1)

        self.group_norm = nn.GroupNorm(num_groups, feature_dim)

        self.residual_conv1 = nn.Conv1d(feature_dim, 2 * feature_dim, kernel_size=1)
        self.residual_conv2 = nn.Conv1d(2 * feature_dim, feature_dim, kernel_size=1)

    def forward(
        self,
        video_encoding: torch.Tensor,
        audio_encoding: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # video_encoding, audio_encoding: (B, T, f)
        video_encoding = self.ln(video_encoding)
        audio_encoding = self.ln(audio_encoding)  # same self.ln instance as above

        video_encoding = video_encoding.transpose(1, 2).contiguous()  # (B, f, T)
        audio_encoding = audio_encoding.transpose(1, 2).contiguous()  # (B, f, T)

        x = torch.cat([video_encoding, audio_encoding], dim=1)  # (B, 2f, T) -- residual base

        video_q = self.shared_conv_q(video_encoding)  # (B, f, T)
        audio_q = self.shared_conv_q(audio_encoding)  # (B, f, T) -- same weights as video_q
        video_v = self.shared_conv_v(video_encoding)  # (B, f, T)
        audio_v = self.shared_conv_v(audio_encoding)  # (B, f, T) -- same weights as video_v

        q = torch.cat([video_q, audio_q], dim=1)  # (B, 2f, T)
        v = torch.cat([video_v, audio_v], dim=1)  # (B, 2f, T)

        q = self.pointwise_conv_q(q)  # (B, 2f, T)
        v = self.pointwise_conv_v(v)  # (B, 2f, T) -- independent weights from pointwise_conv_q

        if mask is not None:
            # mask: (B, T), True = padded/invalid, False = valid (confirmed
            # against reference pretrain_model.py's sync_single_loss and
            # SyncModelSparse's shift-padding usage). ~mask -> True/1 at
            # valid positions, zeroing out q/v at invalid ones.
            m = (~mask).unsqueeze(1).to(q.dtype)  # (B, 1, T)
            q = q * m
            v = v * m

        attention_result = q * v  # (B, 2f, T) -- plain elementwise multiply, no sigmoid

        x = x + attention_result  # residual #1

        residual = F.relu(self.residual_conv1(self.group_norm(x)))
        residual = self.residual_conv2(residual)
        x = x + residual  # residual #2

        return x.transpose(1, 2).contiguous()  # (B, T, 2f)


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
        self.feature_dim = feature_dim  # needed to split (B,T,2f) back into two (B,T,f) halves between layers

        if variant == "decoder":
            self.block = DecoderSyncBlock(feature_dim, segment_size, sync_layers)
            self.score = nn.Linear(feature_dim, 1)
        elif variant == "sparse_encoder":
            self.sparse_layers = nn.ModuleList(
                [SparseAttentionEncoder(feature_dim * 2, segment_size) for _ in range(sync_layers)]
            )
            # Reference score head (model/sync_model.py::SyncModelSparse.linear_layers):
            # three chained linears, no activation between them.
            self.score = nn.Sequential(
                nn.Linear(feature_dim * 2, 256),
                nn.Linear(256, 64),
                nn.Linear(64, 1),
            )
        else:
            raise ValueError(f"Unknown sync variant: {variant}")

    def _run_sparse_stack(
        self, video_feat: torch.Tensor, audio_feat: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Run the stacked SparseAttentionEncoder layers, re-splitting the
        concatenated (B,T,2f) output into (B,T,f) video/audio halves between
        layers, exactly as SyncModelSparse.forward does in the reference.
        """
        x_feat = None
        for layer in self.sparse_layers:
            x_feat = layer(video_feat, audio_feat, mask)
            video_feat = x_feat[..., : self.feature_dim]
            audio_feat = x_feat[..., self.feature_dim :]
        return x_feat  # (B, T, 2f)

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
                x_feat = self._run_sparse_stack(primary, s)
                logits.append(self.score(x_feat))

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
        x_feat = self._run_sparse_stack(primary, s)
        return x_feat[..., : primary.size(-1)]
