"""Stage-1 pretraining: VV + AA + VA synchronization (Sec. 3.1)."""

from __future__ import annotations

import torch
import torch.nn as nn

from .encoders import AudioEncoder, VisualEncoder
from .gaussian_targets import cross_modal_target, intra_modal_target, sync_mse_loss
from .sync_model import SynchronizationModel


class PretrainModel(nn.Module):
    def __init__(
        self,
        feature_dim: int = 256,
        tau: int = 15,
        segment_size: int = 15,
        sigma: float = 1.5,
        variant: str = "sparse_encoder",
        sync_layers: int = 2,
        n_mels: int = 80,
    ):
        super().__init__()
        self.tau = tau
        self.sigma = sigma

        self.visual_encoder = VisualEncoder(feature_dim)
        self.audio_encoder = AudioEncoder(n_mels=n_mels, feature_dim=feature_dim)

        sync_kwargs = dict(
            feature_dim=feature_dim,
            tau=tau,
            segment_size=segment_size,
            variant=variant,
            sync_layers=sync_layers,
        )
        self.vv_sync = SynchronizationModel(**sync_kwargs)
        self.aa_sync = SynchronizationModel(**sync_kwargs)
        self.va_sync = SynchronizationModel(**sync_kwargs)

    def encode(self, frames: torch.Tensor, mel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        v = self.visual_encoder(frames)
        a = self.audio_encoder(mel, target_len=v.size(1))
        return v, a

    def forward(self, frames: torch.Tensor, mel: torch.Tensor) -> dict[str, torch.Tensor]:
        v, a = self.encode(frames, mel)
        gamma_vv = self.vv_sync(v, v)
        gamma_aa = self.aa_sync(a, a)
        gamma_va = self.va_sync(v, a)
        return {
            "visual": v,
            "audio": a,
            "gamma_vv": gamma_vv,
            "gamma_aa": gamma_aa,
            "gamma_va": gamma_va,
        }

    def compute_loss(self, outputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        device = outputs["gamma_va"].device
        target_va = cross_modal_target(self.tau, self.sigma, device)
        target_intra = intra_modal_target(self.tau, self.sigma, device)

        l_va = sync_mse_loss(outputs["gamma_va"], target_va)
        l_vv = sync_mse_loss(outputs["gamma_vv"], target_intra)
        l_aa = sync_mse_loss(outputs["gamma_aa"], target_intra)
        total = l_va + l_vv + l_aa
        return {"loss": total, "l_va": l_va, "l_vv": l_vv, "l_aa": l_aa}

    @torch.no_grad()
    def infer_stage2_features(
        self, frames: torch.Tensor, mel: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Frozen inference for classification / localization (Fig. 3)."""
        v, a = self.encode(frames, mel)
        z_va = self.va_sync.infer_features(v, a)
        return {"visual": v, "audio": a, "cross_modal": z_va}
