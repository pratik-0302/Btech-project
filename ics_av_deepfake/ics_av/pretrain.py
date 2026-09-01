"""Stage-1 pretraining: VV + AA + VA synchronization (Sec. 3.1).

Scope note: this project implements Sec. 3.1 (synchronization pretraining)
and Sec. 3.2 (deepfake classification) only. Sec. 3.3's temporal
localization pipeline (boundary/confidence-map prediction, BA-TFD+-style
fusion, NMS) is NOT implemented anywhere in this codebase.

Dataset-protocol note: the paper pretrains on VoxCeleb2/LRS2 and evaluates
classification on FakeAVCeleb/KoDF/DFDC (cross-dataset by design, to
measure generalization). This project pretrains and classifies on the same
dataset (LipSyncTimit), using the manifest's provided train/val/test splits
to separate stage-1 real-only data from stage-2 data. This is a deviation
from the paper's experimental protocol, and reported metrics here are not
directly comparable to the paper's benchmark tables.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .encoders import AudioEncoder, VisualEncoder
from .gaussian_targets import (
    cross_modal_target,
    intra_modal_target,
    intra_modal_target_renormalized,
    sync_mse_loss,
)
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
        intra_target_renormalize: bool = True,
    ):
        super().__init__()
        self.tau = tau
        self.sigma = sigma
        # Default True: matches the authors' reference implementation
        # (model/pretrain_model.py::sync_kl_loss), which unconditionally
        # renormalizes the VV/AA target to sum to 1 after max(). See
        # gaussian_targets.intra_modal_target_renormalized docstring.
        self.intra_target_renormalize = intra_target_renormalize

        self.visual_encoder = VisualEncoder(feature_dim, segment_size=segment_size)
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
        if self.intra_target_renormalize:
            target_intra = intra_modal_target_renormalized(self.tau, self.sigma, device)
        else:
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
        """Frozen inference for stage-2 classification (Fig. 3): v, a, z(0).

        Uses only the zero-shift (unshifted) VA pair via
        va_sync.infer_features, not the full 2*tau+1 shift loop used during
        pretraining/loss computation — inference operates on the video's
        true temporal alignment, not a search over shifts. VV/AA
        synchronization outputs are intentionally not returned; the paper's
        ablation (Sec. 4.3) found raw unimodal embeddings (v, a) outperform
        VV/AA sync features for stage-2, so v and a are used directly.

        "cross_modal" (z(0)) is (B,T,2f) for the sparse_encoder variant --
        the full VA fused width, not sliced down to f. The projection down
        to the classifier's d_model happens in DeepfakeClassifier.linear_av,
        matching the reference's class_model.py convention.
        """
        v, a = self.encode(frames, mel)
        z_va = self.va_sync.infer_features(v, a)
        return {"visual": v, "audio": a, "cross_modal": z_va}
