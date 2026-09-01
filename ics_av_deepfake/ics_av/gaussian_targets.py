"""Gaussian synchronization targets from ICCV 2025 ICS-AV paper (Sec. 3.1)."""

from __future__ import annotations

import math

import torch


def _truncated_normal_unnormalized(
    x: torch.Tensor,
    mean: float,
    sigma: float,
    low: float,
    high: float,
) -> torch.Tensor:
    """Unnormalized truncated normal PDF over integer shifts."""
    z = (x - mean) / sigma
    pdf = torch.exp(-0.5 * z * z)
    # Mask outside [low, high]
    pdf = pdf * ((x >= low) & (x <= high)).float()
    return pdf


def truncated_normal_target(
    tau: int,
    mean: float,
    sigma: float,
    device: torch.device | None = None,
) -> torch.Tensor:
    """1D truncated normal over integer domain [-tau, +tau], normalized."""
    shifts = torch.arange(-tau, tau + 1, device=device, dtype=torch.float32)
    pdf = _truncated_normal_unnormalized(shifts, mean, sigma, -tau, tau)
    total = pdf.sum().clamp_min(1e-8)
    return pdf / total


def cross_modal_target(tau: int, sigma: float, device: torch.device) -> torch.Tensor:
    """Audio-visual target peaks at shift 0 (Eq. 2), Psi(0, sigma, -tau, +tau; x).

    Psi is normalized to sum to 1 over the truncated integer domain so it is
    directly comparable to Gamma_VA, which is itself a softmax (sums to 1)
    over the same shift dimension (Eq. 1). This is a single, un-combined
    truncated normal, so its normalization is unambiguous.
    """
    return truncated_normal_target(tau, mean=0.0, sigma=sigma, device=device)


def intra_modal_target(tau: int, sigma: float, device: torch.device) -> torch.Tensor:
    """Intra-modal target: max(Psi(-1,...), Psi(+1,...)) (Eq. 3), literal
    reading with NO renormalization after the max().

    The paper's Eq. 3 alone does not state whether the combined max() should
    be renormalized to sum to 1. This literal (non-renormalized) reading
    yields a target whose total mass is close to 2 (exactly 2 minus the
    overlap near shift 0), which Gamma_VV/Gamma_AA (softmax outputs, always
    sum to 1) can never exactly match -- an irreducible MSE floor results.

    This is NOT what the authors' reference implementation does (see
    intra_modal_target_renormalized) -- kept here only for reference/
    comparison purposes. Do not use this as the default; see
    PretrainModel's intra_target_renormalize flag, which is True by default.
    """
    t_neg = truncated_normal_target(tau, mean=-1.0, sigma=sigma, device=device)
    t_pos = truncated_normal_target(tau, mean=1.0, sigma=sigma, device=device)
    t_intra = torch.maximum(t_neg, t_pos)
    return t_intra


def intra_modal_target_renormalized(tau: int, sigma: float, device: torch.device) -> torch.Tensor:
    """Same as intra_modal_target, but re-normalized to sum to 1 -- this is
    the authors' reference behavior, not merely an alternative reading.

    Confirmed directly against the authors' reference implementation
    (model/pretrain_model.py::sync_kl_loss, github.com/AshutoshAnshul/
    ics-av-deepfake): after computing
    gaussian_target = torch.maximum(gaussian_targets(..., center-1, ...),
                                     gaussian_targets(..., center+1, ...)),
    the reference unconditionally divides by gaussian_target.sum() before
    using it as the MSE target. There is no non-renormalized code path in
    the reference -- this is not an optional/ambiguous choice on their end.
    This is therefore the DEFAULT used by PretrainModel
    (intra_target_renormalize=True), matching the reference exactly.
    """
    t_intra = intra_modal_target(tau, sigma, device)
    return t_intra / t_intra.sum().clamp_min(1e-8)


def sync_mse_loss(scores: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    MSE sync loss averaged over frames and shifts.

    scores: (B, Tv, 2*tau+1) after softmax on shift dim
    target: (2*tau+1,)
    """
    target = target.view(1, 1, -1).expand_as(scores)
    return torch.mean((scores - target) ** 2)
