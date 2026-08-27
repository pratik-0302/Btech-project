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
    """Audio-visual target peaks at shift 0 (Eq. 2)."""
    return truncated_normal_target(tau, mean=0.0, sigma=sigma, device=device)


def intra_modal_target(tau: int, sigma: float, device: torch.device) -> torch.Tensor:
    """Intra-modal target peaks at shifts -1 and +1 (Eq. 3)."""
    t_neg = truncated_normal_target(tau, mean=-1.0, sigma=sigma, device=device)
    t_pos = truncated_normal_target(tau, mean=1.0, sigma=sigma, device=device)
    return torch.maximum(t_neg, t_pos)


def sync_mse_loss(scores: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    MSE sync loss averaged over frames and shifts.

    scores: (B, Tv, 2*tau+1) after softmax on shift dim
    target: (2*tau+1,)
    """
    target = target.view(1, 1, -1).expand_as(scores)
    return torch.mean((scores - target) ** 2)
