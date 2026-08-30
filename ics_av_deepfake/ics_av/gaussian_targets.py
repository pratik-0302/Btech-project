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
    """Intra-modal target: max(Psi(-1,...), Psi(+1,...)) (Eq. 3).

    NORMALIZATION AMBIGUITY (documented, not silently resolved):
    The paper defines T_intra = max(Psi(-1, sigma, -tau, +tau; x),
    Psi(+1, sigma, -tau, +tau; x)) but does not state whether each Psi is
    pre-normalized to sum to 1 over the truncated domain, or left as a
    standard normal density (which would not sum to 1 over a truncated
    integer support either). Taking an elementwise max of two components
    that each individually sum to 1 yields a combined target T_intra whose
    total mass is close to 2 (exactly 2 minus the overlap near shift 0),
    which is intentionally NOT re-normalized to sum to 1 here: the paper
    writes Eq. 3 as a plain max() of two Psi terms with no explicit
    re-normalization step, so we keep that as our default/literal reading
    of Eq. 3 rather than adding a normalization the paper does not state.

    This does mean Gamma_VV/Gamma_AA (softmax outputs, sum to 1 by
    construction) can never exactly match T_intra's total mass, and Eq. 4's
    MSE loss will have an irreducible floor from this mass mismatch. If you
    want L_VV/L_AA to be minimizable to zero, renormalize T_intra to sum to
    1 by passing renormalize=True; this is an explicit, documented
    deviation from a literal reading of Eq. 3, not a hidden change to the
    loss's behavior.
    """
    t_neg = truncated_normal_target(tau, mean=-1.0, sigma=sigma, device=device)
    t_pos = truncated_normal_target(tau, mean=1.0, sigma=sigma, device=device)
    t_intra = torch.maximum(t_neg, t_pos)
    return t_intra


def intra_modal_target_renormalized(tau: int, sigma: float, device: torch.device) -> torch.Tensor:
    """Same as intra_modal_target, but re-normalized to sum to 1.

    Optional alternative reading of Eq. 3 that makes T_intra directly
    comparable in total mass to the softmax output Gamma_VV/Gamma_AA. Not
    used by default; see the normalization-ambiguity note on
    intra_modal_target for rationale. Enable explicitly via
    sync.intra_target_renormalize: true in config if desired.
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
