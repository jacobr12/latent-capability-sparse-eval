"""Ranking stability metrics with bootstrap confidence intervals."""

from __future__ import annotations

import logging

import numpy as np
from scipy.stats import kendalltau, spearmanr

logger = logging.getLogger(__name__)


def kendall_tau(
    theta_true: np.ndarray, theta_est: np.ndarray
) -> float:
    """Kendall's τ between true and estimated ability rankings.

    For multidimensional θ̂, projects onto the top right singular vector
    of θ_true to obtain a scalar ranking, so the comparison is against
    the direction of maximum variance in the ground truth.
    """
    t = _to_1d(theta_true)
    e = _to_1d_aligned(theta_est, theta_true)
    tau, _ = kendalltau(t, e)
    return float(tau)


def spearman_rho(
    theta_true: np.ndarray, theta_est: np.ndarray
) -> float:
    """Spearman's ρ between true and estimated ability rankings."""
    t = _to_1d(theta_true)
    e = _to_1d_aligned(theta_est, theta_true)
    rho, _ = spearmanr(t, e)
    return float(rho)


def bootstrap_kendall_ci(
    theta_true: np.ndarray,
    theta_est: np.ndarray,
    n_resamples: int = 200,
    ci: float = 0.95,
    seed: int = 0,
) -> dict:
    """Bootstrap confidence interval for Kendall's τ.

    Parameters
    ----------
    theta_true, theta_est : np.ndarray
        Ability estimates to compare.
    n_resamples : int
        Number of bootstrap resamples.
    ci : float
        Confidence level.
    seed : int
        Random seed.

    Returns
    -------
    dict with keys 'tau', 'ci_lower', 'ci_upper', 'bootstrap_taus'.
    """
    rng = np.random.RandomState(seed)
    t = _to_1d(theta_true)
    e = _to_1d_aligned(theta_est, theta_true)
    n = len(t)

    taus = np.empty(n_resamples)
    for b in range(n_resamples):
        idx = rng.choice(n, size=n, replace=True)
        tau_b, _ = kendalltau(t[idx], e[idx])
        taus[b] = tau_b

    alpha = (1 - ci) / 2
    lo = np.nanpercentile(taus, 100 * alpha)
    hi = np.nanpercentile(taus, 100 * (1 - alpha))
    point = kendall_tau(theta_true, theta_est)

    logger.info(
        "Bootstrap Kendall τ = %.4f [%.4f, %.4f] (%d resamples)",
        point, lo, hi, n_resamples,
    )
    return {
        "tau": point,
        "ci_lower": float(lo),
        "ci_upper": float(hi),
        "bootstrap_taus": taus,
    }


def _to_1d(x: np.ndarray) -> np.ndarray:
    """Reduce to 1D: identity for vectors, PCA-1 for matrices."""
    if x.ndim == 1:
        return x
    # Top principal component
    x_centered = x - x.mean(axis=0)
    _, _, vt = np.linalg.svd(x_centered, full_matrices=False)
    return x_centered @ vt[0]


def _to_1d_aligned(
    theta_est: np.ndarray, theta_true: np.ndarray
) -> np.ndarray:
    """Project multidimensional θ̂ onto a scalar aligned with θ_true.

    If θ_true is multidimensional and same width as θ̂, projects θ̂ onto
    the top right singular vector of θ_true.  If dimensions differ (e.g.
    MIRT d=3 vs lowrank d=5), falls back to PCA-1 of θ̂ itself.
    If θ_true is 1-D, also falls back to PCA-1 of θ̂.
    """
    if theta_est.ndim == 1:
        return theta_est

    if (
        theta_true.ndim >= 2
        and theta_true.shape[1] > 1
        and theta_true.shape[1] == theta_est.shape[1]
    ):
        true_centered = theta_true - theta_true.mean(axis=0)
        _, _, vt = np.linalg.svd(true_centered, full_matrices=False)
        return theta_est @ vt[0]

    # Dimension mismatch or θ_true is 1-D — use PCA-1 of θ̂ itself
    return _to_1d(theta_est)
