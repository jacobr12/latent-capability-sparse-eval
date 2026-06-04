"""Ability and item-parameter recovery metrics."""

from __future__ import annotations

import logging

import numpy as np
from scipy.linalg import orthogonal_procrustes

logger = logging.getLogger(__name__)


def _project_to_1d(theta: np.ndarray) -> np.ndarray:
    """Project multi-dim theta onto its leading principal component."""
    centered = theta - theta.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    return centered @ vt[0]


def _reconcile_dims(
    theta_true: np.ndarray, theta_est: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Ensure both arrays are 2-D with matching column counts.

    When one side is scalar (d=1) and the other is multi-dim, reduce the
    multi-dim side to its top PC so the comparison is meaningful.
    """
    if theta_true.ndim == 1:
        theta_true = theta_true[:, np.newaxis]
    if theta_est.ndim == 1:
        theta_est = theta_est[:, np.newaxis]

    d_true, d_est = theta_true.shape[1], theta_est.shape[1]

    if d_true == d_est:
        return theta_true, theta_est

    if d_true > 1 and d_est == 1:
        return _project_to_1d(theta_true)[:, np.newaxis], theta_est

    if d_est > 1 and d_true == 1:
        return theta_true, _project_to_1d(theta_est)[:, np.newaxis]

    # Both multi-dim but different sizes — truncate to min
    d = min(d_true, d_est)
    return theta_true[:, :d], theta_est[:, :d]


def _align_scalar(theta_true: np.ndarray, theta_est: np.ndarray) -> np.ndarray:
    """Sign-and-scale align a 1-D estimated ability vector to ground truth.

    Finds (alpha, beta) minimising ||alpha * theta_est + beta - theta_true||^2
    via OLS, which handles sign flips and arbitrary affine shifts from SVD
    extraction.
    """
    A = np.column_stack([theta_est, np.ones(len(theta_est))])
    params, _, _, _ = np.linalg.lstsq(A, theta_true, rcond=None)
    return params[0] * theta_est + params[1]


def ability_rmse(
    theta_true: np.ndarray,
    theta_est: np.ndarray,
    procrustes: bool = False,
) -> float:
    """RMSE between true and estimated abilities.

    Parameters
    ----------
    theta_true : np.ndarray
        Ground-truth abilities, shape (n,) or (n, d).
    theta_est : np.ndarray
        Estimated abilities, same shape or different dimensionality
        (will be reconciled via PCA projection).
    procrustes : bool
        If True, apply Procrustes alignment before computing RMSE
        (needed for MIRT where the rotation is arbitrary).

    Returns
    -------
    float
    """
    theta_true, theta_est = _reconcile_dims(theta_true, theta_est)

    if theta_true.shape[1] == 1 and theta_est.shape[1] == 1:
        theta_est = _align_scalar(
            theta_true.ravel(), theta_est.ravel()
        )[:, np.newaxis]
    elif procrustes:
        R, scale = orthogonal_procrustes(theta_est, theta_true)
        theta_est = theta_est @ R

    rmse = float(np.sqrt(np.mean((theta_true - theta_est) ** 2)))
    logger.debug("Ability RMSE = %.4f (procrustes=%s)", rmse, procrustes)
    return rmse


def ability_pearson_r(
    theta_true: np.ndarray,
    theta_est: np.ndarray,
    procrustes: bool = False,
) -> float:
    """Pearson correlation between true and estimated abilities.

    For multidimensional, computes mean correlation across dimensions
    after optional Procrustes alignment.
    """
    theta_true, theta_est = _reconcile_dims(theta_true, theta_est)

    if procrustes and theta_true.shape[1] > 1:
        R, _ = orthogonal_procrustes(theta_est, theta_true)
        theta_est = theta_est @ R

    cors = []
    for d in range(theta_true.shape[1]):
        r = np.corrcoef(theta_true[:, d], theta_est[:, d])[0, 1]
        cors.append(r)
    return float(np.mean(cors))


def item_param_rmse(
    param_true: np.ndarray, param_est: np.ndarray
) -> float:
    """RMSE between true and estimated item parameters (a or b)."""
    return float(np.sqrt(np.mean((param_true - param_est) ** 2)))
