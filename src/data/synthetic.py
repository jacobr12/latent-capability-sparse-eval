"""Synthetic response-matrix generator with known ground truth."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SyntheticData:
    """Container for a synthetic dataset.

    Attributes
    ----------
    R : np.ndarray, shape (n_models, n_items)
        Binary response matrix.
    theta : np.ndarray
        Ground-truth abilities, (n_models,) or (n_models, latent_dim).
    a : np.ndarray
        Ground-truth discriminations, (n_items,) or (n_items, latent_dim).
    b : np.ndarray, shape (n_items,)
        Ground-truth difficulties.
    topics : np.ndarray, shape (n_items,)
        Integer topic labels in {0, …, n_topics-1}.
    P : np.ndarray, shape (n_models, n_items)
        Ground-truth probability matrix.
    dgp : str
        Which data-generating process was used ('irt' or 'lowrank').
    """

    R: np.ndarray
    theta: np.ndarray
    a: np.ndarray
    b: np.ndarray
    topics: np.ndarray
    P: np.ndarray
    dgp: str = "irt"


def generate_synthetic(
    n_models: int = 100,
    n_items: int = 200,
    latent_dim: int = 1,
    n_topics: int = 5,
    seed: int = 0,
    a_log_std: float = 0.3,
    dgp: str = "irt",
) -> SyntheticData:
    """Generate a synthetic response matrix with ground-truth parameters.

    Parameters
    ----------
    n_models : int
        Number of examinee models.
    n_items : int
        Number of test items.
    latent_dim : int
        Dimensionality of latent ability space (1 for 1PL/2PL, >1 for MIRT).
        Ignored when dgp='lowrank' (always rank 5).
    n_topics : int
        Number of categorical topic labels assigned to items.
    seed : int
        Random seed.
    a_log_std : float
        Standard deviation of log-normal distribution for discriminations.
        Only used for dgp='irt'.
    dgp : str
        Data-generating process: 'irt' (default) or 'lowrank'.

    Returns
    -------
    SyntheticData
    """
    if dgp == "irt":
        return _generate_irt(n_models, n_items, latent_dim, n_topics, seed, a_log_std)
    elif dgp == "lowrank":
        return _generate_lowrank(n_models, n_items, n_topics, seed)
    else:
        raise ValueError(f"Unknown dgp: {dgp!r}. Must be 'irt' or 'lowrank'.")


def _generate_irt(
    n_models: int,
    n_items: int,
    latent_dim: int,
    n_topics: int,
    seed: int,
    a_log_std: float,
) -> SyntheticData:
    rng = np.random.RandomState(seed)

    theta = rng.randn(n_models, latent_dim)
    a = np.exp(rng.randn(n_items, latent_dim) * a_log_std)
    b = rng.randn(n_items)
    topics = rng.randint(0, n_topics, size=n_items)

    logit = theta @ a.T - b[np.newaxis, :]
    P = _sigmoid(logit)
    R = (rng.rand(n_models, n_items) < P).astype(np.float32)

    theta_out = theta.squeeze(-1) if latent_dim == 1 else theta
    a_out = a.squeeze(-1) if latent_dim == 1 else a

    logger.info(
        "Generated IRT data: %d models × %d items, latent_dim=%d, "
        "mean P(correct)=%.3f",
        n_models, n_items, latent_dim, P.mean(),
    )

    return SyntheticData(
        R=R, theta=theta_out, a=a_out, b=b, topics=topics, P=P, dgp="irt",
    )


def _generate_lowrank(
    n_models: int,
    n_items: int,
    n_topics: int,
    seed: int,
    rank: int = 5,
) -> SyntheticData:
    """Low-rank DGP: P(y=1) = σ(U V^T), no item difficulty intercept."""
    rng = np.random.RandomState(seed)

    U = rng.randn(n_models, rank)
    V = rng.randn(n_items, rank)
    topics = rng.randint(0, n_topics, size=n_items)

    logit = U @ V.T
    P = _sigmoid(logit)
    R = (rng.rand(n_models, n_items) < P).astype(np.float32)

    # Expose U as theta (multi-dim), V as a, zeros as b
    b = np.zeros(n_items)

    logger.info(
        "Generated low-rank data: %d models × %d items, rank=%d, "
        "mean P(correct)=%.3f",
        n_models, n_items, rank, P.mean(),
    )

    return SyntheticData(
        R=R, theta=U, a=V, b=b, topics=topics, P=P, dgp="lowrank",
    )


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))
