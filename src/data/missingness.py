"""Missingness-mechanism mask generators.

All functions return a boolean mask of shape (n_models, n_items) where True
means the entry is *observed*.  The target marginal observation density is ρ.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


def mcar_mask(
    n_models: int,
    n_items: int,
    density: float,
    seed: int = 0,
) -> np.ndarray:
    """Missing Completely At Random (uniform Bernoulli).

    Parameters
    ----------
    n_models, n_items : int
        Matrix dimensions.
    density : float
        Target observation density ρ ∈ (0, 1].
    seed : int
        Random seed.

    Returns
    -------
    np.ndarray of bool, shape (n_models, n_items)
    """
    rng = np.random.RandomState(seed)
    mask = rng.rand(n_models, n_items) < density
    logger.info("MCAR mask: actual density=%.4f (target %.4f)", mask.mean(), density)
    return mask


def mar_topic_mask(
    n_models: int,
    n_items: int,
    density: float,
    topics: np.ndarray,
    seed: int = 0,
) -> np.ndarray:
    """Missing At Random — observation probability depends on item topic.

    Per-topic densities are drawn from a Dirichlet and then rescaled so that
    the overall marginal density equals ρ.

    Parameters
    ----------
    n_models, n_items : int
        Matrix dimensions.
    density : float
        Target marginal observation density.
    topics : np.ndarray, shape (n_items,)
        Integer topic labels.
    seed : int
        Random seed.

    Returns
    -------
    np.ndarray of bool, shape (n_models, n_items)
    """
    rng = np.random.RandomState(seed)
    unique_topics = np.unique(topics)
    n_topics = len(unique_topics)

    raw = rng.dirichlet(np.ones(n_topics))
    raw = np.clip(raw, 0.02, None)

    topic_counts = np.array([(topics == t).sum() for t in unique_topics])
    topic_weights = topic_counts / topic_counts.sum()

    # Rescale so weighted average = density
    current_avg = (raw * topic_weights).sum()
    per_topic_density = np.clip(raw * (density / current_avg), 0.01, 0.99)

    mask = np.zeros((n_models, n_items), dtype=bool)
    for idx, t in enumerate(unique_topics):
        cols = np.where(topics == t)[0]
        mask[:, cols] = rng.rand(n_models, len(cols)) < per_topic_density[idx]

    logger.info(
        "MAR-topic mask: actual density=%.4f (target %.4f), "
        "per-topic densities=%s",
        mask.mean(),
        density,
        np.round(per_topic_density, 3),
    )
    return mask


def mnar_ability_mask(
    n_models: int,
    n_items: int,
    density: float,
    theta: np.ndarray,
    b: np.ndarray,
    seed: int = 0,
) -> np.ndarray:
    """Missing Not At Random — selective reporting bias.

    P(observed | θ, b) is higher when the model is likely to answer correctly,
    mimicking selective reporting.  The probabilities are calibrated so the
    marginal density ≈ ρ.

    Parameters
    ----------
    n_models, n_items : int
        Matrix dimensions.
    density : float
        Target marginal observation density.
    theta : np.ndarray, shape (n_models,) or (n_models, d)
        Model abilities (ground truth or proxy).
    b : np.ndarray, shape (n_items,)
        Item difficulties.
    seed : int
        Random seed.

    Returns
    -------
    np.ndarray of bool, shape (n_models, n_items)
    """
    rng = np.random.RandomState(seed)

    if theta.ndim == 1:
        theta_1d = theta
    else:
        theta_1d = theta.mean(axis=1)

    # Higher ability relative to difficulty → more likely observed
    logit = theta_1d[:, np.newaxis] - b[np.newaxis, :]

    raw_prob = _sigmoid(logit)

    # Bisection to find offset that yields marginal density ≈ ρ
    lo, hi = -20.0, 20.0
    for _ in range(60):
        mid = (lo + hi) / 2.0
        adj = _sigmoid(logit + mid)
        if adj.mean() < density:
            lo = mid
        else:
            hi = mid
    obs_prob = _sigmoid(logit + (lo + hi) / 2.0)
    obs_prob = np.clip(obs_prob, 0.01, 0.99)

    mask = rng.rand(n_models, n_items) < obs_prob

    logger.info(
        "MNAR-ability mask: actual density=%.4f (target %.4f)",
        mask.mean(),
        density,
    )
    return mask


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))
