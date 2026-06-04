"""Fisher-information-based acquisition policy for active evaluation."""

from __future__ import annotations

import logging

import numpy as np

from ..estimators.base import Estimator

logger = logging.getLogger(__name__)


def fisher_acquire(
    estimator: Estimator,
    mask: np.ndarray,
    budget: int,
) -> np.ndarray:
    """Select entries with highest expected Fisher information.

    The estimator must have been fit already and must implement
    ``fisher_information()``.

    Parameters
    ----------
    estimator : Estimator
        A fitted estimator that exposes Fisher information.
    mask : np.ndarray of bool
        Current observation mask.
    budget : int
        Number of new entries to acquire.

    Returns
    -------
    np.ndarray of bool
        Updated mask.
    """
    fisher = estimator.fisher_information()
    if fisher is None:
        raise ValueError(
            f"{estimator.__class__.__name__} does not support Fisher information."
        )

    # Zero out already-observed entries
    fisher_unobs = fisher.copy()
    fisher_unobs[mask] = -np.inf

    flat = fisher_unobs.ravel()
    n_select = min(budget, (~mask).sum())
    top_idx = np.argpartition(flat, -n_select)[-n_select:]

    new_mask = mask.copy()
    rows, cols = np.unravel_index(top_idx, mask.shape)
    new_mask[rows, cols] = True

    logger.info(
        "Fisher acquisition: added %d entries (mean Fisher=%.4f)",
        n_select,
        fisher[rows, cols].mean(),
    )
    return new_mask
