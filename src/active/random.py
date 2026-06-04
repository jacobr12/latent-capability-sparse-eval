"""Random acquisition policy for active evaluation."""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


def random_acquire(
    mask: np.ndarray,
    budget: int,
    seed: int = 0,
) -> np.ndarray:
    """Select entries uniformly at random from unobserved cells.

    Parameters
    ----------
    mask : np.ndarray of bool, shape (n_models, n_items)
        Current observation mask (True = already observed).
    budget : int
        Number of new entries to observe.
    seed : int
        Random seed.

    Returns
    -------
    np.ndarray of bool
        Updated mask with `budget` additional True entries.
    """
    rng = np.random.RandomState(seed)
    unobs = np.argwhere(~mask)
    if len(unobs) == 0:
        logger.warning("No unobserved entries remain.")
        return mask.copy()

    n_select = min(budget, len(unobs))
    chosen = rng.choice(len(unobs), size=n_select, replace=False)
    new_mask = mask.copy()
    for idx in chosen:
        i, j = unobs[idx]
        new_mask[i, j] = True

    logger.info("Random acquisition: added %d entries", n_select)
    return new_mask
