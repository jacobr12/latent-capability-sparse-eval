"""Train / validation / test splits over masked response matrices."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class MaskedSplit:
    """Boolean masks for train, validation, and test sets.

    All masks are over the *observed* entries only: train ∪ val ∪ test
    equals the original observation mask, and the three are disjoint.
    """

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def split_observed(
    mask: np.ndarray,
    val_frac: float = 0.1,
    test_frac: float = 0.1,
    seed: int = 0,
) -> MaskedSplit:
    """Split observed entries into train / val / test.

    Parameters
    ----------
    mask : np.ndarray of bool, shape (n_models, n_items)
        True where the entry is observed.
    val_frac : float
        Fraction of observed entries held out for validation.
    test_frac : float
        Fraction of observed entries held out for testing.
    seed : int
        Random seed.

    Returns
    -------
    MaskedSplit
    """
    rng = np.random.RandomState(seed)
    obs_idx = np.argwhere(mask)
    n_obs = len(obs_idx)

    perm = rng.permutation(n_obs)
    n_test = int(n_obs * test_frac)
    n_val = int(n_obs * val_frac)

    test_idx = obs_idx[perm[:n_test]]
    val_idx = obs_idx[perm[n_test : n_test + n_val]]
    train_idx = obs_idx[perm[n_test + n_val :]]

    train_mask = np.zeros_like(mask, dtype=bool)
    val_mask = np.zeros_like(mask, dtype=bool)
    test_mask = np.zeros_like(mask, dtype=bool)

    train_mask[train_idx[:, 0], train_idx[:, 1]] = True
    val_mask[val_idx[:, 0], val_idx[:, 1]] = True
    test_mask[test_idx[:, 0], test_idx[:, 1]] = True

    logger.info(
        "Split: train=%d, val=%d, test=%d (total observed=%d)",
        train_mask.sum(),
        val_mask.sum(),
        test_mask.sum(),
        n_obs,
    )
    return MaskedSplit(train=train_mask, val=val_mask, test=test_mask)
