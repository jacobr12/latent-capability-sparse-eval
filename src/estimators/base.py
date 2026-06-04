"""Abstract base class for all estimators."""

from __future__ import annotations

import abc
import logging
from typing import Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)


class Estimator(abc.ABC):
    """Estimator interface for latent-capability models.

    All estimators operate on a binary response matrix R (n_models × n_items)
    and a boolean observation mask of the same shape.

    Parameters
    ----------
    latent_dim : int
        Dimensionality of the latent ability space.
    lr : float
        Learning rate for gradient-based optimisation.
    max_iter : int
        Maximum number of optimisation iterations.
    tol : float
        Convergence tolerance on loss change.
    weight_decay : float
        L2 regularisation on theta to fix scale.
    seed : int
        Random seed for reproducibility.
    """

    def __init__(
        self,
        latent_dim: int = 1,
        lr: float = 0.05,
        max_iter: int = 2000,
        tol: float = 1e-6,
        weight_decay: float = 1e-3,
        seed: int = 0,
    ) -> None:
        self.latent_dim = latent_dim
        self.lr = lr
        self.max_iter = max_iter
        self.tol = tol
        self.weight_decay = weight_decay
        self.seed = seed

        self._theta: Optional[np.ndarray] = None
        self._a: Optional[np.ndarray] = None
        self._b: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @abc.abstractmethod
    def fit(self, R: np.ndarray, mask: np.ndarray) -> "Estimator":
        """Fit the model on observed entries.

        Parameters
        ----------
        R : np.ndarray, shape (n_models, n_items)
            Binary response matrix (values under ~mask are ignored).
        mask : np.ndarray, shape (n_models, n_items)
            Boolean mask — True where the entry is observed.

        Returns
        -------
        self
        """

    @abc.abstractmethod
    def predict_proba(self) -> np.ndarray:
        """Return predicted P(correct) for every (model, item) pair.

        Returns
        -------
        np.ndarray, shape (n_models, n_items)
            Probabilities in [0, 1].
        """

    def fisher_information(self) -> Optional[np.ndarray]:
        """Per-entry Fisher information (diagonal), if available.

        Returns
        -------
        np.ndarray or None
            Shape (n_models, n_items).  None when not implemented.
        """
        return None

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def theta(self) -> np.ndarray:
        """Estimated ability parameters, shape (n_models,) or (n_models, d)."""
        if self._theta is None:
            raise RuntimeError("Model has not been fit yet.")
        return self._theta

    @property
    def a(self) -> np.ndarray:
        """Estimated discrimination parameters, shape (n_items,) or (n_items, d)."""
        if self._a is None:
            raise RuntimeError("Model has not been fit yet.")
        return self._a

    @property
    def b(self) -> np.ndarray:
        """Estimated difficulty parameters, shape (n_items,)."""
        if self._b is None:
            raise RuntimeError("Model has not been fit yet.")
        return self._b

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _set_seed(self) -> None:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

    def _check_inputs(self, R: np.ndarray, mask: np.ndarray) -> None:
        if R.shape != mask.shape:
            raise ValueError(
                f"R shape {R.shape} != mask shape {mask.shape}"
            )
        if mask.sum() == 0:
            raise ValueError("Mask has no observed entries.")
        if np.any(np.isnan(R[mask])):
            raise ValueError("NaN found in observed entries of R.")

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(latent_dim={self.latent_dim}, "
            f"lr={self.lr}, max_iter={self.max_iter})"
        )
