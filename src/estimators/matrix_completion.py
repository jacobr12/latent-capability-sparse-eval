"""Matrix-completion estimators: soft-impute and OptSpace-style alternating minimisation."""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
from sklearn.utils.extmath import randomized_svd

from .base import Estimator

logger = logging.getLogger(__name__)


class SoftImpute(Estimator):
    """Nuclear-norm regularised matrix completion via iterative soft-thresholding.

    CV over rank ∈ {5, 10, 20} when a validation mask is provided during fit.

    Parameters
    ----------
    ranks : list[int]
        Candidate ranks for cross-validation.
    lam : float or None
        Regularisation strength.  If None, chosen by CV.
    max_iter : int
        Maximum iterations for the imputation loop.
    """

    def __init__(
        self,
        ranks: Optional[list[int]] = None,
        lam: Optional[float] = None,
        max_iter: int = 200,
        tol: float = 1e-5,
        seed: int = 0,
        **kwargs,
    ) -> None:
        super().__init__(latent_dim=1, lr=0.0, max_iter=max_iter, tol=tol, seed=seed)
        self.ranks = ranks or [5, 10, 20]
        self.lam = lam
        self._Z: Optional[np.ndarray] = None

    def fit(
        self,
        R: np.ndarray,
        mask: np.ndarray,
        val_mask: Optional[np.ndarray] = None,
    ) -> "SoftImpute":
        self._check_inputs(R, mask)
        self._set_seed()

        if val_mask is not None:
            train_mask = mask & ~val_mask
        else:
            train_mask = mask

        best_rank = self.ranks[0]
        best_err = float("inf")

        for rank in self.ranks:
            Z = self._soft_impute_core(R, train_mask, rank)
            if val_mask is not None and val_mask.sum() > 0:
                pred = np.clip(Z[val_mask], 0, 1)
                err = np.mean((R[val_mask] - pred) ** 2)
                logger.info("SoftImpute rank=%d  val_MSE=%.6f", rank, err)
                if err < best_err:
                    best_err = err
                    best_rank = rank
            else:
                best_rank = rank
                break

        self._Z = self._soft_impute_core(R, mask, best_rank)
        logger.info("SoftImpute selected rank=%d", best_rank)

        # Extract pseudo-IRT parameters via SVD of completed matrix
        self._extract_params(best_rank)
        return self

    def _soft_impute_core(
        self, R: np.ndarray, mask: np.ndarray, rank: int
    ) -> np.ndarray:
        n, m = R.shape
        Z = np.zeros((n, m), dtype=np.float64)
        lam = self.lam if self.lam is not None else 0.1

        for it in range(self.max_iter):
            Z_old = Z.copy()
            # Fill observed entries
            Z[mask] = R[mask]
            # SVD truncation (soft-thresholding of singular values)
            U, s, Vt = randomized_svd(Z, n_components=min(rank, min(n, m) - 1), random_state=self.seed)
            s_thresh = np.maximum(s - lam, 0)
            Z = U * s_thresh[None, :] @ Vt

            change = np.linalg.norm(Z - Z_old) / (np.linalg.norm(Z_old) + 1e-10)
            if change < self.tol:
                logger.debug("SoftImpute converged at iteration %d", it)
                break

        return Z

    def _extract_params(self, rank: int) -> None:
        """Extract pseudo-IRT parameters from the completed matrix."""
        Z = self._Z
        n, m = Z.shape
        U, s, Vt = randomized_svd(Z, n_components=min(rank, min(n, m) - 1), random_state=self.seed)
        # theta ∝ first left singular vector, b ∝ column means
        self._theta = U[:, 0] * s[0]
        self._b = -Z.mean(axis=0)
        self._a = np.ones(m, dtype=np.float32)

    def predict_proba(self) -> np.ndarray:
        return np.clip(self._Z, 0.0, 1.0)


class AltMin(Estimator):
    """OptSpace-style alternating minimisation for matrix completion.

    Factorises the observed matrix as U @ V.T and alternates least-squares
    updates over U and V.

    Parameters
    ----------
    rank : int
        Target rank.
    """

    def __init__(self, rank: int = 10, max_iter: int = 200, tol: float = 1e-5, seed: int = 0, **kwargs) -> None:
        super().__init__(latent_dim=1, lr=0.0, max_iter=max_iter, tol=tol, seed=seed)
        self.rank = rank
        self._Z: Optional[np.ndarray] = None

    def fit(self, R: np.ndarray, mask: np.ndarray) -> "AltMin":
        self._check_inputs(R, mask)
        self._set_seed()

        n, m = R.shape
        rng = np.random.RandomState(self.seed)
        k = self.rank

        U = rng.randn(n, k) * 0.01
        V = rng.randn(m, k) * 0.01

        for it in range(self.max_iter):
            # Fix V, solve for U row-by-row
            for i in range(n):
                obs_j = np.where(mask[i])[0]
                if len(obs_j) == 0:
                    continue
                V_obs = V[obs_j]
                r_obs = R[i, obs_j]
                # Ridge regression
                A = V_obs.T @ V_obs + 1e-4 * np.eye(k)
                U[i] = np.linalg.solve(A, V_obs.T @ r_obs)

            # Fix U, solve for V column-by-column
            for j in range(m):
                obs_i = np.where(mask[:, j])[0]
                if len(obs_i) == 0:
                    continue
                U_obs = U[obs_i]
                r_obs = R[obs_i, j]
                A = U_obs.T @ U_obs + 1e-4 * np.eye(k)
                V[j] = np.linalg.solve(A, U_obs.T @ r_obs)

            Z = U @ V.T
            train_err = np.sqrt(np.mean((Z[mask] - R[mask]) ** 2))
            if it % 20 == 0:
                logger.debug("AltMin iter %d  train_RMSE=%.6f", it, train_err)
            if train_err < self.tol:
                break

        self._Z = Z
        self._theta = U[:, 0]
        self._b = -Z.mean(axis=0)
        self._a = np.ones(m, dtype=np.float32)
        return self

    def predict_proba(self) -> np.ndarray:
        return np.clip(self._Z, 0.0, 1.0)
