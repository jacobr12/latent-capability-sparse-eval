"""Multidimensional IRT (M2PL) estimator with varimax rotation."""

from __future__ import annotations

import logging

import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import expit

from .base import Estimator
from ._torch_utils import to_numpy, to_torch

logger = logging.getLogger(__name__)


class MIRT(Estimator):
    """Multidimensional 2PL: P(y=1) = σ(aᵀθ − b).

    Post-fit varimax rotation on the discrimination matrix for
    identifiability.

    Parameters
    ----------
    latent_dim : int
        Number of latent dimensions (default 3).
    """

    def __init__(self, latent_dim: int = 3, **kwargs) -> None:
        super().__init__(latent_dim=latent_dim, **kwargs)

    def fit(self, R: np.ndarray, mask: np.ndarray) -> "MIRT":
        self._check_inputs(R, mask)
        self._set_seed()

        n_models, n_items = R.shape
        d = self.latent_dim
        device = torch.device("cpu")

        R_t = to_torch(R).to(device)
        mask_t = to_torch(mask, dtype=torch.float32).bool().to(device)

        theta = torch.randn(n_models, d, device=device).requires_grad_(True)
        a_init = torch.randn(n_items, d, device=device) * 0.3
        a = a_init.detach().clone().requires_grad_(True)
        b = torch.zeros(n_items, device=device).requires_grad_(True)

        optimizer = torch.optim.Adam(
            [theta, a, b], lr=self.lr, weight_decay=0.0,
        )

        prev_loss = float("inf")
        for epoch in range(self.max_iter):
            optimizer.zero_grad()
            logit = (theta @ a.T) - b[None, :]
            loss = F.binary_cross_entropy_with_logits(
                logit[mask_t], R_t[mask_t], reduction="mean",
            )
            reg = self.weight_decay * (theta ** 2).mean()
            total = loss + reg
            total.backward()
            optimizer.step()

            if epoch % 200 == 0:
                logger.debug("MIRT epoch %d  loss=%.6f", epoch, loss.item())

            if abs(prev_loss - loss.item()) < self.tol:
                logger.info("MIRT converged at epoch %d", epoch)
                break
            prev_loss = loss.item()
        else:
            logger.warning(
                "MIRT did not converge within %d iterations", self.max_iter
            )

        a_np = to_numpy(a)
        theta_np = to_numpy(theta)

        # Varimax rotation for identifiability
        rot_a, rot_matrix = _varimax(a_np)
        rot_theta = theta_np @ rot_matrix

        self._a = rot_a
        self._theta = rot_theta
        self._b = to_numpy(b)
        return self

    def predict_proba(self) -> np.ndarray:
        logit = self._theta @ self._a.T - self._b[None, :]
        return expit(logit)

    def fisher_information(self) -> np.ndarray:
        p = self.predict_proba()
        a_norm_sq = (self._a ** 2).sum(axis=1)
        return a_norm_sq[None, :] * p * (1 - p)


def _varimax(
    A: np.ndarray, max_iter: int = 1000, tol: float = 1e-6
) -> tuple[np.ndarray, np.ndarray]:
    """Varimax rotation of a loading matrix.

    Parameters
    ----------
    A : np.ndarray, shape (n_items, d)
        Loading (discrimination) matrix.

    Returns
    -------
    rotated_A : np.ndarray, shape (n_items, d)
    rotation_matrix : np.ndarray, shape (d, d)
    """
    A = np.asarray(A, dtype=np.float64)
    p, k = A.shape
    R = np.eye(k, dtype=np.float64)
    d_old = 0.0

    for _ in range(max_iter):
        Lambda = A @ R
        u, s, vt = np.linalg.svd(
            A.T @ (Lambda ** 3 - Lambda @ np.diag((Lambda ** 2).sum(axis=0)) / p)
        )
        R = u @ vt
        d_new = s.sum()
        if abs(d_new - d_old) < tol:
            break
        d_old = d_new

    return A @ R, R
