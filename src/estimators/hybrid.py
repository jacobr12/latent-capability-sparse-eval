"""Hybrid estimator: 2PL likelihood + nuclear-norm penalty on residuals."""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import expit

from .base import Estimator
from ._torch_utils import to_numpy, to_torch

logger = logging.getLogger(__name__)


class Hybrid(Estimator):
    """2PL IRT + λ · nuclear-norm penalty on the residual matrix.

    The objective is::

        L = BCE(σ(a(θ−b)), y)  +  λ · ||R − σ(a(θ−b))||_*

    where ||·||_* is the nuclear norm (sum of singular values).
    λ is tuned on validation data if a val_mask is provided.

    Parameters
    ----------
    lambdas : list[float]
        Candidate regularisation strengths.
    """

    def __init__(
        self,
        lambdas: Optional[list[float]] = None,
        **kwargs,
    ) -> None:
        super().__init__(latent_dim=1, **kwargs)
        self.lambdas = lambdas or [0.001, 0.01, 0.1]
        self._best_lambda: float = 0.01

    def fit(
        self,
        R: np.ndarray,
        mask: np.ndarray,
        val_mask: Optional[np.ndarray] = None,
    ) -> "Hybrid":
        self._check_inputs(R, mask)
        self._set_seed()

        if val_mask is not None:
            train_mask = mask & ~val_mask
        else:
            train_mask = mask
            val_mask = None

        best_val = float("inf")
        best_state = None

        for lam in self.lambdas:
            state = self._fit_one(R, train_mask, lam)
            if val_mask is not None and val_mask.sum() > 0:
                theta, a, b = state
                logit = a[None, :] * (theta[:, None] - b[None, :])
                pred = expit(logit)
                val_bce = -np.mean(
                    R[val_mask] * np.log(pred[val_mask] + 1e-8)
                    + (1 - R[val_mask]) * np.log(1 - pred[val_mask] + 1e-8)
                )
                logger.info("Hybrid λ=%.4f  val_BCE=%.6f", lam, val_bce)
                if val_bce < best_val:
                    best_val = val_bce
                    best_state = state
                    self._best_lambda = lam
            else:
                best_state = state
                self._best_lambda = lam
                break

        self._theta, self._a, self._b = best_state
        return self

    def _fit_one(
        self, R: np.ndarray, mask: np.ndarray, lam: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_models, n_items = R.shape
        device = torch.device("cpu")

        R_t = to_torch(R).to(device)
        mask_t = to_torch(mask, dtype=torch.float32).bool().to(device)

        theta = torch.randn(n_models, device=device).requires_grad_(True)
        log_a = torch.zeros(n_items, device=device).requires_grad_(True)
        b = torch.zeros(n_items, device=device).requires_grad_(True)

        optimizer = torch.optim.Adam(
            [theta, log_a, b], lr=self.lr, weight_decay=0.0,
        )

        prev_loss = float("inf")
        for epoch in range(self.max_iter):
            optimizer.zero_grad()
            a = torch.exp(log_a)
            logit = a[None, :] * (theta[:, None] - b[None, :])
            pred = torch.sigmoid(logit)

            bce = F.binary_cross_entropy_with_logits(
                logit[mask_t], R_t[mask_t], reduction="mean",
            )

            residual = (R_t - pred) * mask_t.float()
            nuc_norm = torch.linalg.svdvals(residual).sum()
            nuc_penalty = lam * nuc_norm / mask_t.sum().float()

            reg = self.weight_decay * (theta ** 2).mean()
            total = bce + nuc_penalty + reg
            total.backward()
            optimizer.step()

            if epoch % 200 == 0:
                logger.debug(
                    "Hybrid(λ=%.3f) epoch %d  bce=%.6f nuc=%.6f",
                    lam, epoch, bce.item(), nuc_penalty.item(),
                )

            if abs(prev_loss - total.item()) < self.tol:
                logger.info("Hybrid(λ=%.3f) converged at epoch %d", lam, epoch)
                break
            prev_loss = total.item()
        else:
            logger.warning(
                "Hybrid(λ=%.3f) did not converge within %d iterations",
                lam, self.max_iter,
            )

        return (
            to_numpy(theta),
            to_numpy(torch.exp(log_a)),
            to_numpy(b),
        )

    def predict_proba(self) -> np.ndarray:
        logit = self._a[None, :] * (self._theta[:, None] - self._b[None, :])
        return expit(logit)

    def fisher_information(self) -> np.ndarray:
        p = self.predict_proba()
        return (self._a[None, :] ** 2) * p * (1 - p)
