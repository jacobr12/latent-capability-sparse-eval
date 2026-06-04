"""2-Parameter Logistic IRT estimator."""

from __future__ import annotations

import logging

import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import expit

from .base import Estimator
from ._torch_utils import to_numpy, to_torch

logger = logging.getLogger(__name__)


class IRT2PL(Estimator):
    """2PL IRT model: P(y=1) = σ(a · (θ − b)).

    Joint MLE with Adam; weight decay on θ fixes the scale.
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(latent_dim=1, **kwargs)

    def fit(self, R: np.ndarray, mask: np.ndarray) -> "IRT2PL":
        self._check_inputs(R, mask)
        self._set_seed()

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
            loss = F.binary_cross_entropy_with_logits(
                logit[mask_t], R_t[mask_t], reduction="mean",
            )
            reg = self.weight_decay * (theta ** 2).mean()
            total = loss + reg
            total.backward()
            optimizer.step()

            if epoch % 200 == 0:
                logger.debug("2PL epoch %d  loss=%.6f", epoch, loss.item())

            if abs(prev_loss - loss.item()) < self.tol:
                logger.info("2PL converged at epoch %d", epoch)
                break
            prev_loss = loss.item()
        else:
            logger.warning("2PL did not converge within %d iterations", self.max_iter)

        self._theta = to_numpy(theta)
        self._a = to_numpy(torch.exp(log_a))
        self._b = to_numpy(b)
        return self

    def predict_proba(self) -> np.ndarray:
        logit = self._a[None, :] * (self._theta[:, None] - self._b[None, :])
        return expit(logit)

    def fisher_information(self) -> np.ndarray:
        p = self.predict_proba()
        return (self._a[None, :] ** 2) * p * (1 - p)
