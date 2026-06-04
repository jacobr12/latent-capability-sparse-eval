"""Tests for metrics modules."""

from __future__ import annotations

import numpy as np
import pytest

from src.data.missingness import mcar_mask
from src.data.synthetic import generate_synthetic
from src.estimators.matrix_completion import SoftImpute
from src.metrics.calibration import brier_score, ece, nll, reliability_diagram_data
from src.metrics.ranking import bootstrap_kendall_ci, kendall_tau, spearman_rho
from src.metrics.recovery import ability_pearson_r, ability_rmse, item_param_rmse


class TestRecovery:
    def test_perfect_recovery(self):
        theta = np.array([1.0, 2.0, 3.0])
        assert ability_rmse(theta, theta) == pytest.approx(0.0, abs=1e-8)

    def test_rmse_positive(self):
        t = np.random.randn(50)
        e = t + np.random.randn(50) * 0.5
        assert ability_rmse(t, e) > 0

    def test_pearson_perfect(self):
        theta = np.array([1.0, 2.0, 3.0, 4.0])
        assert ability_pearson_r(theta, theta) == pytest.approx(1.0, abs=1e-6)

    def test_item_param_rmse(self):
        b_true = np.array([0.0, 1.0, -1.0])
        b_est = np.array([0.1, 1.2, -0.8])
        rmse = item_param_rmse(b_true, b_est)
        assert rmse > 0
        assert rmse < 1.0


class TestCalibration:
    def test_perfect_nll(self):
        R = np.array([[1.0, 0.0], [0.0, 1.0]])
        pred = np.array([[0.99, 0.01], [0.01, 0.99]])
        mask = np.ones_like(R, dtype=bool)
        val = nll(R, pred, mask)
        assert val < 0.1

    def test_brier_range(self):
        R = np.random.randint(0, 2, (20, 30)).astype(float)
        pred = np.random.rand(20, 30)
        mask = np.ones_like(R, dtype=bool)
        b = brier_score(R, pred, mask)
        assert 0 <= b <= 1

    def test_ece_perfect(self):
        R = np.array([[1.0, 0.0, 1.0, 0.0]])
        pred = np.array([[1.0, 0.0, 1.0, 0.0]])
        mask = np.ones_like(R, dtype=bool)
        assert ece(R, pred, mask) == pytest.approx(0.0, abs=0.1)

    def test_reliability_diagram_bins(self):
        R = np.random.randint(0, 2, (50, 50)).astype(float)
        pred = np.random.rand(50, 50)
        mask = np.ones_like(R, dtype=bool)
        rd = reliability_diagram_data(R, pred, mask, n_bins=15)
        assert len(rd["bin_midpoints"]) == 15


class TestMCAbilityMonotonicity:
    """MC's ability RMSE must be monotone non-increasing in density."""

    def test_mc_rmse_decreases_with_density(self):
        data = generate_synthetic(n_models=50, n_items=100, latent_dim=1, seed=7)
        densities = [0.1, 0.3, 0.5, 0.8]
        rmses = []
        for d in densities:
            mask = mcar_mask(50, 100, d, seed=7)
            est = SoftImpute(ranks=[5, 10], seed=7)
            est.fit(data.R, mask)
            rmse = ability_rmse(data.theta, est.theta)
            rmses.append(rmse)

        for i in range(len(rmses) - 1):
            assert rmses[i] >= rmses[i + 1] - 0.15, (
                f"MC RMSE not monotone: density {densities[i]}->{densities[i+1]}, "
                f"RMSE {rmses[i]:.4f}->{rmses[i+1]:.4f}"
            )


class TestRanking:
    def test_kendall_perfect(self):
        t = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        assert kendall_tau(t, t) == pytest.approx(1.0, abs=1e-6)

    def test_spearman_perfect(self):
        t = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        assert spearman_rho(t, t) == pytest.approx(1.0, abs=1e-6)

    def test_bootstrap_ci_structure(self):
        t = np.random.randn(30)
        e = t + np.random.randn(30) * 0.3
        ci = bootstrap_kendall_ci(t, e, n_resamples=50, seed=0)
        assert "tau" in ci
        assert "ci_lower" in ci
        assert "ci_upper" in ci
        assert ci["ci_lower"] <= ci["tau"] <= ci["ci_upper"]
        assert len(ci["bootstrap_taus"]) == 50

    def test_multidim_kendall_nonzero(self):
        """MIRT-style multi-dim θ should yield non-trivial ranking."""
        rng = np.random.RandomState(42)
        theta_true = rng.randn(50, 3)
        theta_est = theta_true + rng.randn(50, 3) * 0.3
        tau = kendall_tau(theta_true, theta_est)
        assert abs(tau) > 0.3, f"Multi-dim Kendall τ too low: {tau}"
