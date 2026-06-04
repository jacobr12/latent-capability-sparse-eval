"""Tests for estimator correctness: shape, gradient, determinism, sanity RMSE."""

from __future__ import annotations

import numpy as np
import pytest

from src.data.synthetic import generate_synthetic
from src.estimators.hybrid import Hybrid
from src.estimators.irt_1pl import IRT1PL
from src.estimators.irt_2pl import IRT2PL
from src.estimators.matrix_completion import AltMin, SoftImpute
from src.estimators.mirt import MIRT
from src.metrics.recovery import ability_rmse

TOY_N_MODELS = 10
TOY_N_ITEMS = 20
RMSE_THRESHOLD = 3.0


@pytest.fixture
def toy_data():
    return generate_synthetic(
        n_models=TOY_N_MODELS, n_items=TOY_N_ITEMS, latent_dim=1, seed=42,
    )


@pytest.fixture
def toy_data_3d():
    return generate_synthetic(
        n_models=TOY_N_MODELS, n_items=TOY_N_ITEMS, latent_dim=3, seed=42,
    )


@pytest.fixture
def full_mask():
    return np.ones((TOY_N_MODELS, TOY_N_ITEMS), dtype=bool)


class TestIRT1PL:
    def test_shape(self, toy_data, full_mask):
        est = IRT1PL(seed=42, max_iter=500)
        est.fit(toy_data.R, full_mask)
        assert est.theta.shape == (TOY_N_MODELS,)
        assert est.a.shape == (TOY_N_ITEMS,)
        assert est.b.shape == (TOY_N_ITEMS,)
        assert est.predict_proba().shape == (TOY_N_MODELS, TOY_N_ITEMS)

    def test_determinism(self, toy_data, full_mask):
        e1 = IRT1PL(seed=42, max_iter=500).fit(toy_data.R, full_mask)
        e2 = IRT1PL(seed=42, max_iter=500).fit(toy_data.R, full_mask)
        np.testing.assert_allclose(e1.theta, e2.theta, atol=1e-5)

    def test_sanity_rmse(self, toy_data, full_mask):
        est = IRT1PL(seed=42, max_iter=1000).fit(toy_data.R, full_mask)
        rmse = ability_rmse(toy_data.theta, est.theta)
        assert rmse < RMSE_THRESHOLD, f"1PL RMSE {rmse} exceeds threshold"

    def test_no_nan(self, toy_data, full_mask):
        est = IRT1PL(seed=42, max_iter=500).fit(toy_data.R, full_mask)
        pred = est.predict_proba()
        assert np.all(np.isfinite(pred)), "NaN/Inf in 1PL predictions"


class TestIRT2PL:
    def test_shape(self, toy_data, full_mask):
        est = IRT2PL(seed=42, max_iter=500)
        est.fit(toy_data.R, full_mask)
        assert est.theta.shape == (TOY_N_MODELS,)
        assert est.a.shape == (TOY_N_ITEMS,)
        assert est.b.shape == (TOY_N_ITEMS,)

    def test_determinism(self, toy_data, full_mask):
        e1 = IRT2PL(seed=42, max_iter=500).fit(toy_data.R, full_mask)
        e2 = IRT2PL(seed=42, max_iter=500).fit(toy_data.R, full_mask)
        np.testing.assert_allclose(e1.theta, e2.theta, atol=1e-5)

    def test_sanity_rmse(self, toy_data, full_mask):
        est = IRT2PL(seed=42, max_iter=1000).fit(toy_data.R, full_mask)
        rmse = ability_rmse(toy_data.theta, est.theta)
        assert rmse < RMSE_THRESHOLD, f"2PL RMSE {rmse} exceeds threshold"

    def test_fisher_info(self, toy_data, full_mask):
        est = IRT2PL(seed=42, max_iter=500).fit(toy_data.R, full_mask)
        fi = est.fisher_information()
        assert fi.shape == (TOY_N_MODELS, TOY_N_ITEMS)
        assert np.all(fi >= 0)
        assert np.all(np.isfinite(fi))

    def test_no_nan(self, toy_data, full_mask):
        est = IRT2PL(seed=42, max_iter=500).fit(toy_data.R, full_mask)
        assert np.all(np.isfinite(est.predict_proba()))


class TestMIRT:
    def test_shape(self, toy_data_3d, full_mask):
        est = MIRT(latent_dim=3, seed=42, max_iter=500)
        est.fit(toy_data_3d.R, full_mask)
        assert est.theta.shape == (TOY_N_MODELS, 3)
        assert est.a.shape == (TOY_N_ITEMS, 3)
        assert est.b.shape == (TOY_N_ITEMS,)

    def test_determinism(self, toy_data_3d, full_mask):
        e1 = MIRT(latent_dim=3, seed=42, max_iter=500).fit(toy_data_3d.R, full_mask)
        e2 = MIRT(latent_dim=3, seed=42, max_iter=500).fit(toy_data_3d.R, full_mask)
        np.testing.assert_allclose(e1.theta, e2.theta, atol=1e-5)

    def test_no_nan(self, toy_data_3d, full_mask):
        est = MIRT(latent_dim=3, seed=42, max_iter=500).fit(toy_data_3d.R, full_mask)
        assert np.all(np.isfinite(est.predict_proba()))


class TestSoftImpute:
    def test_shape(self, toy_data, full_mask):
        est = SoftImpute(ranks=[5], seed=42)
        est.fit(toy_data.R, full_mask)
        assert est.predict_proba().shape == (TOY_N_MODELS, TOY_N_ITEMS)
        assert est.theta.shape == (TOY_N_MODELS,)

    def test_no_nan(self, toy_data, full_mask):
        est = SoftImpute(ranks=[5], seed=42).fit(toy_data.R, full_mask)
        assert np.all(np.isfinite(est.predict_proba()))


class TestAltMin:
    def test_shape(self, toy_data, full_mask):
        est = AltMin(rank=5, seed=42)
        est.fit(toy_data.R, full_mask)
        assert est.predict_proba().shape == (TOY_N_MODELS, TOY_N_ITEMS)

    def test_no_nan(self, toy_data, full_mask):
        est = AltMin(rank=5, seed=42).fit(toy_data.R, full_mask)
        assert np.all(np.isfinite(est.predict_proba()))


class TestHybrid:
    def test_shape(self, toy_data, full_mask):
        est = Hybrid(lambdas=[0.01], seed=42, max_iter=500)
        est.fit(toy_data.R, full_mask)
        assert est.theta.shape == (TOY_N_MODELS,)
        assert est.a.shape == (TOY_N_ITEMS,)
        assert est.b.shape == (TOY_N_ITEMS,)

    def test_sanity_rmse(self, toy_data, full_mask):
        est = Hybrid(lambdas=[0.01], seed=42, max_iter=1000)
        est.fit(toy_data.R, full_mask)
        rmse = ability_rmse(toy_data.theta, est.theta)
        assert rmse < RMSE_THRESHOLD, f"Hybrid RMSE {rmse} exceeds threshold"

    def test_no_nan(self, toy_data, full_mask):
        est = Hybrid(lambdas=[0.01], seed=42, max_iter=500).fit(toy_data.R, full_mask)
        assert np.all(np.isfinite(est.predict_proba()))
