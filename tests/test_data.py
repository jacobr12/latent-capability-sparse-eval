"""Tests for data generation and missingness modules."""

from __future__ import annotations

import numpy as np
import pytest

from src.data.missingness import mcar_mask, mar_topic_mask, mnar_ability_mask
from src.data.splits import split_observed
from src.data.synthetic import generate_synthetic


class TestSyntheticGenerator:
    def test_shape_1d(self):
        data = generate_synthetic(n_models=20, n_items=30, latent_dim=1, seed=0)
        assert data.R.shape == (20, 30)
        assert data.theta.shape == (20,)
        assert data.a.shape == (30,)
        assert data.b.shape == (30,)
        assert data.topics.shape == (30,)
        assert data.P.shape == (20, 30)

    def test_shape_3d(self):
        data = generate_synthetic(n_models=20, n_items=30, latent_dim=3, seed=0)
        assert data.R.shape == (20, 30)
        assert data.theta.shape == (20, 3)
        assert data.a.shape == (30, 3)

    def test_binary(self):
        data = generate_synthetic(n_models=20, n_items=30, seed=0)
        assert set(np.unique(data.R)).issubset({0.0, 1.0})

    def test_determinism(self):
        d1 = generate_synthetic(n_models=20, n_items=30, seed=42)
        d2 = generate_synthetic(n_models=20, n_items=30, seed=42)
        np.testing.assert_array_equal(d1.R, d2.R)

    def test_topics_range(self):
        data = generate_synthetic(n_items=100, n_topics=5, seed=0)
        assert data.topics.min() >= 0
        assert data.topics.max() < 5

    def test_probabilities_valid(self):
        data = generate_synthetic(seed=0)
        assert np.all(data.P >= 0) and np.all(data.P <= 1)
        assert np.all(np.isfinite(data.P))


class TestLowrankDGP:
    def test_shape(self):
        data = generate_synthetic(n_models=20, n_items=30, dgp="lowrank", seed=0)
        assert data.R.shape == (20, 30)
        assert data.theta.shape == (20, 5)
        assert data.a.shape == (30, 5)
        assert data.b.shape == (30,)
        assert data.dgp == "lowrank"

    def test_binary(self):
        data = generate_synthetic(n_models=20, n_items=30, dgp="lowrank", seed=0)
        assert set(np.unique(data.R)).issubset({0.0, 1.0})

    def test_no_difficulty(self):
        data = generate_synthetic(n_models=20, n_items=30, dgp="lowrank", seed=0)
        np.testing.assert_array_equal(data.b, np.zeros(30))

    def test_determinism(self):
        d1 = generate_synthetic(n_models=20, n_items=30, dgp="lowrank", seed=42)
        d2 = generate_synthetic(n_models=20, n_items=30, dgp="lowrank", seed=42)
        np.testing.assert_array_equal(d1.R, d2.R)


class TestMissingness:
    def test_mcar_density(self):
        mask = mcar_mask(100, 200, density=0.3, seed=0)
        assert mask.shape == (100, 200)
        assert abs(mask.mean() - 0.3) < 0.05

    def test_mar_topic_density(self):
        topics = np.random.RandomState(0).randint(0, 5, 200)
        mask = mar_topic_mask(100, 200, density=0.3, topics=topics, seed=0)
        assert mask.shape == (100, 200)
        assert abs(mask.mean() - 0.3) < 0.1

    def test_mnar_density(self):
        theta = np.random.RandomState(0).randn(100)
        b = np.random.RandomState(1).randn(200)
        mask = mnar_ability_mask(100, 200, density=0.3, theta=theta, b=b, seed=0)
        assert mask.shape == (100, 200)
        assert abs(mask.mean() - 0.3) < 0.1

    def test_mcar_determinism(self):
        m1 = mcar_mask(50, 100, 0.5, seed=42)
        m2 = mcar_mask(50, 100, 0.5, seed=42)
        np.testing.assert_array_equal(m1, m2)


class TestSplits:
    def test_disjoint(self):
        mask = mcar_mask(50, 100, 0.5, seed=0)
        splits = split_observed(mask, val_frac=0.1, test_frac=0.1, seed=0)
        overlap_tv = splits.train & splits.val
        overlap_tt = splits.train & splits.test
        overlap_vt = splits.val & splits.test
        assert overlap_tv.sum() == 0
        assert overlap_tt.sum() == 0
        assert overlap_vt.sum() == 0

    def test_union_equals_mask(self):
        mask = mcar_mask(50, 100, 0.5, seed=0)
        splits = split_observed(mask, val_frac=0.1, test_frac=0.1, seed=0)
        union = splits.train | splits.val | splits.test
        np.testing.assert_array_equal(union, mask)

    def test_fractions(self):
        mask = mcar_mask(50, 100, 0.5, seed=0)
        n_obs = mask.sum()
        splits = split_observed(mask, val_frac=0.1, test_frac=0.1, seed=0)
        assert abs(splits.val.sum() / n_obs - 0.1) < 0.02
        assert abs(splits.test.sum() / n_obs - 0.1) < 0.02
