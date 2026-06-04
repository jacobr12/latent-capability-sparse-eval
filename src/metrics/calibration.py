"""Calibration metrics: NLL, Brier score, ECE, reliability diagrams."""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


def nll(
    R: np.ndarray, pred: np.ndarray, mask: np.ndarray
) -> float:
    """Mean negative log-likelihood on masked entries.

    Parameters
    ----------
    R : np.ndarray
        Binary response matrix.
    pred : np.ndarray
        Predicted probabilities in (0, 1).
    mask : np.ndarray of bool
        Entries to evaluate.

    Returns
    -------
    float
    """
    p = np.clip(pred[mask], 1e-8, 1 - 1e-8)
    y = R[mask]
    ll = y * np.log(p) + (1 - y) * np.log(1 - p)
    return float(-ll.mean())


def brier_score(
    R: np.ndarray, pred: np.ndarray, mask: np.ndarray
) -> float:
    """Mean Brier score on masked entries."""
    return float(np.mean((pred[mask] - R[mask]) ** 2))


def ece(
    R: np.ndarray,
    pred: np.ndarray,
    mask: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Expected Calibration Error with equal-width bins.

    Parameters
    ----------
    R : np.ndarray
        Binary responses.
    pred : np.ndarray
        Predicted probabilities.
    mask : np.ndarray
        Entries to evaluate.
    n_bins : int
        Number of bins.

    Returns
    -------
    float
    """
    p = pred[mask]
    y = R[mask]
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece_val = 0.0
    total = len(p)

    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        in_bin = (p >= lo) & (p < hi)
        if not in_bin.any():
            continue
        bin_size = in_bin.sum()
        avg_conf = p[in_bin].mean()
        avg_acc = y[in_bin].mean()
        ece_val += (bin_size / total) * abs(avg_acc - avg_conf)

    return float(ece_val)


def reliability_diagram_data(
    R: np.ndarray,
    pred: np.ndarray,
    mask: np.ndarray,
    n_bins: int = 15,
) -> dict:
    """Compute data for a reliability diagram.

    Returns
    -------
    dict with keys 'bin_midpoints', 'empirical_freq', 'avg_confidence', 'bin_counts'.
    """
    p = pred[mask]
    y = R[mask]
    bin_edges = np.linspace(0, 1, n_bins + 1)

    midpoints = []
    empirical = []
    confidence = []
    counts = []

    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        in_bin = (p >= lo) & (p < hi)
        mid = (lo + hi) / 2
        midpoints.append(mid)
        if in_bin.sum() == 0:
            empirical.append(np.nan)
            confidence.append(np.nan)
            counts.append(0)
        else:
            empirical.append(float(y[in_bin].mean()))
            confidence.append(float(p[in_bin].mean()))
            counts.append(int(in_bin.sum()))

    return {
        "bin_midpoints": np.array(midpoints),
        "empirical_freq": np.array(empirical),
        "avg_confidence": np.array(confidence),
        "bin_counts": np.array(counts),
    }
