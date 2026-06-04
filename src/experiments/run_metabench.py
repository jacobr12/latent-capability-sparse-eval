"""Metabench experiment runner.

Reports only metrics that don't require ground truth:
calibration (NLL, Brier, ECE) and ranking stability vs full-data ranks.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.metabench import load_metabench
from ..data.splits import split_observed
from ..estimators.hybrid import Hybrid
from ..estimators.irt_1pl import IRT1PL
from ..estimators.irt_2pl import IRT2PL
from ..estimators.matrix_completion import SoftImpute
from ..estimators.mirt import MIRT
from ..metrics.calibration import brier_score, ece, nll
from ..metrics.ranking import bootstrap_kendall_ci

logger = logging.getLogger(__name__)

ESTIMATOR_NAMES = ["1PL", "2PL", "MIRT", "MC", "Hybrid"]


def _build_estimator(name: str, seed: int = 0):
    common = dict(seed=seed, max_iter=1500, lr=0.03, tol=1e-5)
    if name == "1PL":
        return IRT1PL(**common)
    elif name == "2PL":
        return IRT2PL(**common)
    elif name == "MIRT":
        return MIRT(latent_dim=3, **common)
    elif name == "MC":
        return SoftImpute(seed=seed, max_iter=100)
    elif name == "Hybrid":
        return Hybrid(seed=seed, max_iter=1000, lr=0.02)
    else:
        raise ValueError(f"Unknown estimator: {name}")


def _theta_to_scalar(est_theta: np.ndarray) -> np.ndarray:
    """Reduce estimator theta to a 1-D score for ranking.

    For MIRT (multidimensional theta), projects onto top PC of theta itself,
    since Metabench has no ground truth to align against.
    """
    if est_theta.ndim == 1:
        return est_theta
    centered = est_theta - est_theta.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    return centered @ vt[0]


def run_metabench(
    output_dir: str = "results/metabench",
    seed: int = 0,
    max_models: int | None = None,
    max_items: int | None = None,
) -> pd.DataFrame:
    """Run all estimators on the Metabench dataset.

    Parameters
    ----------
    output_dir : str
        Directory for result parquets.
    seed : int
        Random seed.
    max_models, max_items : int, optional
        Subsample for faster iteration.

    Returns
    -------
    pd.DataFrame
    """
    mb = load_metabench(max_models=max_models, max_items=max_items)
    splits = split_observed(mb.mask, val_frac=0.1, test_frac=0.1, seed=seed)

    # Full-data reference ranking (from raw scores)
    full_scores = (mb.R * mb.mask).sum(axis=1) / np.maximum(mb.mask.sum(axis=1), 1)

    results = []
    for name in ESTIMATOR_NAMES:
        logger.info("Metabench: fitting %s", name)
        t0 = time.time()

        est = _build_estimator(name, seed)
        try:
            if name in ("MC", "Hybrid"):
                est.fit(mb.R, splits.train, val_mask=splits.val)
            else:
                est.fit(mb.R, splits.train)
        except Exception:
            logger.exception("Metabench %s failed", name)
            results.append({"estimator": name, "error": True})
            continue

        pred = est.predict_proba()
        pred = np.nan_to_num(pred, nan=0.5, posinf=1.0, neginf=0.0)

        est_scores = _theta_to_scalar(est.theta)
        ci = bootstrap_kendall_ci(full_scores, est_scores, n_resamples=200, seed=seed)

        row = {
            "estimator": name,
            "test_nll": nll(mb.R, pred, splits.test),
            "test_brier": brier_score(mb.R, pred, splits.test),
            "test_ece": ece(mb.R, pred, splits.test, n_bins=15),
            "kendall_tau_vs_full": ci["tau"],
            "kendall_ci_lower": ci["ci_lower"],
            "kendall_ci_upper": ci["ci_upper"],
            "elapsed_sec": time.time() - t0,
        }
        results.append(row)
        logger.info("Metabench %s: NLL=%.4f, τ=%.4f", name, row["test_nll"], row["kendall_tau_vs_full"])

    df = pd.DataFrame(results)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path / "metabench_results.parquet", index=False)
    logger.info("Metabench results saved to %s", out_path)
    return df
