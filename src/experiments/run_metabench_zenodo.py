"""Metabench (Zenodo) experiment runner.

Fits all estimators on real Metabench response data and evaluates on
held-out entries. No synthetic missingness — uses the natural matrix as-is.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.metabench_zenodo import load_response_matrix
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
    """Reduce estimator theta to 1-D for ranking (PCA-1 for MIRT)."""
    if est_theta.ndim == 1:
        return est_theta
    centered = est_theta - est_theta.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    return centered @ vt[0]


def run_metabench_zenodo(
    benchmark: str = "arc",
    output_dir: str = "results/metabench",
    seeds: list[int] | None = None,
    max_models: int | None = 500,
    max_items: int | None = None,
) -> pd.DataFrame:
    """Run all estimators on a real Metabench response matrix.

    Parameters
    ----------
    benchmark : str
        Which benchmark CSV to load ('arc', 'hellaswag', etc.).
    output_dir : str
        Directory for result parquets.
    seeds : list[int]
        Random seeds for train/val/test splits.
    max_models : int, optional
        Subsample models for tractability.
    max_items : int, optional
        Subsample items.

    Returns
    -------
    pd.DataFrame
    """
    if seeds is None:
        seeds = [0, 1, 2]

    mb = load_response_matrix(
        benchmark, max_models=max_models, max_items=max_items,
    )
    logger.info(
        "Metabench %s: %d models × %d items, density=%.4f",
        benchmark, *mb.R.shape, mb.mask.mean(),
    )

    # Full-data reference ranking (raw accuracy per model)
    full_scores = (mb.R * mb.mask).sum(axis=1) / np.maximum(mb.mask.sum(axis=1), 1)

    all_results = []
    for seed in seeds:
        splits = split_observed(mb.mask, val_frac=0.1, test_frac=0.1, seed=seed)

        for name in ESTIMATOR_NAMES:
            logger.info("Metabench %s seed=%d: fitting %s", benchmark, seed, name)
            t0 = time.time()

            est = _build_estimator(name, seed)
            try:
                if name in ("MC", "Hybrid"):
                    est.fit(mb.R, splits.train, val_mask=splits.val)
                else:
                    est.fit(mb.R, splits.train)
            except Exception:
                logger.exception("Metabench %s %s seed=%d failed", benchmark, name, seed)
                all_results.append({
                    "estimator": name, "seed": seed,
                    "benchmark": benchmark, "error": True,
                })
                continue

            pred = est.predict_proba()
            pred = np.nan_to_num(pred, nan=0.5, posinf=1.0, neginf=0.0)

            est_scores = _theta_to_scalar(est.theta)
            ci = bootstrap_kendall_ci(
                full_scores, est_scores, n_resamples=200, seed=seed,
            )

            row = {
                "estimator": name,
                "seed": seed,
                "benchmark": benchmark,
                "n_models": mb.R.shape[0],
                "n_items": mb.R.shape[1],
                "test_nll": nll(mb.R, pred, splits.test),
                "test_brier": brier_score(mb.R, pred, splits.test),
                "test_ece": ece(mb.R, pred, splits.test, n_bins=15),
                "kendall_tau_vs_full": ci["tau"],
                "kendall_ci_lower": ci["ci_lower"],
                "kendall_ci_upper": ci["ci_upper"],
                "elapsed_sec": time.time() - t0,
            }
            all_results.append(row)
            logger.info(
                "Metabench %s %s seed=%d: NLL=%.4f, τ=%.4f (%.1fs)",
                benchmark, name, seed,
                row["test_nll"], row["kendall_tau_vs_full"], row["elapsed_sec"],
            )

    df = pd.DataFrame(all_results)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    out_file = out_path / f"{benchmark}_results.parquet"
    df.to_parquet(out_file, index=False)
    logger.info("Metabench results saved to %s", out_file)
    return df
