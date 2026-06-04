"""Metabench ARC sparsified experiment grid.

Takes the fully-observed ARC response matrix, artificially sparsifies it
to match the synthetic density grid, and runs all estimators.

Grid: {ρ=0.1,0.3,0.5} × {MCAR,MAR-difficulty,MNAR-ability} × {1PL,2PL,MIRT,MC,Hybrid} × 5 seeds
= 225 runs.  Results in results/metabench_sparsified/arc_grid.parquet.
"""

from __future__ import annotations

import itertools
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.metabench_zenodo import load_response_matrix
from ..data.missingness import mcar_mask, mar_topic_mask, mnar_ability_mask
from ..data.splits import split_observed
from ..estimators.hybrid import Hybrid
from ..estimators.irt_1pl import IRT1PL
from ..estimators.irt_2pl import IRT2PL
from ..estimators.matrix_completion import SoftImpute
from ..estimators.mirt import MIRT
from ..metrics.calibration import brier_score, ece, nll
from ..metrics.ranking import bootstrap_kendall_ci, kendall_tau

logger = logging.getLogger(__name__)

DENSITIES = [0.1, 0.3, 0.5]
MECHANISMS = ["mcar", "mar_difficulty", "mnar_ability"]
ESTIMATOR_NAMES = ["1PL", "2PL", "MIRT", "MC", "Hybrid"]
N_SEEDS = 5

# Preloaded once by run_full_grid, passed to workers via global
_ARC: dict | None = None


def _init_worker(arc_data: dict) -> None:
    """Initializer for worker processes — stash ARC data in a global."""
    global _ARC
    _ARC = arc_data


def _build_estimator(name: str, seed: int):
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
    if est_theta.ndim == 1:
        return est_theta
    centered = est_theta - est_theta.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    return centered @ vt[0]


def _make_mask(mechanism: str, R: np.ndarray, density: float,
               item_topics: np.ndarray, row_ability: np.ndarray,
               item_difficulty: np.ndarray, seed: int) -> np.ndarray:
    n_models, n_items = R.shape
    if mechanism == "mcar":
        return mcar_mask(n_models, n_items, density, seed=seed)
    elif mechanism == "mar_difficulty":
        return mar_topic_mask(n_models, n_items, density, item_topics, seed=seed)
    elif mechanism == "mnar_ability":
        return mnar_ability_mask(n_models, n_items, density,
                                row_ability, item_difficulty, seed=seed)
    else:
        raise ValueError(f"Unknown mechanism: {mechanism}")


def run_single(
    density: float,
    mechanism: str,
    estimator_name: str,
    seed: int,
    output_dir: str = "results/metabench_sparsified",
) -> dict:
    """Run a single sparsified-ARC experiment."""
    global _ARC
    R = _ARC["R"]
    full_rank_scores = _ARC["full_rank_scores"]
    item_topics = _ARC["item_topics"]
    row_ability = _ARC["row_ability"]
    item_difficulty = _ARC["item_difficulty"]

    run_id = f"{estimator_name}_{mechanism}_d{density}_s{seed}"
    logger.info("Starting ARC run: %s", run_id)
    t0 = time.time()

    n_models, n_items = R.shape
    mask = _make_mask(mechanism, R, density, item_topics,
                      row_ability, item_difficulty, seed)
    splits = split_observed(mask, val_frac=0.1, test_frac=0.1, seed=seed)

    est = _build_estimator(estimator_name, seed)
    try:
        if estimator_name in ("MC", "Hybrid"):
            est.fit(R, splits.train, val_mask=splits.val)
        else:
            est.fit(R, splits.train)
    except Exception as exc:
        logger.exception("ARC run %s failed: %s", run_id, exc)
        return {
            "run_id": run_id, "estimator": estimator_name,
            "mechanism": mechanism, "density": density, "seed": seed,
            "error": True,
        }

    pred = est.predict_proba()
    pred = np.nan_to_num(pred, nan=0.5, posinf=1.0, neginf=0.0)

    est_scores = _theta_to_scalar(est.theta)
    ci = bootstrap_kendall_ci(full_rank_scores, est_scores,
                              n_resamples=200, seed=seed)

    results = {
        "run_id": run_id,
        "estimator": estimator_name,
        "mechanism": mechanism,
        "density": density,
        "seed": seed,
        "test_nll": nll(R, pred, splits.test),
        "test_brier": brier_score(R, pred, splits.test),
        "test_ece": ece(R, pred, splits.test, n_bins=15),
        "kendall_tau": ci["tau"],
        "kendall_ci_lower": ci["ci_lower"],
        "kendall_ci_upper": ci["ci_upper"],
        "elapsed_sec": time.time() - t0,
    }

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([results]).to_parquet(out_path / f"{run_id}.parquet", index=False)

    logger.info("Finished ARC run %s in %.1fs  NLL=%.4f τ=%.4f",
                run_id, results["elapsed_sec"],
                results["test_nll"], results["kendall_tau"])
    return results


def run_full_grid(
    output_dir: str = "results/metabench_sparsified",
    n_workers: int | None = None,
    max_models: int = 500,
) -> pd.DataFrame:
    """Run the full sparsified-ARC experiment grid (225 configs).

    Parameters
    ----------
    output_dir : str
        Where to write parquet files.
    n_workers : int, optional
        Parallel workers. Defaults to cpu_count - 1.
    max_models : int
        Subsample models for tractability.

    Returns
    -------
    pd.DataFrame
    """
    if n_workers is None:
        n_workers = max((os.cpu_count() or 2) - 1, 1)

    mb = load_response_matrix("arc", max_models=max_models)
    R = mb.R

    # Precompute proxies
    row_ability = R.mean(axis=1)              # model accuracy as θ proxy
    item_difficulty = -R.mean(axis=0)         # negative mean correctness as b proxy
    full_rank_scores = row_ability.copy()     # ranking reference

    # Item "topics" for MAR: bin items into 5 groups by difficulty
    item_mean = R.mean(axis=0)
    item_topics = np.digitize(item_mean, np.quantile(item_mean, [0.2, 0.4, 0.6, 0.8]))

    arc_data = {
        "R": R,
        "full_rank_scores": full_rank_scores,
        "item_topics": item_topics,
        "row_ability": row_ability,
        "item_difficulty": item_difficulty,
    }

    # Also init for main process (in case n_workers=1 falls back to serial)
    _init_worker(arc_data)

    seeds = list(range(N_SEEDS))
    configs = list(itertools.product(DENSITIES, MECHANISMS, ESTIMATOR_NAMES, seeds))
    logger.info("ARC sparsified grid: %d configurations, %d workers", len(configs), n_workers)

    all_results = []

    if n_workers <= 1:
        for density, mechanism, est_name, seed in configs:
            res = run_single(density, mechanism, est_name, seed, output_dir)
            all_results.append(res)
    else:
        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_worker,
            initargs=(arc_data,),
        ) as executor:
            futures = {}
            for density, mechanism, est_name, seed in configs:
                f = executor.submit(
                    run_single, density, mechanism, est_name, seed, output_dir,
                )
                futures[f] = (density, mechanism, est_name, seed)

            for f in as_completed(futures):
                try:
                    res = f.result()
                    all_results.append(res)
                except Exception:
                    cfg = futures[f]
                    logger.exception("ARC run failed: %s", cfg)
                    all_results.append({
                        "run_id": f"FAILED_{cfg}",
                        "estimator": cfg[2], "mechanism": cfg[1],
                        "density": cfg[0], "seed": cfg[3], "error": True,
                    })

    df = pd.DataFrame(all_results)
    summary_path = Path(output_dir) / "arc_grid.parquet"
    df.to_parquet(summary_path, index=False)
    logger.info("ARC sparsified grid complete. Summary at %s", summary_path)
    return df
