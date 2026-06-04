"""Synthetic experiment grid runner.

Grid: {ρ=0.1,0.3,0.5} × {MCAR,MAR-topic,MNAR-ability} × {1PL,2PL,MIRT,MC,Hybrid}
      × 5 seeds × {irt,lowrank} DGPs.
Results persisted as results/synthetic_{dgp}/{run_id}.parquet.
"""

from __future__ import annotations

import itertools
import logging
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from ..data.missingness import mcar_mask, mar_topic_mask, mnar_ability_mask
from ..data.splits import split_observed
from ..data.synthetic import generate_synthetic
from ..estimators.hybrid import Hybrid
from ..estimators.irt_1pl import IRT1PL
from ..estimators.irt_2pl import IRT2PL
from ..estimators.matrix_completion import SoftImpute
from ..estimators.mirt import MIRT
from ..metrics.calibration import brier_score, ece, nll
from ..metrics.ranking import bootstrap_kendall_ci, kendall_tau, spearman_rho
from ..metrics.recovery import ability_pearson_r, ability_rmse, item_param_rmse

logger = logging.getLogger(__name__)

DENSITIES = [0.1, 0.3, 0.5]
MECHANISMS = ["mcar", "mar_topic", "mnar_ability"]
ESTIMATOR_NAMES = ["1PL", "2PL", "MIRT", "MC", "Hybrid"]
N_SEEDS = 5

N_MODELS = 100
N_ITEMS = 200
LATENT_DIM_DEFAULT = 1
LATENT_DIM_MIRT = 3


def _build_estimator(name: str, seed: int):
    common = dict(seed=seed, max_iter=2000, lr=0.05, tol=1e-6)
    if name == "1PL":
        return IRT1PL(**common)
    elif name == "2PL":
        return IRT2PL(**common)
    elif name == "MIRT":
        return MIRT(latent_dim=LATENT_DIM_MIRT, **common)
    elif name == "MC":
        return SoftImpute(seed=seed)
    elif name == "Hybrid":
        return Hybrid(seed=seed, max_iter=1500, lr=0.03)
    else:
        raise ValueError(f"Unknown estimator: {name}")


def _make_mask(mechanism, n_models, n_items, density, data, seed):
    if mechanism == "mcar":
        return mcar_mask(n_models, n_items, density, seed=seed)
    elif mechanism == "mar_topic":
        return mar_topic_mask(n_models, n_items, density, data.topics, seed=seed)
    elif mechanism == "mnar_ability":
        theta = data.theta
        if theta.ndim > 1:
            theta = theta.mean(axis=1)
        return mnar_ability_mask(n_models, n_items, density, theta, data.b, seed=seed)
    else:
        raise ValueError(f"Unknown mechanism: {mechanism}")


def run_single(
    density: float,
    mechanism: str,
    estimator_name: str,
    seed: int,
    n_models: int = N_MODELS,
    n_items: int = N_ITEMS,
    output_dir: str = "results/synthetic_irt",
    dgp: str = "irt",
) -> dict:
    """Run a single experiment configuration and return metrics."""
    run_id = f"{estimator_name}_{mechanism}_d{density}_s{seed}"
    logger.info("Starting run: %s (dgp=%s)", run_id, dgp)
    t0 = time.time()

    latent_dim = LATENT_DIM_MIRT if estimator_name == "MIRT" else LATENT_DIM_DEFAULT
    data = generate_synthetic(
        n_models=n_models, n_items=n_items, latent_dim=latent_dim,
        seed=seed, dgp=dgp,
    )

    mask = _make_mask(mechanism, n_models, n_items, density, data, seed)
    splits = split_observed(mask, val_frac=0.1, test_frac=0.1, seed=seed)

    est = _build_estimator(estimator_name, seed)

    if estimator_name in ("MC", "Hybrid"):
        est.fit(data.R, splits.train, val_mask=splits.val)
    else:
        est.fit(data.R, splits.train)

    pred = est.predict_proba()

    if np.any(~np.isfinite(pred)):
        logger.error("run %s: NaN/Inf in predictions!", run_id)
        pred = np.nan_to_num(pred, nan=0.5, posinf=1.0, neginf=0.0)

    use_procrustes = estimator_name == "MIRT"

    results = {
        "run_id": run_id,
        "estimator": estimator_name,
        "mechanism": mechanism,
        "density": density,
        "seed": seed,
        "dgp": dgp,
        "ability_rmse": ability_rmse(data.theta, est.theta, procrustes=use_procrustes),
        "ability_pearson_r": ability_pearson_r(data.theta, est.theta, procrustes=use_procrustes),
        "item_a_rmse": item_param_rmse(data.a, est.a) if data.a.shape == est.a.shape else np.nan,
        "item_b_rmse": item_param_rmse(data.b, est.b),
        "test_nll": nll(data.R, pred, splits.test),
        "test_brier": brier_score(data.R, pred, splits.test),
        "test_ece": ece(data.R, pred, splits.test, n_bins=15),
        "kendall_tau": kendall_tau(data.theta, est.theta),
        "spearman_rho": spearman_rho(data.theta, est.theta),
        "elapsed_sec": time.time() - t0,
    }

    ci = bootstrap_kendall_ci(data.theta, est.theta, n_resamples=200, seed=seed)
    results["kendall_ci_lower"] = ci["ci_lower"]
    results["kendall_ci_upper"] = ci["ci_upper"]

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([results]).to_parquet(out_path / f"{run_id}.parquet", index=False)

    logger.info("Finished run %s in %.1fs", run_id, results["elapsed_sec"])
    return results


def run_full_grid(
    n_models: int = N_MODELS,
    n_items: int = N_ITEMS,
    seeds: Optional[list[int]] = None,
    output_dir: str = "results/synthetic_irt",
    n_workers: int = 1,
    dgp: str = "irt",
) -> pd.DataFrame:
    """Run the full synthetic experiment grid for one DGP.

    Parameters
    ----------
    n_models, n_items : int
        Matrix dimensions.
    seeds : list[int], optional
        Seeds to use (default: range(N_SEEDS)).
    output_dir : str
        Where to write parquet files.
    n_workers : int
        Number of parallel workers (1 = sequential).
    dgp : str
        Data-generating process: 'irt' or 'lowrank'.

    Returns
    -------
    pd.DataFrame with all results.
    """
    if seeds is None:
        seeds = list(range(N_SEEDS))

    configs = list(itertools.product(DENSITIES, MECHANISMS, ESTIMATOR_NAMES, seeds))
    logger.info("Synthetic grid (%s): %d configurations", dgp, len(configs))

    all_results = []

    if n_workers <= 1:
        for density, mechanism, est_name, seed in configs:
            res = run_single(
                density, mechanism, est_name, seed,
                n_models, n_items, output_dir, dgp=dgp,
            )
            all_results.append(res)
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            futures = {}
            for density, mechanism, est_name, seed in configs:
                f = executor.submit(
                    run_single, density, mechanism, est_name, seed,
                    n_models, n_items, output_dir, dgp,
                )
                futures[f] = (density, mechanism, est_name, seed)

            for f in as_completed(futures):
                try:
                    res = f.result()
                    all_results.append(res)
                except Exception:
                    cfg = futures[f]
                    logger.exception("Run failed: %s", cfg)
                    all_results.append({
                        "run_id": f"FAILED_{cfg}",
                        "estimator": cfg[2],
                        "mechanism": cfg[1],
                        "density": cfg[0],
                        "seed": cfg[3],
                        "dgp": dgp,
                        "error": True,
                    })

    df = pd.DataFrame(all_results)
    summary_path = Path(output_dir) / "summary.parquet"
    df.to_parquet(summary_path, index=False)
    logger.info("Synthetic grid (%s) complete. Summary at %s", dgp, summary_path)
    return df
