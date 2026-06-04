"""Active selection experiment runner.

Fixed budget B ∈ {500, 1000, 2000}; random vs Fisher-info on synthetic MCAR;
ability RMSE vs budget.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..active.fisher import fisher_acquire
from ..active.random import random_acquire
from ..data.missingness import mcar_mask
from ..data.synthetic import generate_synthetic
from ..estimators.irt_2pl import IRT2PL
from ..metrics.recovery import ability_rmse

logger = logging.getLogger(__name__)

BUDGETS = [500, 1000, 2000]
N_MODELS = 100
N_ITEMS = 200
BATCH_SIZE = 100


def run_active_experiment(
    budgets: list[int] | None = None,
    n_models: int = N_MODELS,
    n_items: int = N_ITEMS,
    seed: int = 0,
    output_dir: str = "results/active",
) -> pd.DataFrame:
    """Run the active-selection experiment.

    Starts with 5% initial density, then sequentially acquires observations
    in batches until each budget is reached.  Compares random vs Fisher.

    Parameters
    ----------
    budgets : list[int]
        Total observation budgets.
    n_models, n_items : int
        Matrix dimensions.
    seed : int
        Random seed.
    output_dir : str
        Output directory.

    Returns
    -------
    pd.DataFrame
    """
    if budgets is None:
        budgets = BUDGETS

    data = generate_synthetic(n_models=n_models, n_items=n_items, latent_dim=1, seed=seed)
    max_budget = max(budgets)

    results = []

    for policy_name in ["random", "fisher"]:
        logger.info("Active experiment: policy=%s", policy_name)
        # Start with a small initial mask
        init_density = min(0.05, budgets[0] / (n_models * n_items))
        mask = mcar_mask(n_models, n_items, init_density, seed=seed)
        n_observed = int(mask.sum())

        step = 0
        while n_observed < max_budget:
            t0 = time.time()
            est = IRT2PL(seed=seed, max_iter=1000, lr=0.05)
            est.fit(data.R, mask)

            rmse = ability_rmse(data.theta, est.theta)
            elapsed = time.time() - t0

            results.append({
                "policy": policy_name,
                "n_observed": n_observed,
                "ability_rmse": rmse,
                "step": step,
                "elapsed_sec": elapsed,
            })

            batch = min(BATCH_SIZE, max_budget - n_observed)
            if batch <= 0:
                break

            if policy_name == "random":
                mask = random_acquire(mask, batch, seed=seed + step)
            else:
                mask = fisher_acquire(est, mask, batch)

            n_observed = int(mask.sum())
            step += 1

        # Final fit at max budget
        est = IRT2PL(seed=seed, max_iter=1000, lr=0.05)
        est.fit(data.R, mask)
        results.append({
            "policy": policy_name,
            "n_observed": n_observed,
            "ability_rmse": ability_rmse(data.theta, est.theta),
            "step": step,
            "elapsed_sec": 0.0,
        })

    df = pd.DataFrame(results)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path / "active_results.parquet", index=False)
    logger.info("Active experiment complete. Results at %s", out_path)
    return df
