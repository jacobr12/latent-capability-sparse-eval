"""Metabench dataset loader and preprocessing.

Loads the HCAI/metabench dataset from HuggingFace and builds a binary
(model × item) response matrix.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class MetabenchData:
    """Container for the processed Metabench dataset.

    Attributes
    ----------
    R : np.ndarray, shape (n_models, n_items)
        Binary response matrix (may contain NaN for missing).
    mask : np.ndarray of bool
        True where an entry is observed.
    model_names : list[str]
        Ordered model identifiers.
    item_ids : list[str]
        Ordered item identifiers.
    item_benchmarks : np.ndarray of str
        Benchmark name for each item (used for MAR).
    """

    R: np.ndarray
    mask: np.ndarray
    model_names: list
    item_ids: list
    item_benchmarks: np.ndarray


def load_metabench(
    cache_dir: Optional[str] = None,
    max_models: Optional[int] = None,
    max_items: Optional[int] = None,
) -> MetabenchData:
    """Load and preprocess the Metabench dataset.

    Parameters
    ----------
    cache_dir : str, optional
        HuggingFace cache directory.
    max_models : int, optional
        Subsample to this many models (for fast iteration).
    max_items : int, optional
        Subsample to this many items.

    Returns
    -------
    MetabenchData
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("Install `datasets` to load Metabench: pip install datasets")

    logger.info("Loading HCAI/metabench from HuggingFace...")
    ds = load_dataset("HCAI/metabench", cache_dir=cache_dir)

    df = ds["train"].to_pandas() if "train" in ds else ds[list(ds.keys())[0]].to_pandas()

    # Expect columns: model, item/question, correct/score, benchmark
    model_col = _find_col(df, ["model", "model_name", "system"])
    item_col = _find_col(df, ["item", "question", "item_id", "question_id", "instance_id"])
    score_col = _find_col(df, ["correct", "score", "accuracy", "is_correct"])
    bench_col = _find_col(df, ["benchmark", "dataset", "task", "benchmark_name"])

    df = df[[model_col, item_col, score_col, bench_col]].copy()
    df.columns = ["model", "item", "score", "benchmark"]

    # Binarise if needed
    if df["score"].dtype == float:
        df["score"] = (df["score"] >= 0.5).astype(int)

    models = sorted(df["model"].unique())
    items = sorted(df["item"].unique())

    if max_models is not None:
        models = models[:max_models]
        df = df[df["model"].isin(models)]
    if max_items is not None:
        items = items[:max_items]
        df = df[df["item"].isin(items)]

    model_idx = {m: i for i, m in enumerate(models)}
    item_idx = {it: i for i, it in enumerate(items)}

    n_models, n_items = len(models), len(items)
    R = np.full((n_models, n_items), np.nan, dtype=np.float32)
    benchmarks = np.empty(n_items, dtype=object)

    item_bench_map = df.groupby("item")["benchmark"].first().to_dict()
    for it, idx in item_idx.items():
        benchmarks[idx] = item_bench_map.get(it, "unknown")

    for _, row in df.iterrows():
        mi = model_idx.get(row["model"])
        ii = item_idx.get(row["item"])
        if mi is not None and ii is not None:
            R[mi, ii] = row["score"]

    mask = ~np.isnan(R)
    R = np.nan_to_num(R, nan=0.0)

    logger.info(
        "Metabench loaded: %d models × %d items, density=%.4f",
        n_models, n_items, mask.mean(),
    )

    return MetabenchData(
        R=R.astype(np.float32),
        mask=mask,
        model_names=models,
        item_ids=items,
        item_benchmarks=benchmarks,
    )


def _find_col(df: pd.DataFrame, candidates: list[str]) -> str:
    """Find the first matching column name (case-insensitive)."""
    lower_cols = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c.lower() in lower_cols:
            return lower_cols[c.lower()]
    raise KeyError(f"Could not find column among {candidates}; available: {list(df.columns)}")
