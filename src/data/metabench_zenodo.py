"""Load Metabench response matrices from Zenodo CSV files.

Data source: https://zenodo.org/records/12819251
CSV format: source (model HF id), item (int), correct (0.0/1.0)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "metabench_raw" / "benchmark-data"


@dataclass
class MetabenchMatrix:
    R: np.ndarray           # (n_models, n_items), float32, 0/1/NaN
    mask: np.ndarray         # (n_models, n_items), bool
    model_names: list[str]
    item_ids: list[str]
    benchmark: str


def load_response_matrix(
    benchmark: str = "arc",
    data_dir: Path | str | None = None,
    min_item_coverage: int = 100,
    min_model_coverage: float = 0.5,
    max_models: int | None = None,
    max_items: int | None = None,
) -> MetabenchMatrix:
    """Load a (model × item) binary response matrix from a Zenodo CSV.

    Parameters
    ----------
    benchmark : str
        One of 'arc', 'hellaswag', 'gsm8k', 'truthfulqa', 'winogrande',
        or an MMLU subject like 'mmlu_abstract_algebra'.
    data_dir : Path, optional
        Override default data directory.
    min_item_coverage : int
        Drop items answered by fewer than this many models.
    min_model_coverage : float
        Drop models with less than this fraction of items answered.
    max_models, max_items : int, optional
        Cap dimensions (for fast iteration).

    Returns
    -------
    MetabenchMatrix
    """
    data_dir = Path(data_dir) if data_dir else DATA_DIR
    csv_path = data_dir / f"{benchmark}.csv"

    if not csv_path.exists():
        raise FileNotFoundError(f"Metabench CSV not found: {csv_path}")

    logger.info("Loading %s from %s ...", benchmark, csv_path)
    df = pd.read_csv(csv_path)

    # Standardise column names
    df.columns = [c.strip().lower() for c in df.columns]
    assert {"source", "item", "correct"}.issubset(df.columns), (
        f"Expected columns 'source', 'item', 'correct'; got {list(df.columns)}"
    )

    df["correct"] = pd.to_numeric(df["correct"], errors="coerce")
    df = df.dropna(subset=["correct"])
    df["correct"] = (df["correct"] >= 0.5).astype(int)

    # Item coverage filter
    item_counts = df.groupby("item")["source"].nunique()
    keep_items = item_counts[item_counts >= min_item_coverage].index
    n_dropped_items = len(item_counts) - len(keep_items)
    df = df[df["item"].isin(keep_items)]

    # Build pivot
    models = sorted(df["source"].unique())
    items = sorted(df["item"].unique())

    # Model coverage filter
    model_counts = df.groupby("source")["item"].nunique()
    threshold = min_model_coverage * len(items)
    keep_models = model_counts[model_counts >= threshold].index
    n_dropped_models = len(models) - len(keep_models)
    df = df[df["source"].isin(keep_models)]
    models = sorted(df["source"].unique())
    items = sorted(df["item"].unique())

    if max_models and len(models) > max_models:
        models = models[:max_models]
        df = df[df["source"].isin(models)]
    if max_items and len(items) > max_items:
        items = items[:max_items]
        df = df[df["item"].isin(items)]

    n_models, n_items = len(models), len(items)

    pivot = df.pivot_table(
        index="source", columns="item", values="correct", aggfunc="first",
    )
    pivot = pivot.reindex(index=models, columns=items)
    R = pivot.values.astype(np.float32)

    mask = ~np.isnan(R)
    R_filled = np.nan_to_num(R, nan=0.0).astype(np.float32)

    logger.info(
        "%s loaded: %d models × %d items, density=%.4f "
        "(dropped %d items < %d models, %d models < %.0f%% coverage)",
        benchmark, n_models, n_items, mask.mean(),
        n_dropped_items, min_item_coverage,
        n_dropped_models, min_model_coverage * 100,
    )

    return MetabenchMatrix(
        R=R_filled, mask=mask, model_names=models,
        item_ids=[str(i) for i in items], benchmark=benchmark,
    )
