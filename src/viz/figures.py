"""Paper-ready figure generation.

All figures are saved as both PDF and PNG at 300 DPI, 12pt font, minimal
chart-junk.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from ..metrics.calibration import reliability_diagram_data

logger = logging.getLogger(__name__)

FIGDIR = Path("figures")

STYLE_KWARGS = dict(
    font_scale=1.2,
    style="whitegrid",
    palette="colorblind",
)
SAVE_KWARGS = dict(dpi=300, bbox_inches="tight")


def _setup():
    sns.set_theme(**STYLE_KWARGS)
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12})
    FIGDIR.mkdir(parents=True, exist_ok=True)


def _save(fig, name: str):
    for ext in ("pdf", "png"):
        path = FIGDIR / f"{name}.{ext}"
        fig.savefig(path, **SAVE_KWARGS)
        logger.info("Saved %s", path)
    plt.close(fig)


# ------------------------------------------------------------------
# Figure 1: Ability RMSE vs density
# ------------------------------------------------------------------

def fig_ability_rmse(df: pd.DataFrame, suffix: str = "") -> None:
    """Ability RMSE vs density, facets = missingness mechanism, line per estimator."""
    _setup()
    g = sns.FacetGrid(
        df, col="mechanism", col_order=["mcar", "mar_topic", "mnar_ability"],
        height=3.5, aspect=1.1, sharey=True,
    )
    g.map_dataframe(
        sns.lineplot, x="density", y="ability_rmse",
        hue="estimator", style="estimator", markers=True, errorbar="sd",
    )
    g.add_legend(title="Estimator")
    g.set_axis_labels("Observation density ρ", "Ability RMSE")
    g.set_titles(col_template="{col_name}")
    _save(g.figure, f"fig1_ability_rmse_vs_density{suffix}")


# ------------------------------------------------------------------
# Figure 2: Item-param RMSE vs density
# ------------------------------------------------------------------

def fig_item_rmse(df: pd.DataFrame, suffix: str = "") -> None:
    """Item-param RMSE vs density, same layout as fig 1."""
    _setup()
    g = sns.FacetGrid(
        df, col="mechanism", col_order=["mcar", "mar_topic", "mnar_ability"],
        height=3.5, aspect=1.1, sharey=True,
    )
    g.map_dataframe(
        sns.lineplot, x="density", y="item_b_rmse",
        hue="estimator", style="estimator", markers=True, errorbar="sd",
    )
    g.add_legend(title="Estimator")
    g.set_axis_labels("Observation density ρ", "Item difficulty RMSE")
    g.set_titles(col_template="{col_name}")
    _save(g.figure, f"fig2_item_rmse_vs_density{suffix}")


# ------------------------------------------------------------------
# Figure 3: Held-out NLL + ECE bars
# ------------------------------------------------------------------

def fig_nll_ece(df: pd.DataFrame, suffix: str = "") -> None:
    """Held-out NLL + ECE bars per (density, mechanism, estimator)."""
    _setup()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, metric, title in zip(
        axes, ["test_nll", "test_ece"], ["Held-out NLL", "ECE (15 bins)"]
    ):
        agg = df.groupby(["density", "mechanism", "estimator"])[metric].mean().reset_index()
        sns.barplot(
            data=agg, x="density", y=metric, hue="estimator", ax=ax,
            errorbar=None,
        )
        ax.set_title(title)
        ax.set_xlabel("Observation density ρ")
        ax.set_ylabel(title)
        ax.legend(title="Estimator", fontsize=8)

    fig.tight_layout()
    _save(fig, f"fig3_nll_ece_bars{suffix}")


# ------------------------------------------------------------------
# Figure 4: Reliability diagrams (lowest-density MNAR)
# ------------------------------------------------------------------

def fig_reliability(
    R: np.ndarray,
    predictions: dict[str, np.ndarray],
    mask: np.ndarray,
) -> None:
    """Reliability diagrams for each estimator on the lowest-density MNAR cell."""
    _setup()
    n_est = len(predictions)
    fig, axes = plt.subplots(1, n_est, figsize=(4 * n_est, 4), squeeze=False)

    for ax, (name, pred) in zip(axes[0], predictions.items()):
        rd = reliability_diagram_data(R, pred, mask, n_bins=15)
        valid = ~np.isnan(rd["empirical_freq"])
        ax.bar(
            rd["bin_midpoints"][valid],
            rd["empirical_freq"][valid],
            width=1 / 15 * 0.8,
            alpha=0.6,
            label="Empirical",
        )
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect")
        ax.set_title(name)
        ax.set_xlabel("Predicted probability")
        ax.set_ylabel("Empirical frequency")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8)

    fig.suptitle("Reliability Diagrams (ρ=0.1, MNAR)", fontsize=13)
    fig.tight_layout()
    _save(fig, "fig4_reliability_diagrams")


# ------------------------------------------------------------------
# Figure 5: Kendall τ with bootstrap CIs
# ------------------------------------------------------------------

def fig_kendall_tau(df: pd.DataFrame, suffix: str = "") -> None:
    """Kendall τ ranking stability with bootstrap CIs."""
    _setup()
    agg = df.groupby(["density", "estimator"]).agg(
        tau=("kendall_tau", "mean"),
        ci_lo=("kendall_ci_lower", "mean"),
        ci_hi=("kendall_ci_upper", "mean"),
    ).reset_index()

    fig, ax = plt.subplots(figsize=(8, 5))
    estimators = agg["estimator"].unique()
    offsets = np.linspace(-0.02, 0.02, len(estimators))

    for est, off in zip(estimators, offsets):
        sub = agg[agg["estimator"] == est].sort_values("density")
        x = sub["density"].values + off
        y = sub["tau"].values
        lo = y - sub["ci_lo"].values
        hi = sub["ci_hi"].values - y
        ax.errorbar(x, y, yerr=[lo, hi], label=est, marker="o", capsize=3)

    ax.set_xlabel("Observation density ρ")
    ax.set_ylabel("Kendall τ")
    ax.set_title("Ranking stability (bootstrap 95% CI)")
    ax.legend(title="Estimator")
    fig.tight_layout()
    _save(fig, f"fig5_kendall_tau_ci{suffix}")


# ------------------------------------------------------------------
# Figure 6: Active-selection learning curves
# ------------------------------------------------------------------

def fig_active_learning(df: pd.DataFrame) -> None:
    """Active-selection learning curves: ability RMSE vs observations."""
    _setup()
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.lineplot(
        data=df, x="n_observed", y="ability_rmse",
        hue="policy", style="policy", markers=True, ax=ax,
    )
    ax.set_xlabel("Number of observations")
    ax.set_ylabel("Ability RMSE")
    ax.set_title("Active selection: Random vs Fisher")
    ax.legend(title="Policy")
    fig.tight_layout()
    _save(fig, "fig6_active_learning_curves")


# ------------------------------------------------------------------
# Figure 7: Metabench NLL + ranking stability
# ------------------------------------------------------------------

def fig_metabench(df: pd.DataFrame) -> None:
    """Metabench: NLL + ranking stability per estimator."""
    _setup()
    df_valid = df.dropna(subset=["test_nll"])
    if df_valid.empty:
        logger.warning("No valid Metabench results for figure 7.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    sns.barplot(data=df_valid, x="estimator", y="test_nll", ax=axes[0])
    axes[0].set_title("Held-out NLL")
    axes[0].set_ylabel("NLL")

    if "kendall_tau_vs_full" in df_valid.columns:
        sns.barplot(data=df_valid, x="estimator", y="kendall_tau_vs_full", ax=axes[1])
        axes[1].set_title("Kendall τ vs full-data ranking")
        axes[1].set_ylabel("Kendall τ")

    fig.suptitle("Metabench results", fontsize=13)
    fig.tight_layout()
    _save(fig, "fig7_metabench")


# ------------------------------------------------------------------
# Figure 8: Metabench sparsified NLL vs density
# ------------------------------------------------------------------

def fig_metabench_sparsified_nll(df: pd.DataFrame) -> None:
    """Held-out NLL vs density on sparsified ARC, facets = mechanism."""
    _setup()
    g = sns.FacetGrid(
        df, col="mechanism", col_order=["mcar", "mar_difficulty", "mnar_ability"],
        height=3.5, aspect=1.1, sharey=True,
    )
    g.map_dataframe(
        sns.lineplot, x="density", y="test_nll",
        hue="estimator", style="estimator", markers=True, errorbar="sd",
    )
    g.add_legend(title="Estimator")
    g.set_axis_labels("Observation density ρ", "Held-out NLL")
    g.set_titles(col_template="{col_name}")
    _save(g.figure, "fig8_metabench_sparsified_nll")


# ------------------------------------------------------------------
# Figure 9: Metabench sparsified Kendall τ vs density
# ------------------------------------------------------------------

def fig_metabench_sparsified_tau(df: pd.DataFrame) -> None:
    """Kendall τ ranking stability on sparsified ARC with bootstrap CIs."""
    _setup()
    agg = df.groupby(["density", "estimator"]).agg(
        tau=("kendall_tau", "mean"),
        ci_lo=("kendall_ci_lower", "mean"),
        ci_hi=("kendall_ci_upper", "mean"),
    ).reset_index()

    fig, ax = plt.subplots(figsize=(8, 5))
    estimators = agg["estimator"].unique()
    offsets = np.linspace(-0.02, 0.02, len(estimators))

    for est, off in zip(estimators, offsets):
        sub = agg[agg["estimator"] == est].sort_values("density")
        x = sub["density"].values + off
        y = sub["tau"].values
        lo = y - sub["ci_lo"].values
        hi = sub["ci_hi"].values - y
        ax.errorbar(x, y, yerr=[lo, hi], label=est, marker="o", capsize=3)

    ax.set_xlabel("Observation density ρ")
    ax.set_ylabel("Kendall τ vs full-data ranking")
    ax.set_title("Metabench ARC: Ranking stability (bootstrap 95% CI)")
    ax.legend(title="Estimator")
    fig.tight_layout()
    _save(fig, "fig9_metabench_sparsified_tau")


def generate_all_figures(
    synthetic_irt_df: pd.DataFrame | None = None,
    synthetic_lowrank_df: pd.DataFrame | None = None,
    active_df: pd.DataFrame | None = None,
    metabench_df: pd.DataFrame | None = None,
    reliability_data: dict | None = None,
) -> None:
    """Generate all paper figures from result DataFrames."""
    logger.info("Generating all figures...")

    for label, df in [("_irt", synthetic_irt_df), ("_lowrank", synthetic_lowrank_df)]:
        if df is not None and not df.empty:
            fig_ability_rmse(df, suffix=label)
            fig_item_rmse(df, suffix=label)
            fig_nll_ece(df, suffix=label)
            fig_kendall_tau(df, suffix=label)

    if reliability_data is not None:
        fig_reliability(**reliability_data)

    if active_df is not None:
        fig_active_learning(active_df)

    if metabench_df is not None:
        fig_metabench(metabench_df)

    logger.info("All figures generated in %s/", FIGDIR)
