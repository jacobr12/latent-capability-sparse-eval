"""Run the full experimental pipeline on Modal (single A10G).

Detached mode so work continues if your laptop closes:

    modal run --detach modal_run.py

Monitor logs in the Modal dashboard URL printed at launch.

Download results when finished:

    modal volume get latent-cap-results results/ results/
    modal volume get latent-cap-results figures/ figures/
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import modal

APP_NAME = "latent-capability-experiments"
VOLUME_NAME = "latent-cap-results"
REPO_ROOT = Path(__file__).resolve().parent
REMOTE_ROOT = "/app"
VOL_MOUNT = "/results_vol"
TIMEOUT_HOURS = 4
GPU_TYPE = "A10G"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.2,<2.3",
        "numpy<2",
        "scipy>=1.12,<1.14",
        "pandas",
        "pyarrow",
        "scikit-learn",
        "matplotlib",
        "seaborn",
        "datasets",
        "tqdm",
    )
    .add_local_dir(
        str(REPO_ROOT),
        remote_path=REMOTE_ROOT,
        ignore=[
            ".venv/**",
            ".git/**",
            "**/__pycache__/**",
            "results/**",
            "figures/**",
            ".pytest_cache/**",
        ],
    )
)

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

N_WORKERS = 4


@app.function(
    image=image,
    gpu=GPU_TYPE,
    timeout=TIMEOUT_HOURS * 3600,
    volumes={VOL_MOUNT: volume},
)
def run_all() -> dict:
    """Execute synthetic grid (both DGPs) + active + metabench, persist to volume."""
    import logging
    import os
    import time

    os.chdir(REMOTE_ROOT)
    sys_path_fix = REMOTE_ROOT
    if sys_path_fix not in sys.path:
        sys.path.insert(0, sys_path_fix)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger("modal_run")

    vol = Path(VOL_MOUNT)
    results_dir = vol / "results"
    figures_dir = vol / "figures"

    syn_irt_dir = str(results_dir / "synthetic_irt")
    syn_lr_dir = str(results_dir / "synthetic_lowrank")
    active_dir = str(results_dir / "active")
    mb_dir = str(results_dir / "metabench")
    fig_dir = str(figures_dir)

    summary = {
        "synthetic_irt_runs": 0,
        "synthetic_irt_failures": 0,
        "synthetic_lowrank_runs": 0,
        "synthetic_lowrank_failures": 0,
        "active_rows": 0,
        "metabench_estimators": 0,
        "metabench_skipped": False,
        "total_elapsed_sec": 0,
    }

    print("=" * 72, flush=True)
    print("  Latent Capability Estimation — Full Pipeline (Modal)", flush=True)
    print(f"  GPU: {GPU_TYPE}", flush=True)
    print(f"  Timeout: {TIMEOUT_HOURS}h", flush=True)
    print(f"  Synthetic workers: {N_WORKERS}", flush=True)
    print("", flush=True)
    print("  Expected runtime:", flush=True)
    print("    Synthetic IRT grid (225 runs):         ~15–25 min", flush=True)
    print("    Synthetic lowrank grid (225 runs):      ~15–25 min", flush=True)
    print("    Active selection:                       ~5–10 min", flush=True)
    print("    Metabench:                              ~5–15 min", flush=True)
    print("    Figures:                                <1 min", flush=True)
    print("    Total:                                  ~45–75 min", flush=True)
    print("=" * 72, flush=True)

    t_global = time.time()

    # ----------------------------------------------------------------
    # Phase 1a: Synthetic grid — IRT DGP
    # ----------------------------------------------------------------
    print("\n[1/5] Synthetic experiment grid — IRT DGP (225 runs)...", flush=True)
    t0 = time.time()
    try:
        from src.experiments.run_synthetic import run_full_grid

        syn_df_irt = run_full_grid(
            output_dir=syn_irt_dir,
            n_workers=N_WORKERS,
            dgp="irt",
        )
        if "error" in syn_df_irt.columns:
            n_fail = int(syn_df_irt["error"].astype(bool).sum())
        else:
            n_fail = 0
        n_ok = len(syn_df_irt) - n_fail
        summary["synthetic_irt_runs"] = n_ok
        summary["synthetic_irt_failures"] = n_fail
        print(
            f"  Synthetic IRT done: {n_ok} succeeded, {n_fail} failed "
            f"({time.time() - t0:.0f}s)",
            flush=True,
        )
    except Exception as exc:
        import traceback
        print(f"  Synthetic IRT FAILED: {exc}", flush=True)
        traceback.print_exc()
        summary["synthetic_irt_error"] = str(exc)
        syn_df_irt = None

    volume.commit()

    # ----------------------------------------------------------------
    # Phase 1b: Synthetic grid — lowrank DGP
    # ----------------------------------------------------------------
    print("\n[2/5] Synthetic experiment grid — lowrank DGP (225 runs)...", flush=True)
    t0 = time.time()
    try:
        from src.experiments.run_synthetic import run_full_grid

        syn_df_lr = run_full_grid(
            output_dir=syn_lr_dir,
            n_workers=N_WORKERS,
            dgp="lowrank",
        )
        if "error" in syn_df_lr.columns:
            n_fail = int(syn_df_lr["error"].astype(bool).sum())
        else:
            n_fail = 0
        n_ok = len(syn_df_lr) - n_fail
        summary["synthetic_lowrank_runs"] = n_ok
        summary["synthetic_lowrank_failures"] = n_fail
        print(
            f"  Synthetic lowrank done: {n_ok} succeeded, {n_fail} failed "
            f"({time.time() - t0:.0f}s)",
            flush=True,
        )
    except Exception as exc:
        import traceback
        print(f"  Synthetic lowrank FAILED: {exc}", flush=True)
        traceback.print_exc()
        summary["synthetic_lowrank_error"] = str(exc)
        syn_df_lr = None

    volume.commit()

    # ----------------------------------------------------------------
    # Phase 2: Active selection
    # ----------------------------------------------------------------
    print("\n[3/5] Active selection experiment...", flush=True)
    t0 = time.time()
    try:
        from src.experiments.run_active import run_active_experiment

        active_df = run_active_experiment(output_dir=active_dir)
        summary["active_rows"] = len(active_df)
        print(
            f"  Active done: {len(active_df)} rows ({time.time() - t0:.0f}s)",
            flush=True,
        )
    except Exception as exc:
        print(f"  Active FAILED: {exc}", flush=True)
        summary["active_error"] = str(exc)

    volume.commit()

    # ----------------------------------------------------------------
    # Phase 3: Metabench
    # ----------------------------------------------------------------
    print("\n[4/5] Metabench experiment...", flush=True)
    t0 = time.time()
    try:
        from src.experiments.run_metabench import run_metabench

        mb_df = run_metabench(output_dir=mb_dir)
        n_est = len(mb_df.dropna(subset=["test_nll"])) if "test_nll" in mb_df.columns else len(mb_df)
        summary["metabench_estimators"] = n_est
        print(
            f"  Metabench done: {n_est} estimators ({time.time() - t0:.0f}s)",
            flush=True,
        )
    except Exception as exc:
        import traceback
        print(f"  Metabench skipped/failed: {exc}", flush=True)
        traceback.print_exc()
        summary["metabench_skipped"] = True
        summary["metabench_error"] = str(exc)

    volume.commit()

    # ----------------------------------------------------------------
    # Phase 4: Figures
    # ----------------------------------------------------------------
    print("\n[5/5] Generating figures...", flush=True)
    t0 = time.time()
    try:
        import matplotlib
        matplotlib.use("Agg")

        from src.viz import figures as viz
        import pandas as pd

        viz.FIGDIR = Path(fig_dir)
        viz.FIGDIR.mkdir(parents=True, exist_ok=True)

        syn_irt_pq = Path(syn_irt_dir) / "summary.parquet"
        syn_lr_pq = Path(syn_lr_dir) / "summary.parquet"
        irt_df = pd.read_parquet(syn_irt_pq) if syn_irt_pq.exists() else None
        lr_df = pd.read_parquet(syn_lr_pq) if syn_lr_pq.exists() else None

        active_pq = Path(active_dir) / "active_results.parquet"
        mb_pq = Path(mb_dir) / "metabench_results.parquet"

        viz.generate_all_figures(
            synthetic_irt_df=irt_df.dropna(subset=["ability_rmse"]) if irt_df is not None else None,
            synthetic_lowrank_df=lr_df.dropna(subset=["ability_rmse"]) if lr_df is not None else None,
            active_df=pd.read_parquet(active_pq) if active_pq.exists() else None,
            metabench_df=pd.read_parquet(mb_pq) if mb_pq.exists() else None,
        )

        n_figs = len(list(Path(fig_dir).glob("*.png")))
        print(f"  Figures done: {n_figs} PNGs generated ({time.time() - t0:.0f}s)", flush=True)
    except Exception as exc:
        print(f"  Figures FAILED: {exc}", flush=True)
        summary["figures_error"] = str(exc)

    volume.commit()

    # ----------------------------------------------------------------
    # Summary
    # ----------------------------------------------------------------
    total = time.time() - t_global
    summary["total_elapsed_sec"] = round(total, 1)

    print("\n" + "=" * 72, flush=True)
    print("  PIPELINE COMPLETE", flush=True)
    print(f"  Total wall time: {total / 60:.1f} min", flush=True)
    print(f"  Synthetic IRT:     {summary['synthetic_irt_runs']} OK / {summary['synthetic_irt_failures']} failed", flush=True)
    print(f"  Synthetic lowrank: {summary['synthetic_lowrank_runs']} OK / {summary['synthetic_lowrank_failures']} failed", flush=True)
    print(f"  Active:            {summary['active_rows']} data points", flush=True)
    print(f"  Metabench:         {summary['metabench_estimators']} estimators", flush=True)
    if summary.get("metabench_skipped"):
        print("    (Metabench was skipped — dataset download may have failed)", flush=True)
    print("", flush=True)
    print("  Download results:", flush=True)
    print(f"    modal volume get {VOLUME_NAME} results/ results/", flush=True)
    print(f"    modal volume get {VOLUME_NAME} figures/ figures/", flush=True)
    print("=" * 72, flush=True)

    return summary


# ----------------------------------------------------------------
# Local helpers for downloading results
# ----------------------------------------------------------------

def _list_volume() -> None:
    """Print files on the Modal volume."""
    r = subprocess.run(
        ["modal", "volume", "ls", VOLUME_NAME],
        capture_output=True, text=True, check=False,
    )
    print(f"\nFiles on volume '{VOLUME_NAME}':")
    if r.returncode == 0:
        for ln in r.stdout.splitlines():
            if ln.strip():
                print(f"  {ln.strip()}")
    else:
        print(f"  (error: {r.stderr.strip() or r.stdout.strip()})")


def _download_dir(remote: str, local: Path) -> None:
    """Download a directory from the volume."""
    local.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        ["modal", "volume", "get", VOLUME_NAME, remote, str(local)],
        capture_output=True, text=True, check=False,
    )
    if r.returncode == 0:
        print(f"  OK  {remote} -> {local}/")
    else:
        print(f"  ERR {remote}: {r.stderr.strip() or r.stdout.strip()}")


def download_results() -> None:
    """Pull results/ and figures/ from the Modal volume to local."""
    print("=" * 72)
    print("  Downloading results from Modal volume")
    print("=" * 72)
    _list_volume()
    print()
    _download_dir("results/", REPO_ROOT / "results")
    _download_dir("figures/", REPO_ROOT / "figures")
    print("\nDone. Check results/ and figures/.")


@app.local_entrypoint()
def main(
    download_only: bool = False,
    wait: bool = False,
):
    """Launch the full pipeline on Modal, or download results.

    Usage
    -----
    Run detached (recommended — laptop can close)::

        modal run --detach modal_run.py

    Wait for completion locally::

        modal run modal_run.py -- --wait

    Download results after completion::

        modal run modal_run.py -- --download-only
    """
    if download_only:
        download_results()
        return

    print("=" * 72)
    print("  Launching full pipeline on Modal")
    print(f"  App:     {APP_NAME}")
    print(f"  GPU:     {GPU_TYPE}")
    print(f"  Timeout: {TIMEOUT_HOURS}h")
    print(f"  Volume:  {VOLUME_NAME}")
    print("=" * 72)
    print()
    print(
        "Tip: to run detached (laptop can close), use:\n"
        "  modal run --detach modal_run.py\n"
    )

    call = run_all.spawn()
    print(f"Spawned remote job: {call.object_id}")
    print("Monitor progress in the Modal dashboard (Logs tab).")
    print(
        f"\nWhen finished, download with:\n"
        f"  modal run modal_run.py -- --download-only\n"
    )

    if not wait:
        print("Not waiting locally (use --wait to block until done).")
        return

    try:
        import json
        summary = call.get()
        print("\nRemote job completed.")
        print(json.dumps(summary, indent=2, default=str))
        print("\nPulling artifacts...")
        download_results()
    except KeyboardInterrupt:
        print("\nLocal wait interrupted — remote job still running on Modal.")
        print("  modal run modal_run.py -- --download-only")
