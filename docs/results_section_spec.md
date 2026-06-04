# Results section — writer spec (for Claude / co-author)

Use this with `numbers.md` (repo root) for pre-aggregated means ± std; use parquets only if you need a single cell or a plot not already exported.

---

## 6.1 Synthetic IRT DGP (~0.5–0.6 page + figures)

**Story:** Under a **1D IRT ground truth**, who recovers abilities / items / calibration / rankings best as **ρ** and **missingness** change?

**Figures (main paper, per your outline):**
- `figures/fig1_ability_rmse_vs_density_irt.pdf` (+ `.png`)
- `figures/fig3_nll_ece_bars_irt.pdf` (two panels: NLL, ECE)
- `figures/fig5_kendall_tau_ci_irt.pdf`

**Optional in main if space:** `figures/fig2_item_rmse_vs_density_irt.pdf` — otherwise appendix.

**Data source:** `results/synthetic_irt/summary.parquet` (225 rows; one row per run).

**Key columns:**

| Column | Meaning |
|--------|--------|
| `density` | ρ ∈ {0.1, 0.3, 0.5} |
| `mechanism` | `mcar`, `mar_topic`, `mnar_ability` |
| `estimator` | `1PL`, `2PL`, `MIRT`, `MC`, `Hybrid` |
| `seed` | 0–4 |
| `ability_rmse` | vs ground-truth θ (scalar alignment for 1D; Procrustes for MIRT) |
| `item_b_rmse` | vs ground-truth item difficulty **b** |
| `item_a_rmse` | vs **a** when shapes match; else NaN for some cells |
| `test_nll`, `test_brier`, `test_ece` | held-out test split |
| `kendall_tau`, `spearman_rho` | vs ground-truth ability ranking |
| `kendall_ci_lower`, `kendall_ci_upper` | bootstrap CIs (200 resamples) |

**Aggregates:** group by (`density`, `mechanism`, `estimator`) → mean ± std over `seed`.

**Narrative hooks (verify in `numbers.md`):**
- **NLL / calibration:** 1PL typically lowest NLL across ρ and mechanisms; MIRT often high NLL / ECE on sparse IRT data.
- **Ability RMSE:** 1PL best or competitive; MIRT poor RMSE (rotation / misspec vs 1D truth).
- **Kendall τ:** 1PL strong; MIRT weak or unstable (sign can flip by cell).
- **MNAR-ability** (`mnar_ability`): hardest regime; contrast MCAR vs MAR-topic vs MNAR within same ρ.

**Individual run files (if needed):** `results/synthetic_irt/*.parquet` — same schema as summary rows.

---

## 6.2 Synthetic lowrank DGP (~0.5–0.6 page + figures)

**Story:** Ground truth is **rank-5** `σ(UVᵀ)` with **no** item intercept. Same estimator grid as IRT. Expect **different** ordering vs IRT-DGP (e.g. MC / low-rank methods relatively more competitive on NLL at some ρ; 1PL still simple baseline).

**Figures (main):**
- `figures/fig3_nll_ece_bars_lowrank.pdf` — **primary cross-DGP contrast** with IRT fig3.
- Optionally: `fig1_ability_rmse_vs_density_lowrank`, `fig5_kendall_tau_ci_lowrank` (main if space; else appendix).

**Data source:** `results/synthetic_lowrank/summary.parquet` (225 rows).

**Same columns as 6.1.** Ground-truth **θ** is 5D (stored as matrix); scalar estimators use **PCA-1 alignment** for RMSE / ranking metrics in code — worth one sentence in text so reviewers don’t think you’re comparing incompatible dimensions naively.

**Narrative hooks:**
- At **ρ=0.5, MCAR**, compare **all five** `test_nll` means (headline list in `numbers.md`).
- Lowrank: Kendall τ often near 0 or noisy for non-MIRT estimators (inherent unidentifiability of scalar vs rank-5).

---

## 6.3 Active selection (~0.25–0.35 page + one figure)

**Story:** Random vs Fisher acquisition on **synthetic MCAR**; outcome = **ability RMSE** vs **number of observed entries**.

**Figure:** `figures/fig6_active_learning_curves.pdf`

**Data source:** `results/active/active_results.parquet`

**Key columns:**

| Column | Meaning |
|--------|--------|
| `policy` | `random` or `fisher` |
| `n_observed` | budget along curve (note: may not hit exactly 500/1000/2000 — see `numbers.md`) |
| `ability_rmse` | vs synthetic ground truth after each acquisition step |
| `step`, `elapsed_sec` | diagnostics |

**Headline for abstract:** at **n_observed = 2000**, compare random vs Fisher RMSE (`numbers.md`).

**Caveat for text:** Fisher underperformed random in this run — tie to **§7.4** (CAT / noisy Fisher / local minima); don’t over-claim without pointing to implementation.

---

## 6.4 Metabench external validity (~0.5–0.7 page + figures)

### 6.4a Fully observed ARC (Zenodo)

**Story:** Real **500 × 1172** binary ARC matrix (models × items), **fully observed** before any artificial mask. No ground-truth θ — report **NLL, ECE, Kendall τ vs full-data ranking** (ranking = sort by row mean accuracy on full ARC).

**Figure:** `figures/fig7_metabench.pdf`

**Data source:** `results/metabench/arc_results.parquet`  
Rows: 5 estimators × **3 seeds** (split RNG); aggregate mean ± std over `seed`.

**Columns:**

| Column | Meaning |
|--------|--------|
| `estimator` | 1PL / 2PL / MIRT / MC / Hybrid |
| `test_nll`, `test_brier`, `test_ece` | held-out metrics |
| `kendall_tau_vs_full` | vs full-matrix row-mean ranking |
| `kendall_ci_lower`, `kendall_ci_upper` | bootstrap CIs |

**Headline pattern:** **MIRT** best **NLL**; **1PL** best **τ** vs full-data ranking; MIRT τ can be **negative** (scalar projection of multidimensional θ misaligned with raw-accuracy ranking).

### 6.4b Sparsified ARC (matched grid to synthetic)

**Story:** Same ARC matrix, then **MCAR**, **MAR-by-difficulty** (quintile bins of item mean correctness as topic proxy), **MNAR-by-ability** (row mean accuracy as θ proxy, item mean as difficulty proxy in `mnar_ability_mask`). ρ ∈ {0.1, 0.3, 0.5}, 5 seeds, 5 estimators → **225** runs. **Same τ reference** as fully observed: full-data row-mean ranking computed once from dense ARC.

**Figures:**
- `figures/fig8_metabench_sparsified_nll.pdf` (NLL vs ρ, 3 panels by mechanism)
- `figures/fig9_metabench_sparsified_tau.pdf` (Kendall τ + CIs vs ρ)

**Data source:** `results/metabench_sparsified/arc_grid.parquet` (225 rows).

**Columns:**

| Column | Meaning |
|--------|--------|
| `density`, `mechanism`, `estimator`, `seed` | grid |
| `mechanism` values | `mcar`, `mar_difficulty`, `mnar_ability` (**not** `mar_topic`) |
| `test_nll`, `test_ece` | held-out |
| `kendall_tau`, `kendall_ci_lower`, `kendall_ci_upper` | vs **same** full-data ranking |

**Aggregate block for prose:** overall mean ± std by `estimator` (all ρ × mechanisms) — table at bottom of `numbers.md` under “ARC sparsified … Overall”.

**Cross-experiment sentence:** Compare **synthetic IRT MCAR** NLL at ρ=0.1 vs **ARC sparsified MCAR** at ρ=0.1 (same estimators) — use `numbers.md` “Comparison” style bullets or pull from two summary tables.

---

## Main vs appendix (figure budget)

**Recommended MAIN (7 fig files):**  
fig1_irt, fig3_irt, fig5_irt, fig3_lowrank, fig6, fig7, fig8.

**Recommended APPENDIX:**  
fig2_irt, fig1_lowrank, fig2_lowrank, fig5_lowrank, fig9 (or swap fig9 into main if τ story is central — your call).

---

## One-file cheat sheet for the writer

**Path:** `numbers.md` (repo root)

Contains: headline bullets + full markdown tables (mean ± std) for synthetic IRT, synthetic lowrank, ARC full, ARC sparsified (including overall), active selection (with closest-budget footnote).

---

## Hypotheses pointer (for Results cross-refs only)

Pre-registered H1–H3 live in the course pre-analysis plan PDF in-repo; **Results** should state support / contradiction with **one sentence each** and defer nuance to **Discussion §7.3**. Your outline already assumes: H1 confirmed, H2/H3 inverted — **still verify** against `numbers.md` before locking wording.

---

## Phrasing guardrails (Results-only)

- Say **“MAR-by-difficulty (proxy for MAR-by-topic)”** for ARC sparsified, not “MAR-topic.”
- Say **“fully observed before sparsification”** for ARC; artificial masks are for **matched-density** comparison to synthetic grid, not a claim about natural sparsity on Zenodo ARC.
- **MIRT τ on Metabench:** interpret cautiously (identifiability / projection); point to Discussion.

---

## File checklist

| Artifact | Path |
|----------|------|
| Synthetic IRT summary | `results/synthetic_irt/summary.parquet` |
| Synthetic lowrank summary | `results/synthetic_lowrank/summary.parquet` |
| Active curves | `results/active/active_results.parquet` |
| ARC full | `results/metabench/arc_results.parquet` |
| ARC sparsified grid | `results/metabench_sparsified/arc_grid.parquet` |
| Writer tables | `numbers.md` |
| Figures dir | `figures/` (names as above) |
