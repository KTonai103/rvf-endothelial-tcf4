#!/usr/bin/env python3
"""
A1: Storey's π₁ per cell type with 95% bootstrap CIs (B = 1,000)

Used for Figure 1F (π₁ and its 95% bootstrap CI for each cell type, human and mouse;
Expanded Methods S2.6).

Input:
  results_celltype_screening/{human,mouse_PAB,mouse_TAC}_DE_<cell type>.csv
  (per-cell-type DE tables written by Nb12_CellType_Screening.py: PyDESeq2 Wald test for
  human, Wilcoxon rank-sum test for mouse; PAB-vs-TAC tables are skipped)

Method:
  For each dataset × cell type, π₁ = 1 − min over λ of π̂₀(λ) (λ = 0.05–0.95, step 0.05)
  on the unadjusted p-values; cell types with fewer than 20 p-values are skipped.
  The 95% CI is the 2.5th–97.5th percentile of π₁ over 1,000 bootstrap resamples of
  genes (seed 42).

Outputs:
  results_celltype_screening/pi1_bootstrap_CI.csv
      π₁, CI, number of genes, number of genes at unadjusted P < 0.05, median |log2FC|.
      The Figure 1F panels are drawn from the pi1, ci_lo and ci_hi columns by a plotting
      script that is not included.
  figures/A1_pi1_bootstrap_CI.pdf  (overview plot of the same values)

Not reported in the manuscript: the Spearman correlations of π₁ with the number of genes at
unadjusted P < 0.05 and with the median |log2FC|, printed at the end of the run.

Run (environment scrna-main-2026Feb), after Nb12_CellType_Screening.py:
  python 03_downstream/A1_Pi1_Bootstrap_CI.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# ── Paths ──
BASE = Path("/path/to/RVFailure_scRNA_TCF4/reconstruction")
SCREENING = BASE / "results_celltype_screening"
FIGDIR = BASE / "figures"

B = 1000  # bootstrap iterations
SEED = 42
CI_LO, CI_HI = 2.5, 97.5  # 95% CI

# ── π₁ estimator: 1 − min over λ of π̂₀(λ), clipped to [0, 1] (Expanded Methods S2.6) ──
def estimate_pi1(pvals, lambda_range=np.arange(0.05, 0.96, 0.05)):
    pvals = np.asarray(pvals, dtype=float)
    pvals = pvals[~np.isnan(pvals)]
    if len(pvals) < 20:
        return np.nan
    m = len(pvals)
    pi0_hat = np.array([np.sum(pvals > lam) / (m * (1 - lam)) for lam in lambda_range])
    pi0 = np.clip(np.min(pi0_hat), 0.0, 1.0)
    return 1.0 - pi0

# ── Load p-values from saved DE results ──
def load_pvalues(model, cell_type):
    """Load p-values from DE result CSV."""
    ct_safe = cell_type.replace("/", "_").replace(" ", "_")
    path = SCREENING / f"{model}_DE_{ct_safe}.csv"
    if not path.exists():
        return None, None, None
    df = pd.read_csv(path, index_col=0)
    # Determine p-value and LFC columns
    if "pvalue" in df.columns:  # Human (PyDESeq2)
        pcol, lfccol = "pvalue", "log2FoldChange"
    elif "pvals" in df.columns:  # Mouse (scanpy Wilcoxon)
        pcol, lfccol = "pvals", "logfoldchanges"
    else:
        return None, None, None
    pvals = df[pcol].dropna().values.astype(float)
    lfc = df[lfccol].dropna().values.astype(float) if lfccol in df.columns else None
    return pvals, lfc, df

# ── Bootstrap CI ──
def bootstrap_pi1(pvals, B=1000, seed=42):
    """Bootstrap resample p-values B times, compute π₁ each time."""
    rng = np.random.default_rng(seed)
    n = len(pvals)
    if n < 20:
        return np.nan, np.nan, np.nan, []
    pi1_boot = np.empty(B)
    for i in range(B):
        idx = rng.integers(0, n, size=n)
        pi1_boot[i] = estimate_pi1(pvals[idx])
    point = estimate_pi1(pvals)
    lo = np.nanpercentile(pi1_boot, CI_LO)
    hi = np.nanpercentile(pi1_boot, CI_HI)
    return point, lo, hi, pi1_boot

# ── Discover cell types per model ──
def discover_models_and_celltypes():
    """Scan DE result files to find all model × cell_type combinations."""
    entries = []
    for f in sorted(SCREENING.glob("*_DE_*.csv")):
        name = f.stem  # e.g. "human_DE_Endothelial_Cells"
        # Parse model and cell type
        if name.startswith("human_DE_"):
            model = "human"
            ct = name[len("human_DE_"):].replace("_", " ")
        elif name.startswith("mouse_PAB_DE_"):
            model = "mouse_PAB"
            ct = name[len("mouse_PAB_DE_"):].replace("_", " ")
        elif name.startswith("mouse_TAC_DE_"):
            model = "mouse_TAC"
            ct = name[len("mouse_TAC_DE_"):].replace("_", " ")
        elif name.startswith("pab_vs_tac_DE_"):
            continue  # skip cross-model comparison
        else:
            continue
        entries.append((model, ct))
    return entries

# ── Main ──
print("=== A-1: π₁ Bootstrap CI (B=1000) ===\n")

entries = discover_models_and_celltypes()
print(f"Found {len(entries)} model × cell_type combinations\n")

results = []
for model, ct in entries:
    pvals, lfc, df = load_pvalues(model, ct)
    if pvals is None or len(pvals) < 20:
        print(f"  {model} / {ct}: SKIP (insufficient p-values)")
        results.append({
            "model": model, "cell_type": ct,
            "n_genes": 0 if pvals is None else len(pvals),
            "pi1": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "ci_width": np.nan,
            "n_sig_005": 0, "median_abs_lfc": np.nan
        })
        continue

    point, lo, hi, boot_dist = bootstrap_pi1(pvals, B=B, seed=SEED)
    n_sig = np.sum(pvals < 0.05) if len(pvals) > 0 else 0
    med_lfc = np.median(np.abs(lfc)) if lfc is not None and len(lfc) > 0 else np.nan

    ci_w = hi - lo
    print(f"  {model:>10} / {ct:<30}  π₁ = {point:.3f}  [{lo:.3f}, {hi:.3f}]  (width {ci_w:.3f})  n={len(pvals)}")

    results.append({
        "model": model, "cell_type": ct,
        "n_genes": len(pvals),
        "pi1": point, "ci_lo": lo, "ci_hi": hi, "ci_width": ci_w,
        "n_sig_005": int(n_sig),
        "median_abs_lfc": med_lfc
    })

df_res = pd.DataFrame(results)

# ── Save CSV ──
csv_path = SCREENING / "pi1_bootstrap_CI.csv"
df_res.to_csv(csv_path, index=False)
print(f"\nSaved: {csv_path}")

# ── Summary per model ──
for model_name, model_label in [("human", "Human"), ("mouse_PAB", "Mouse PAB"), ("mouse_TAC", "Mouse TAC")]:
    sub = df_res[df_res["model"] == model_name].dropna(subset=["pi1"]).sort_values("pi1", ascending=False)
    print(f"\n--- {model_label} ---")
    print(f"{'Cell Type':<35} {'π₁':>6} {'95% CI':>18} {'Width':>7} {'n_genes':>8}")
    for _, row in sub.iterrows():
        print(f"  {row['cell_type']:<33} {row['pi1']:>6.3f}  [{row['ci_lo']:.3f}, {row['ci_hi']:.3f}]  {row['ci_width']:>6.3f}  {int(row['n_genes']):>7}")

# ── π₁ vs number of genes at unadjusted P < 0.05 and vs median |log2FC| ──
# (Spearman correlations across cell types; not reported in the manuscript)
print("\n=== Validation: π₁ correlations ===")
from scipy.stats import spearmanr

for model_name in ["human", "mouse_PAB", "mouse_TAC"]:
    sub = df_res[(df_res["model"] == model_name) & df_res["pi1"].notna()].copy()
    if len(sub) < 4:
        continue
    # π₁ vs DEG count
    rho_deg, p_deg = spearmanr(sub["pi1"], sub["n_sig_005"])
    # π₁ vs median|LFC|
    sub_lfc = sub.dropna(subset=["median_abs_lfc"])
    if len(sub_lfc) >= 4:
        rho_lfc, p_lfc = spearmanr(sub_lfc["pi1"], sub_lfc["median_abs_lfc"])
    else:
        rho_lfc, p_lfc = np.nan, np.nan
    print(f"  {model_name}: π₁ vs DEG_count: ρ={rho_deg:.3f} (p={p_deg:.3f}), π₁ vs med|LFC|: ρ={rho_lfc:.3f} (p={p_lfc:.3f})")

# ── Figure: π₁ with CI, 3-panel overview (the Figure 1F panels are drawn from the CSV) ──
fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))

model_configs = [
    ("human", "Human RVF\n(Reduced vs Preserved)", "#2e7d32"),
    ("mouse_PAB", "Mouse PAB\n(RV pressure overload vs Sham)", "#c62828"),
    ("mouse_TAC", "Mouse TAC\n(LV pressure overload vs Sham)", "#1565c0"),
]

for ax, (model_name, title, color) in zip(axes, model_configs):
    sub = df_res[(df_res["model"] == model_name) & df_res["pi1"].notna()].copy()
    sub = sub.sort_values("pi1", ascending=True)

    y_pos = np.arange(len(sub))
    bars = ax.barh(y_pos, sub["pi1"].values, color=color, alpha=0.7, height=0.6, zorder=3)

    # Error bars (CI)
    ci_lo = sub["ci_lo"].values
    ci_hi = sub["ci_hi"].values
    xerr_lo = sub["pi1"].values - ci_lo
    xerr_hi = ci_hi - sub["pi1"].values
    ax.errorbar(sub["pi1"].values, y_pos, xerr=[xerr_lo, xerr_hi],
                fmt="none", ecolor="black", elinewidth=1.0, capsize=3, zorder=4)

    # Highlight EC
    for i, (_, row) in enumerate(sub.iterrows()):
        if "Endothelial" in row["cell_type"] and "Lymphatic" not in row["cell_type"]:
            bars[i].set_edgecolor("black")
            bars[i].set_linewidth(2)
            bars[i].set_alpha(1.0)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(sub["cell_type"].values, fontsize=8)
    ax.set_xlabel("π₁ (proportion of true positives)", fontsize=9)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlim(-0.05, 1.05)
    ax.axvline(x=0, color="gray", linewidth=0.5, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

fig.suptitle("Cell Type Disease Responsiveness — π₁ with 95% Bootstrap CI (B=1000)",
             fontsize=12, fontweight="bold", y=1.02)
plt.tight_layout()

fig_path = FIGDIR / "A1_pi1_bootstrap_CI.pdf"
fig.savefig(fig_path, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"\nSaved: {fig_path}")

print("\nDone.")
