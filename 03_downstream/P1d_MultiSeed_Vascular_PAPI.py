#!/usr/bin/env python3
"""
P1d — Multi-seed Vascular-EC consensus TCF4(+) AUCell vs on-LVAD PAPI correlation, with the
leave-one-out sensitivity analysis of Supplemental Table S5B (Expanded Methods S2.8).

Cell pool: Vascular EC (capillary + arterial + venous; 7,220 cells)
AUCell source: pySCENIC_2026May2nd20260514/results_scenic_human_vascular_seed{1,2,3,4}/auc_matrix.csv
               (the 4 of 5 GRNBoost2 seeds in which the TCF4(+) regulon was retained)
Consensus AUCell: cell-level mean across the 4 TCF4-detecting seeds
Patient-level summary: mean of the consensus AUCell over the patient's Vascular EC cells (primary)
                       median is also computed (secondary)

Computes, for the 8 patients:
  - Spearman rho (with Fisher-z 95% CI) and Pearson r between PAPI and three patient-level
    summaries: mean (primary), median, and % of cells above the global Q75 of the consensus AUCell;
  - leave-one-out on the primary summary: Spearman rho on n = 7 with Fisher-z 95% CIs
    (SE = 1/sqrt(n - 3)); Supplemental Table S5B.
The median and %-above-Q75 summaries and the Pearson correlations are not reported in the manuscript.

Outputs
-------
  results_phase1_papi/P1d_MultiSeed_Vascular_patient_summary.csv
  results_phase1_papi/P1d_MultiSeed_Vascular_main_correlation.csv
  results_phase1_papi/P1d_MultiSeed_Vascular_LOO.csv
  figures/P1d_MultiSeed_Vascular_PAPI_scatter.pdf (and a .png copy in results_phase1_papi/):
    PAPI vs the primary summary, and the cell-level distribution per patient
"""
from __future__ import annotations
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

import clinical_loader as cl

warnings.filterwarnings("ignore")
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["pdf.fonttype"] = 42

BASE = Path("/path/to/RVFailure_scRNA_TCF4/reconstruction")
SCENIC_ROOT = BASE / "pySCENIC_2026May2nd20260514"
TCF4_SEEDS = [1, 2, 3, 4]  # human Vascular seeds where TCF4(+) was detected
FIG_DIR = BASE / "figures"
RES = BASE / "results_phase1_papi"
RES.mkdir(exist_ok=True)


def fisher_ci(rho: float, n: int) -> tuple[float, float, float]:
    rho_safe = max(min(rho, 1 - 1e-12), -1 + 1e-12)
    z = 0.5 * np.log((1 + rho_safe) / (1 - rho_safe))
    if n - 3 <= 0:
        return z, np.nan, np.nan
    se = 1.0 / np.sqrt(n - 3)
    return float(z), float(np.tanh(z - 1.959963984540054 * se)), float(np.tanh(z + 1.959963984540054 * se))


def load_consensus_aucell() -> pd.DataFrame:
    """Return DataFrame (cells x ['seed1','seed2','seed3','seed4','consensus','patient_id'])."""
    series = {}
    for s in TCF4_SEEDS:
        path = SCENIC_ROOT / f"results_scenic_human_vascular_seed{s}" / "auc_matrix.csv"
        df = pd.read_csv(path, index_col=0)
        if "TCF4(+)" not in df.columns:
            raise RuntimeError(f"seed {s} unexpectedly missing TCF4(+)")
        series[f"seed{s}"] = df["TCF4(+)"]
    cells = set.intersection(*[set(v.index) for v in series.values()])
    cells = sorted(cells)
    df = pd.DataFrame({k: v.reindex(cells).values for k, v in series.items()}, index=cells)
    df["consensus"] = df[[f"seed{s}" for s in TCF4_SEEDS]].mean(axis=1)
    df["patient_id"] = pd.Series(cells).str.extract(r"hRVF_(P\d|R\d)")[0].values
    return df


def main() -> None:
    print(f"Loading Vascular-EC multi-seed AUCell (seeds {TCF4_SEEDS}, TCF4(+) detected)...")
    aucell = load_consensus_aucell()
    n_cells = len(aucell)
    print(f"  Cells in {len(TCF4_SEEDS)}-seed intersection: {n_cells}")
    papi = cl.get_papi_dict()

    # Patient-level summary
    summary_rows = []
    for pid in cl.PATIENT_ORDER:
        sub = aucell[aucell["patient_id"] == pid]
        consensus = sub["consensus"]
        row = {
            "patient_id": pid,
            "condition": cl.CONDITION[pid],
            "papi": papi[pid],
            "n_cells": len(sub),
            "tcf4_consensus_mean": float(consensus.mean()),
            "tcf4_consensus_median": float(consensus.median()),
            "tcf4_consensus_q75": float(consensus.quantile(0.75)),
            "tcf4_consensus_pct_above_global_q75":
                float((consensus > aucell["consensus"].quantile(0.75)).mean() * 100.0),
        }
        for s in TCF4_SEEDS:
            row[f"tcf4_seed{s}_patientmean"] = float(sub[f"seed{s}"].mean())
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows).set_index("patient_id")
    summary.to_csv(RES / "P1d_MultiSeed_Vascular_patient_summary.csv")
    print("\n--- Patient-level summary (PAPI ascending) ---")
    print(summary.sort_values("papi").to_string())

    # Main correlations (primary = consensus mean)
    print("\n--- Main Spearman correlations ---")
    main_rows = []
    for col, label in [
        ("tcf4_consensus_mean", "consensus AUCell (cell-mean -> patient-mean)"),
        ("tcf4_consensus_median", "consensus AUCell (cell-mean -> patient-median)"),
        ("tcf4_consensus_pct_above_global_q75", "%cells > global Q75 (consensus)"),
    ]:
        y = summary[col].values
        x = summary["papi"].values
        rho, p = spearmanr(x, y)
        r, pp = pearsonr(x, y)
        z, lo, hi = fisher_ci(rho, n=len(summary))
        main_rows.append({"axis": label, "n": int(len(summary)),
                          "spearman_rho": rho, "spearman_p": p,
                          "pearson_r": r, "pearson_p": pp,
                          "fisher_z": z, "ci95_low": lo, "ci95_high": hi})
        print(f"  {label:55s}  rho={rho:+.4f}  p={p:.4f}  95%CI=[{lo:+.3f},{hi:+.3f}]")
    pd.DataFrame(main_rows).to_csv(RES / "P1d_MultiSeed_Vascular_main_correlation.csv", index=False)

    # LOO sensitivity (primary axis only)
    primary = "tcf4_consensus_mean"
    print(f"\n--- LOO sensitivity (primary axis = {primary}) ---")
    rows = []
    full_rho, full_p = spearmanr(summary["papi"], summary[primary])
    z_f, lo_f, hi_f = fisher_ci(full_rho, len(summary))
    rows.append({"iteration": "Full cohort (n=8)", "dropped_patient": "-", "dropped_papi": np.nan,
                 "n_remaining": int(len(summary)),
                 "spearman_rho": float(full_rho), "spearman_p": float(full_p),
                 "fisher_z": float(z_f), "ci95_low": float(lo_f), "ci95_high": float(hi_f)})
    for pid in summary.index:
        mask = summary.index != pid
        x7 = summary.loc[mask, "papi"].values
        y7 = summary.loc[mask, primary].values
        rho, p = spearmanr(x7, y7)
        z, lo, hi = fisher_ci(rho, int(mask.sum()))
        rows.append({"iteration": f"drop {pid}", "dropped_patient": pid,
                     "dropped_papi": float(summary.loc[pid, "papi"]),
                     "n_remaining": int(mask.sum()),
                     "spearman_rho": float(rho), "spearman_p": float(p),
                     "fisher_z": float(z), "ci95_low": float(lo), "ci95_high": float(hi)})
    loo = pd.DataFrame(rows)
    loo.to_csv(RES / "P1d_MultiSeed_Vascular_LOO.csv", index=False)
    print(loo.round(4).to_string(index=False))
    loo_only = loo.iloc[1:]
    print(f"\nLOO rho range: [{loo_only['spearman_rho'].min():+.3f}, {loo_only['spearman_rho'].max():+.3f}]")
    print(f"LOO rho mean:  {loo_only['spearman_rho'].mean():+.3f}")
    print(f"All LOO upper CIs < 0:  {bool((loo_only['ci95_high'] < 0).all())}")

    # --- Figure: scatter + violin ---
    print("\nPlotting scatter and per-patient violin...")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    s = summary.copy()
    x = s["papi"].values
    y = s[primary].values
    rho, p = spearmanr(x, y)
    r, pp = pearsonr(x, y)
    z, lo, hi = fisher_ci(rho, len(s))
    for pid, row in s.iterrows():
        c = cl.COLOR[row["condition"]]
        axes[0].scatter(row["papi"], row[primary], c=c, s=100, edgecolors="black", lw=0.5, zorder=3)
        axes[0].annotate(pid, (row["papi"], row[primary]), textcoords="offset points",
                         xytext=(6, 6), fontsize=8, color=c, fontweight="bold")
    zp = np.polyfit(x, y, 1); pp_line = np.poly1d(zp)
    xl = np.linspace(min(x) * 0.9, max(x) * 1.1, 60)
    axes[0].plot(xl, pp_line(xl), "--", color="gray", alpha=0.6, lw=1)
    axes[0].text(0.04, 0.96,
                 f"Spearman rho = {rho:.3f}\np = {p:.4f}\n95% CI [{lo:+.2f}, {hi:+.2f}]\nPearson r = {r:.3f} (p = {pp:.4f})",
                 transform=axes[0].transAxes, fontsize=8, va="top",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.6))
    axes[0].set_xlabel("PAPI (Pre-HTx, Excel)", fontsize=11)
    axes[0].set_ylabel("TCF4(+) AUCell - Vascular EC,\nmulti-seed consensus (mean of 4 TCF4-detecting seeds)", fontsize=10)
    axes[0].set_title(f"A. PAPI vs multi-seed TCF4 AUCell (Vascular EC, n = {len(s)})", fontsize=11, fontweight="bold")
    axes[0].legend(handles=[
        Line2D([0], [0], marker="o", color="w", markerfacecolor=cl.COLOR["Reduced"], markersize=8, label="Reduced RV"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=cl.COLOR["Preserved"], markersize=8, label="Preserved RV"),
    ], loc="lower left", fontsize=8)

    # Right panel: per-patient violin of consensus AUCell, ordered by PAPI
    pat_order = s.sort_values("papi").index.tolist()
    cell_data = [aucell.loc[aucell["patient_id"] == pid, "consensus"].values for pid in pat_order]
    vp = axes[1].violinplot(cell_data, positions=range(len(pat_order)), widths=0.7,
                            showmedians=True, showextrema=False)
    for body, pid in zip(vp["bodies"], pat_order):
        body.set_facecolor(cl.COLOR[cl.CONDITION[pid]]); body.set_alpha(0.7)
    vp["cmedians"].set_color("black"); vp["cmedians"].set_linewidth(1.5)
    axes[1].set_xticks(range(len(pat_order)))
    axes[1].set_xticklabels([f"{p}\n(PAPI={s.loc[p,'papi']:.2f})" for p in pat_order], fontsize=9)
    axes[1].set_ylabel("TCF4(+) AUCell (consensus, cell-level)", fontsize=10)
    axes[1].set_title("B. Cell-level distribution per patient (PAPI ascending)", fontsize=11, fontweight="bold")
    for tick, pid in zip(axes[1].get_xticklabels(), pat_order):
        tick.set_color(cl.COLOR[cl.CONDITION[pid]]); tick.set_fontweight("bold")
    plt.tight_layout()
    out_pdf = FIG_DIR / "P1d_MultiSeed_Vascular_PAPI_scatter.pdf"
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight")
    fig.savefig(RES / "P1d_MultiSeed_Vascular_PAPI_scatter.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {out_pdf}")

    print("\n[OK] P1d Vascular complete.")


if __name__ == "__main__":
    main()
