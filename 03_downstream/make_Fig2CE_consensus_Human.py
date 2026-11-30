#!/usr/bin/env python
"""Fig 2C / 2E — human TCF4(+) regulon activity on the multi-seed consensus AUCell
(Vascular EC pool, 7,220 cells).

Computes the values reported in Results 3.2 for Figure 2C (cell-level Cohen's d, Reduced vs
Preserved) and Figure 2E (exact two-sided Mann–Whitney U test on the per-patient means), and the
Figure 2E effect sizes of Expanded Methods S2.11 (Cliff's delta, point estimate; Hedges' g with a
BCa bootstrap 95% CI, B = 10,000, seed 42); also draws the two panels.
Consensus AUCell = per-cell mean AUCell over the seeds (of five) that reconstructed TCF4(+)
(Methods 2.7; the same definition as Figures 2B and 4D).

Inputs : reconstruction/pySCENIC_2026May2nd20260514/results_scenic_human_vascular_seed{0..4}/auc_matrix.csv
         reconstruction/h5ad/04_vascularEC/human_RVF_EC_for_scenic.h5ad (obs: condition, sample)
Outputs: reconstruction/figures/Fig2/Fig2_C_AUCell_Human.pdf
         reconstruction/figures/Fig2/Fig2_E_patient_AUCell.pdf
         reconstruction/results_additional/A3b_human_patient_consensusAUCell_2026-09-23.csv

Run: ~/miniforge3/envs/scrna-main-2026Feb/bin/python make_Fig2CE_consensus_Human.py
"""
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_style import apply_style, panel_figsize, save_panel  # noqa: E402
from Nb14_utils import format_pvalue  # noqa: E402

apply_style()  # AHA style (all text >= 8 pt; no bbox tight)
# Gene symbols are written as $\mathsf{...}$ and \mathsf is mapped to Arial Italic: mathtext's
# \it / \mathit italicize letters only and keep digits upright, so $\it{TCF4}$ would be drawn
# as italic "TCF" + upright "4".
plt.rcParams['mathtext.sf'] = 'Arial:italic'

BASE = Path("/path/to/RVFailure_scRNA_TCF4")
SCENIC = BASE / "reconstruction" / "pySCENIC_2026May2nd20260514"
H5AD = BASE / "reconstruction" / "h5ad" / "04_vascularEC" / "human_RVF_EC_for_scenic.h5ad"
FIG2 = BASE / "reconstruction" / "figures" / "Fig2"
CSV_OUT = BASE / "reconstruction" / "results_additional" / "A3b_human_patient_consensusAUCell_2026-09-23.csv"

REGULON = "TCF4(+)"
CTRL, DIS = "Preserved", "Reduced"
CTRL_COLOR, DIS_COLOR = "#4292C6", "#E64B35"   # same as Figures 2B and 2D
YLABEL = r"$\mathsf{TCF4}$(+) regulon AUCell"


def consensus_aucell():
    """Per-cell mean AUCell over the seeds in which TCF4(+) was reconstructed."""
    series = []
    for s in range(5):
        path = SCENIC / f"results_scenic_human_vascular_seed{s}" / "auc_matrix.csv"
        auc = pd.read_csv(path, index_col=0)
        if REGULON in auc.columns:
            series.append(auc[REGULON])
    df = pd.concat(series, axis=1)
    print(f"  {REGULON} reconstructed in {df.shape[1]}/5 seeds; n_cells = {df.shape[0]:,}")
    return df.mean(axis=1)


def cohen_d(ctrl, dis):
    na, nb = len(dis), len(ctrl)
    pooled = np.sqrt(((na - 1) * np.var(dis, ddof=1) + (nb - 1) * np.var(ctrl, ddof=1))
                     / (na + nb - 2))
    return (np.mean(dis) - np.mean(ctrl)) / pooled


def hedges_g(ctrl, dis):
    n1, n2 = len(ctrl), len(dis)
    sp = np.sqrt(((n1 - 1) * np.var(ctrl, ddof=1) + (n2 - 1) * np.var(dis, ddof=1))
                 / (n1 + n2 - 2))
    return (1 - 3 / (4 * (n1 + n2) - 9)) * (np.mean(dis) - np.mean(ctrl)) / sp


def panel_C(ctrl_vals, dis_vals):
    """Violin with median and interquartile range, drawn as the mouse panels of Figure 2B."""
    fig, ax = plt.subplots(figsize=panel_figsize("Fig2/Fig2_C_AUCell_Human.pdf"))
    parts = ax.violinplot([ctrl_vals, dis_vals], positions=[0, 1],
                          showmeans=False, showmedians=False, showextrema=False)
    for i, pc in enumerate(parts["bodies"]):
        pc.set_facecolor(CTRL_COLOR if i == 0 else DIS_COLOR)
        pc.set_alpha(0.7)
        pc.set_edgecolor("none")
    for i, vals in enumerate([ctrl_vals, dis_vals]):
        q1, med, q3 = np.percentile(vals, [25, 50, 75])
        ax.vlines(i, q1, q3, color="black", linewidth=1.5)
        ax.scatter(i, med, color="white", s=15, zorder=5, edgecolors="black", linewidth=0.5)

    d_val = cohen_d(ctrl_vals, dis_vals)
    all_vals = np.concatenate([ctrl_vals, dis_vals])
    ymax, ymin = float(np.max(all_vals)), float(np.min(all_vals))
    span = ymax - ymin
    bracket_y = ymax + span * 0.06
    ax.plot([0, 0, 1, 1], [bracket_y, bracket_y + span * 0.03, bracket_y + span * 0.03, bracket_y],
            lw=0.8, color="black")
    ax.text(0.5, bracket_y + span * 0.05, rf"$\it{{d}}$ = {d_val:+.2f}",
            ha="center", va="bottom", fontsize=8)
    ax.set_ylim(ymin - span * 0.05, bracket_y + span * 0.28)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"{CTRL}\n(n={len(ctrl_vals):,})", f"{DIS}\n(n={len(dis_vals):,})"],
                       fontsize=8)
    ax.set_ylabel(YLABEL, fontsize=8)
    ax.tick_params(axis="y", labelsize=8, length=2)
    save_panel(fig, str(FIG2 / "Fig2_C_AUCell_Human.pdf"))
    return d_val


def panel_E(pat):
    """Per-patient means (points) with group means (lines) and the exact Mann–Whitney P."""
    preserved = pat.loc[pat["condition"] == CTRL, "mean_consensus_AUCell"].values
    reduced = pat.loc[pat["condition"] == DIS, "mean_consensus_AUCell"].values
    p_val = stats.mannwhitneyu(reduced, preserved, alternative="two-sided", method="exact").pvalue

    fig, ax = plt.subplots(figsize=panel_figsize("Fig2/Fig2_E_patient_AUCell.pdf"))
    for i, (vals, color) in enumerate([(preserved, CTRL_COLOR), (reduced, DIS_COLOR)]):
        jitter = np.random.default_rng(42).uniform(-0.15, 0.15, len(vals))
        ax.scatter(np.full(len(vals), i) + jitter, vals, color=color, s=40, alpha=0.8,
                   edgecolors="black", linewidth=0.5, zorder=5)
        ax.plot([i - 0.25, i + 0.25], [np.mean(vals)] * 2, color="black", linewidth=1.5, zorder=6)
    ymax = max(np.max(preserved), np.max(reduced))
    bracket_y = ymax * 1.05
    ax.plot([0, 0, 1, 1], [bracket_y, bracket_y + ymax * 0.03, bracket_y + ymax * 0.03, bracket_y],
            lw=0.8, color="black")
    ax.text(0.5, bracket_y + ymax * 0.05, format_pvalue(p_val), ha="center", va="bottom", fontsize=8)
    ax.set_ylim(None, bracket_y + ymax * 0.20)
    ax.set_xlim(-0.75, 1.75)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"{CTRL}\n(n={len(preserved)})", f"{DIS}\n(n={len(reduced)})"], fontsize=8)
    # One line: a two-line label narrows the axes and the Preserved / Reduced tick labels touch
    ax.set_ylabel("Mean " + YLABEL, fontsize=8)
    ax.tick_params(axis="y", labelsize=8, length=2)
    save_panel(fig, str(FIG2 / "Fig2_E_patient_AUCell.pdf"))
    return preserved, reduced, p_val


def main():
    import anndata as ad
    obs = ad.read_h5ad(H5AD, backed="r").obs[["condition", "sample"]].copy()
    cons = consensus_aucell().reindex(obs.index)
    assert cons.notna().all(), "consensus AUCell missing for some pool cells"

    ctrl_vals = cons[obs["condition"] == CTRL].values
    dis_vals = cons[obs["condition"] == DIS].values
    d_val = panel_C(ctrl_vals, dis_vals)
    print(f"  Fig 2C: {CTRL} n={len(ctrl_vals):,} / {DIS} n={len(dis_vals):,}; Cohen's d = {d_val:+.4f}")

    pat = (pd.DataFrame({"auc": cons, "sample": obs["sample"], "condition": obs["condition"]})
           .groupby("sample").agg(mean_consensus_AUCell=("auc", "mean"),
                                  condition=("condition", "first"), n_cells=("auc", "size"))
           .reset_index())
    pat.to_csv(CSV_OUT, index=False)
    print(pat.to_string(index=False))
    preserved, reduced, p_val = panel_E(pat)

    g = hedges_g(preserved, reduced)
    boot = stats.bootstrap((reduced, preserved),
                           lambda r, p, axis=-1: hedges_g_vec(p, r, axis),
                           n_resamples=10000, method="BCa", vectorized=True,
                           random_state=np.random.default_rng(42))
    cliff = np.mean([np.sign(r - p) for r in reduced for p in preserved])
    print(f"  Fig 2E: exact MWU P = {p_val:.4f}; Cliff's delta = {cliff:.2f}; "
          f"Hedges' g = {g:.3f} (BCa 95% CI {boot.confidence_interval.low:.2f}–"
          f"{boot.confidence_interval.high:.2f}; B = 10,000, seed 42)")


def hedges_g_vec(ctrl, dis, axis=-1):
    n1, n2 = ctrl.shape[axis], dis.shape[axis]
    sp = np.sqrt(((n1 - 1) * np.var(ctrl, ddof=1, axis=axis)
                  + (n2 - 1) * np.var(dis, ddof=1, axis=axis)) / (n1 + n2 - 2))
    return (1 - 3 / (4 * (n1 + n2) - 9)) * (np.mean(dis, axis=axis) - np.mean(ctrl, axis=axis)) / sp


if __name__ == "__main__":
    main()
