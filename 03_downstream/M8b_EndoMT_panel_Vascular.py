#!/usr/bin/env python
"""M8b — EndoMT marker panel in the Vascular EC pool of PAB, TAC and human RVF
(values of Supplemental Figure S7A–F).

For each cohort, reads the Vascular EC pool (`{cohort}_EC_for_scenic.h5ad`; capillary +
arterial + venous ECs, the cell pool of Figures 2C, 2E, 3F and 4D), log-normalizes the
counts (normalize_total 1e4, log1p) and computes, for 4 EC-identity markers and 13
EndoMT/mesenchymal markers (disease vs control, cell level): Hedges' g with a percentile
bootstrap 95% CI (1,000 resamples, seed 42), the fraction of cells with detectable
expression, the group means and a two-sided Mann–Whitney U P value (the Mann–Whitney P
values are not reported in the manuscript).

Outputs
- results_M8_endomt/M8b_endomt_summary_Vascular.csv  (per dataset × gene; read by
  common/make_Supp_S8_panels.py, which draws Supplemental Figure S7A–F)
- figures/M8b_EndoMT_panel_Vascular.pdf  (overview plot, 3 datasets × 2 marker classes)

Run: conda activate scrna-main-2026Feb && python M8b_EndoMT_panel_Vascular.py
"""
import os
import sys
import warnings
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams['font.family'] = 'Arial'
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
matplotlib.rcParams['mathtext.fontset'] = 'custom'
matplotlib.rcParams['mathtext.rm'] = 'Arial'
matplotlib.rcParams['mathtext.it'] = 'Arial:italic'
matplotlib.rcParams['mathtext.bf'] = 'Arial:bold'
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path
from scipy import stats

warnings.filterwarnings("ignore")
sc.settings.verbosity = 1

BASE = "/path/to/RVFailure_scRNA_TCF4/reconstruction"
RESULTS_DIR = f"{BASE}/results_M8_endomt"
FIG_DIR = f"{BASE}/figures"
QA_DIR = f"{BASE}/figures_qa"
os.makedirs(RESULTS_DIR, exist_ok=True)

# Text-overlap check run on the plot before it is saved (common/qa_figure_overlap.py)
sys.path.insert(0, str(Path(__file__).parent))
from qa_figure_overlap import verify_no_text_overlap  # noqa: E402

DATASETS = [
    dict(tag="PAB",
         path=f"{BASE}/h5ad/04_vascularEC/mouse_PAB_EC_for_scenic.h5ad",
         species="mouse", disease="PAB", control="Sham"),
    dict(tag="TAC",
         path=f"{BASE}/h5ad/04_vascularEC/mouse_TAC_EC_for_scenic.h5ad",
         species="mouse", disease="TAC", control="Sham"),
    dict(tag="Human",
         path=f"{BASE}/h5ad/04_vascularEC/human_RVF_EC_for_scenic.h5ad",
         species="human", disease="Reduced", control="Preserved"),
]

EC_MARKERS_MOUSE = ["Pecam1", "Cdh5", "Kdr", "Cldn5"]
EC_MARKERS_HUMAN = ["PECAM1", "CDH5", "KDR", "CLDN5"]
EMT_MARKERS_MOUSE = ["Acta2", "Tagln", "Cnn1", "S100a4", "Col1a1", "Fn1",
                     "Snai1", "Snai2", "Zeb1", "Zeb2", "Twist1", "Vim", "Cdh2"]
EMT_MARKERS_HUMAN = ["ACTA2", "TAGLN", "CNN1", "S100A4", "COL1A1", "FN1",
                     "SNAI1", "SNAI2", "ZEB1", "ZEB2", "TWIST1", "VIM", "CDH2"]

SEED = 42
N_BOOT = 1000


def hedges_g(x, y):
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return np.nan
    vx, vy = np.var(x, ddof=1), np.var(y, ddof=1)
    sp2 = ((nx - 1) * vx + (ny - 1) * vy) / (nx + ny - 2)
    if sp2 <= 0:
        return 0.0
    d = (np.mean(x) - np.mean(y)) / np.sqrt(sp2)
    J = 1 - 3 / (4 * (nx + ny) - 9)
    return d * J


def bootstrap_g_ci(x, y, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    nx, ny = len(x), len(y)
    for i in range(n_boot):
        boots[i] = hedges_g(rng.choice(x, nx, replace=True), rng.choice(y, ny, replace=True))
    return hedges_g(x, y), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def normalize(a):
    a.X = a.layers["counts"].astype("float32").copy()
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    return a


def gene_vec(a, gene):
    if gene not in a.var_names:
        return None
    idx = a.var_names.get_loc(gene)
    col = a.X[:, idx]
    return np.asarray(col.todense()).flatten() if hasattr(col, "todense") else np.asarray(col).flatten()


def main():
    rows = []
    panel_data = {}
    for ds in DATASETS:
        print(f"[M8b] {ds['tag']} ← {ds['path']}")
        a = sc.read_h5ad(ds["path"])
        print(f"       {a.n_obs} cells × {a.n_vars} genes (Vascular EC pool)")
        a = normalize(a)
        ec = EC_MARKERS_MOUSE if ds["species"] == "mouse" else EC_MARKERS_HUMAN
        emt = EMT_MARKERS_MOUSE if ds["species"] == "mouse" else EMT_MARKERS_HUMAN
        cond = a.obs["condition"].astype(str).values
        d_mask = cond == ds["disease"]
        c_mask = cond == ds["control"]
        panel_data[ds["tag"]] = {"ec": [], "endomt": []}
        for klass, glist in [("EC", ec), ("EndoMT", emt)]:
            for g in glist:
                vec = gene_vec(a, g)
                if vec is None:
                    print(f"  [skip] {g} not in {ds['tag']}")
                    rows.append(dict(dataset=ds["tag"], gene=g, klass=klass,
                                     n_disease=int(d_mask.sum()), n_control=int(c_mask.sum()),
                                     mean_disease=np.nan, mean_control=np.nan,
                                     pct_disease=np.nan, pct_control=np.nan,
                                     hedges_g=np.nan, g_ci_lo=np.nan, g_ci_hi=np.nan,
                                     mannwhitney_P=np.nan))
                    continue
                xd = vec[d_mask]
                xc = vec[c_mask]
                g_obs, lo, hi = bootstrap_g_ci(xd, xc)
                u = stats.mannwhitneyu(xd, xc, alternative="two-sided")
                rows.append(dict(
                    dataset=ds["tag"], gene=g, klass=klass,
                    n_disease=len(xd), n_control=len(xc),
                    mean_disease=float(xd.mean()), mean_control=float(xc.mean()),
                    pct_disease=float((xd > 0).mean()), pct_control=float((xc > 0).mean()),
                    hedges_g=float(g_obs), g_ci_lo=float(lo), g_ci_hi=float(hi),
                    mannwhitney_P=float(u.pvalue),
                ))
                panel_data[ds["tag"]][klass.lower()].append((g, xd, xc))
    summary = pd.DataFrame(rows)
    out_csv = f"{RESULTS_DIR}/M8b_endomt_summary_Vascular.csv"
    summary.to_csv(out_csv, index=False)
    print(f"\n[M8b] Wrote summary: {out_csv}")
    print(summary.to_string(index=False))

    n_ds = len(DATASETS)
    fig, axes = plt.subplots(2, n_ds, figsize=(5 * n_ds, 9), sharey="row")
    palette = {"ec": "#2166ac", "endomt": "#d6604d"}
    for col, ds in enumerate(DATASETS):
        for row, klass in enumerate(["ec", "endomt"]):
            ax = axes[row, col]
            entries = panel_data[ds["tag"]][klass]
            if not entries:
                ax.set_visible(False)
                continue
            sub = summary[(summary["dataset"] == ds["tag"]) &
                          (summary["klass"] == ("EC" if klass == "ec" else "EndoMT"))]
            genes = [e[0] for e in entries]
            sub = sub[sub["gene"].isin(genes)].set_index("gene").reindex(genes)
            g_vals  = sub["hedges_g"].values
            g_lo    = sub["g_ci_lo"].values
            g_hi    = sub["g_ci_hi"].values
            pct_dis = sub["pct_disease"].values
            y = np.arange(len(genes))
            ax.barh(y, g_vals, xerr=[g_vals - g_lo, g_hi - g_vals],
                    color=palette[klass], alpha=0.75, capsize=3, height=0.6,
                    error_kw={"elinewidth": 0.8})
            ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
            for i, (gv, pd_) in enumerate(zip(g_vals, pct_dis)):
                if not np.isnan(pd_):
                    ax.text(max(g_hi[i], gv) + 0.01, i,
                            f"{pd_*100:.0f}%", va="center", ha="left",
                            fontsize=7, color="#555")
            ax.set_yticks(y)
            ax.set_yticklabels(genes, fontsize=8)
            ax.set_xlabel("Hedges' g (disease − control)" if row == 1 else "")
            if col == 0:
                ax.set_ylabel(("EC identity markers" if klass == "ec"
                               else "EndoMT / mesenchymal markers") + "\n(Hedges' g)")
            if row == 0:
                ax.set_title(f"{ds['tag']} (Vascular EC)\n({ds['disease']} vs {ds['control']})",
                             fontsize=10)
            ax.spines[["top", "right"]].set_visible(False)
            # Right-side headroom so the '%' annotations near the right edge
            # never poke past the axis frame.
            xl, xr = ax.get_xlim()
            ax.set_xlim(xl, xr + 0.18 * (xr - xl))
            ax.legend(handles=[Line2D([0], [0], color="none",
                                      label="% = pct detected\nin disease cells")],
                      fontsize=6, loc="lower right", frameon=False)
    fig.suptitle("Supplemental Figure S7A–F — EndoMT marker panel "
                 "(Vascular EC pool)\n"
                 "Hedges' g; numbers = % cells with detectable expression in disease group",
                 y=1.01, fontsize=11)
    fig.tight_layout()
    # Extra horizontal padding so adjacent subplots' x-tick labels
    # do not collide across panel borders.
    fig.subplots_adjust(wspace=0.40)
    out_fig = f"{FIG_DIR}/M8b_EndoMT_panel_Vascular.pdf"
    verify_no_text_overlap(fig, fig_name="M8b_EndoMT_panel_Vascular", log_dir=QA_DIR)
    fig.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[M8b] Wrote figure: {out_fig}")

    print("\n[OK] M8b EndoMT (Vascular EC) complete.")


if __name__ == "__main__":
    main()
