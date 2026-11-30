#!/usr/bin/env python
"""M8c — Expression-matched background null test for the EndoMT marker panel
(Supplemental Figure S7G; the values are given in its legend).

Tests whether the disease-vs-control shift of the EndoMT marker set exceeds the shift of
genes with similar mean expression, given the genome-wide disease-associated shift.

Method
------
For each cohort, on the Vascular EC pool (as in the other analyses):
  1. normalize_total(1e4) -> log1p.
  2. Restrict to genes detected in >= 5% of cells.
  3. Compute Hedges' g (disease vs control) for every gene -> the genome-wide
     distribution gives the global shift.
  4. Build an expression-matched null: for each EndoMT marker, sample a gene from
     the +/-50 neighbours in mean-expression rank (marker itself excluded).
     Repeat B = 10,000 times -> null distribution of the marker-set mean g.
  5. Two-sided permutation P for the observed EndoMT mean g against that null.
  6. Same for the EC-identity markers.

Inputs : reconstruction/h5ad/04_vascularEC/*_EC_for_scenic.h5ad
Outputs: reconstruction/results_M8_endomt/M8c_background_null.csv
         reconstruction/results_M8_endomt/M8c_genomewide_g.csv
         reconstruction/figures/Supp_S8/Supp_S8_G_background_null.pdf (Supplemental Figure S7G)
           (drawn by plot_null_panel of common/make_Supp_S8_panels.py; to redraw only the
            figure, run make_Supp_S8_panels.py, which does not reload the h5ad files or
            redraw the random null)
Run    : conda activate scrna-main-2026Feb && python M8c_EndoMT_background_null.py
"""
import sys, warnings
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse

warnings.filterwarnings("ignore")
BASE = Path("/path/to/RVFailure_scRNA_TCF4")
sys.path.insert(0, str(BASE / "reconstruction/scripts"))
from figure_style import apply_style  # noqa: E402
from Nb14_utils import setup_publication_style, save_figure  # noqa: E402

apply_style(supplementary=True)  # AHA: text in figures >= 8 pt
SEED, NPERM, NEIGH = 42, 10_000, 50
rng = np.random.default_rng(SEED)

H5 = BASE / "reconstruction/h5ad/04_vascularEC"
OUT = BASE / "reconstruction/results_M8_endomt"
FIG = BASE / "reconstruction/figures/Supp_S8"
OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)

DATASETS = [
    ("PAB",   "mouse_PAB_EC_for_scenic.h5ad",  "Sham",      "PAB",     True),
    ("TAC",   "mouse_TAC_EC_for_scenic.h5ad",  "Sham",      "TAC",     True),
    ("Human", "human_RVF_EC_for_scenic.h5ad",  "Preserved", "Reduced", False),
]
# same marker panel as M8b (Supplemental Figure S7A–F)
ENDOMT = ["ACTA2", "TAGLN", "CNN1", "S100A4", "COL1A1", "FN1",
          "SNAI1", "SNAI2", "ZEB1", "ZEB2", "TWIST1", "VIM", "CDH2"]
ECID = ["PECAM1", "CDH5", "KDR", "CLDN5"]
COLORS = {"PAB": "#C8102E", "TAC": "#0670C7", "Human": "#7A3DA0"}


def hedges_g(X, mask_d, mask_c):
    """Per-gene Hedges' g (disease vs control). X: cells x genes."""
    a, b = X[mask_d], X[mask_c]
    n1, n2 = a.shape[0], b.shape[0]
    v1, v2 = a.var(0, ddof=1), b.var(0, ddof=1)
    sp = np.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        d = (a.mean(0) - b.mean(0)) / sp
    d[~np.isfinite(d)] = 0.0
    return d * (1 - 3 / (4 * (n1 + n2) - 9))          # small-sample correction


def matched_null(g, meanexp, genes, marker_idx):
    """B x 1 null of the marker-set mean g, sampling expression-rank neighbours."""
    order = np.argsort(meanexp)
    rank = np.empty_like(order); rank[order] = np.arange(len(order))
    pools = []
    for i in marker_idx:
        lo, hi = max(0, rank[i] - NEIGH), min(len(genes), rank[i] + NEIGH)
        cand = order[lo:hi]
        pools.append(cand[cand != i])
    return np.array([np.mean([g[rng.choice(p)] for p in pools]) for _ in range(NPERM)])


rows, gw_rows = [], []
panel = {}
for tag, h5, ctrl, dis, is_mouse in DATASETS:
    ad = sc.read_h5ad(H5 / h5)
    sc.pp.normalize_total(ad, target_sum=1e4); sc.pp.log1p(ad)
    X = ad.X.toarray() if sparse.issparse(ad.X) else np.asarray(ad.X)
    X = X.astype(np.float32)
    keep = (X > 0).mean(0) >= 0.05
    X, genes = X[:, keep], np.asarray(ad.var_names)[keep]
    cond = ad.obs["condition"].values
    m_d, m_c = cond == dis, cond == ctrl

    g = hedges_g(X, m_d, m_c)
    meanexp = X.mean(0)
    gs = pd.Series(g, index=genes)
    gw_rows.append(dict(dataset=tag, n_genes=len(genes), n_disease=int(m_d.sum()),
                        n_control=int(m_c.sum()), median_g=float(np.median(g)),
                        mean_g=float(g.mean()), frac_g_positive=float((g > 0).mean())))

    def fmt(lst):
        names = [x.capitalize() if is_mouse else x for x in lst]
        return [x for x in names if x in gs.index]

    for label, panel_genes in (("EndoMT", fmt(ENDOMT)), ("EC identity", fmt(ECID))):
        idx = [int(np.where(genes == k)[0][0]) for k in panel_genes]
        null = matched_null(g, meanexp, genes, idx)
        obs = float(gs[panel_genes].mean())
        pval = (np.sum(np.abs(null - null.mean()) >= abs(obs - null.mean())) + 1) / (NPERM + 1)
        rows.append(dict(dataset=tag, marker_set=label, n_markers=len(panel_genes),
                         observed_mean_g=obs, null_mean_g=float(null.mean()),
                         null_ci_lo=float(np.percentile(null, 2.5)),
                         null_ci_hi=float(np.percentile(null, 97.5)),
                         perm_P=float(pval), genomewide_median_g=float(np.median(g))))
        if label == "EndoMT":
            panel[tag] = dict(null=null, obs=obs, gw_median=float(np.median(g)), p=pval)
    del ad, X

res = pd.DataFrame(rows); gw = pd.DataFrame(gw_rows)
res.to_csv(OUT / "M8c_background_null.csv", index=False)
gw.to_csv(OUT / "M8c_genomewide_g.csv", index=False)
print(res.to_string(index=False)); print(); print(gw.to_string(index=False))

# ── Panel G (Supplemental Figure S7G) ───────────────────────────────────────
# Panel G is drawn by plot_null_panel of make_Supp_S8_panels.py (no heading; drawn at the size
# of its frame in the assembled figure, 8-pt text). Here the null draws are binned into a
# 60-bin histogram and passed to that function. When make_Supp_S8_panels.py is run on its own,
# it uses its NULL_HIST, which holds values read from an earlier output of this script; if the
# null is recomputed, update NULL_HIST from the lines printed below.
from make_Supp_S8_panels import plot_null_panel  # noqa: E402

null_hist = {}
for tag, _, _, _, _ in DATASETS:
    cnt, edges = np.histogram(panel[tag]["null"], bins=60)
    null_hist[tag] = dict(lo=float(edges[0]), hi=float(edges[-1]), counts=cnt.tolist())
    print(f"NULL_HIST[{tag!r}] = dict(lo={float(edges[0])!r}, hi={float(edges[-1])!r}, counts={cnt.tolist()})")
plot_null_panel(null_hist, res, FIG / "Supp_S8_G_background_null.pdf")
print("\nWrote", FIG / "Supp_S8_G_background_null.pdf")
