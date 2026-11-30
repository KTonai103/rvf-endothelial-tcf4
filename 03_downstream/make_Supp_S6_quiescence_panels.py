#!/usr/bin/env python
"""
Supplemental Figure S6A–D — cell-level scores of the two EC-quiescence GO:BP terms in human
Vascular ECs, one PDF per panel.

Computes the cell-level Cohen's d values reported in Results 3.3 (Supplemental Figure S6A–S6D)
and caches the per-cell scores that P1e_SuppTable_S5A_PAPI_readouts.py averages per patient
(Supplemental Table S5A); also draws the four panels.
  Gene sets: GO_Biological_Process_2025 (Enrichr, via gseapy), "Negative Regulation of
  Endothelial Cell Proliferation (GO:0001937)" and "Negative Regulation of Endothelial Cell
  Migration (GO:0010596)".
  Scores: normalize_total(1e4) -> log1p -> scanpy score_genes (ctrl_size=50, n_bins=25,
  random_state=42). Cohen's d (pooled SD); positive = higher in Reduced / TCF4-expressing
  (TCF4 > 0) cells.

Panels (reading order):
  A  Neg. reg. EC proliferation — Preserved vs Reduced
  B  Neg. reg. EC proliferation — TCF4-non-expressing vs TCF4-expressing
  C  Neg. reg. EC migration     — Preserved vs Reduced
  D  Neg. reg. EC migration     — TCF4-non-expressing vs TCF4-expressing

Layout (AHA: no headings inside figures, text >= 8 pt): no figure title or contrast heading is
drawn (the contrast is given by the x-axis group names and the figure legend); each panel has
its own y-axis label. Each PDF is made at the size of its frame in the assembled Supplemental
Figure S6 (2-column cell width 238 pt = 3.306 in × row height 2.60 in) and saved without tight
cropping, so the text stays at 8 pt.
The scores are computed once and cached in _data_R1/; later runs read the cache, so redrawing the
figure does not repeat the random computation or the download of the gene sets from Enrichr.
Set RECOMPUTE = True to recompute them.

Input : reconstruction/h5ad/04_vascularEC/human_RVF_EC_for_scenic.h5ad
        GO_Biological_Process_2025 (Enrichr, gseapy)
Output: reconstruction/figures/Supp_S6/Supp_S6_{A..D}_*.pdf (Supplemental Figure S6A–D)
        reconstruction/figures/Supp_S6/_data_R1/quiescence_scores_human_VascularEC.npz (cell-level scores)
Run   : conda activate scrna-main-2026Feb && python make_Supp_S6_quiescence_panels.py
"""
import os
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scanpy as sc
import scipy.sparse as sp

warnings.filterwarnings("ignore")
SEED = 42
BASE = Path("/path/to/RVFailure_scRNA_TCF4")
sys.path.insert(0, str(BASE / "reconstruction/scripts"))
from figure_style import apply_style, save_panel
from Nb14_utils import setup_publication_style, CONDITION_PALETTE, save_figure  # noqa

# supplementary=False: no tight cropping on save -> PDF size = figsize = the frame in the assembled figure
apply_style(supplementary=False)  # AHA: text in figures >= 8 pt
H5 = BASE / "reconstruction/h5ad/04_vascularEC/human_RVF_EC_for_scenic.h5ad"
OUT_DIR = BASE / "reconstruction/figures/Supp_S6"
os.makedirs(OUT_DIR, exist_ok=True)

ONTOLOGIES = ["Neg. reg. EC proliferation", "Neg. reg. EC migration"]
CACHE = OUT_DIR / "_data_R1" / "quiescence_scores_human_VascularEC.npz"
RECOMPUTE = False   # True: download the gene sets and run score_genes again (same settings give the same values)


def cohens_d(x, y):
    nx, ny = len(x), len(y)
    s = np.sqrt(((nx - 1) * x.var(ddof=1) + (ny - 1) * y.var(ddof=1)) / (nx + ny - 2))
    return (x.mean() - y.mean()) / s if s > 0 else np.nan


def compute_scores():
    import gseapy as gp
    lib = gp.get_library("GO_Biological_Process_2025")
    GO = {
        "Neg. reg. EC proliferation": [g.upper() for g in lib["Negative Regulation of Endothelial Cell Proliferation (GO:0001937)"]],
        "Neg. reg. EC migration": [g.upper() for g in lib["Negative Regulation of Endothelial Cell Migration (GO:0010596)"]],
    }
    print({k: len(v) for k, v in GO.items()})
    a = sc.read_h5ad(H5)
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    tcf4 = (np.asarray(a[:, "TCF4"].X.todense()).ravel() if sp.issparse(a.X)
            else np.asarray(a[:, "TCF4"].X).ravel())
    out = dict(obs_names=np.asarray(a.obs_names).astype(str),
               det=np.where(tcf4 > 0, "TCF4>0", "TCF4=0"),
               cond=np.asarray(a.obs["condition"].astype(str).values).astype(str))
    for k, name in enumerate(ONTOLOGIES):
        gl = GO[name]
        used = [g for g in gl if g in set(a.var_names)]
        sc.tl.score_genes(a, used, score_name="S", ctrl_size=50, n_bins=25, random_state=SEED, use_raw=False)
        out[f"score{k}"] = np.asarray(a.obs["S"].values)
        print(f"  {name}: {len(used)} genes used")
    os.makedirs(CACHE.parent, exist_ok=True)
    np.savez_compressed(CACHE, **out)
    print(f"  cached -> {CACHE}")


if RECOMPUTE or not CACHE.exists():
    compute_scores()
z = np.load(CACHE, allow_pickle=False)
det = z["det"]
cond = z["cond"]
scores = {name: z[f"score{k}"] for k, name in enumerate(ONTOLOGIES)}
print(f"  scores loaded from {CACHE.name}: {len(cond)} cells")

# (heading, [(group label, colour) x 2], split function, file-name tag)
CONTRASTS = [
    ("Preserved vs\nReduced",
     [("Preserved", CONDITION_PALETTE["Preserved"]), ("Reduced", CONDITION_PALETTE["Reduced"])],
     lambda s: (s[cond == "Preserved"], s[cond == "Reduced"]), "condition"),
    ("TCF4-non-expressing vs\nTCF4-expressing",
     [("TCF4=0", "#B0B0B0"), ("TCF4>0", "#00A087")],
     lambda s: (s[det == "TCF4=0"], s[det == "TCF4>0"]), "TCF4"),
]
ONT_TAG = {"Neg. reg. EC proliferation": "ECprolif", "Neg. reg. EC migration": "ECmig"}
PANEL_SIZE = (238 / 72, 2.60)   # the panel frame in the assembled Supplemental Figure S6 (no tight cropping)

letters = iter("ABCD")
for ont in ONTOLOGIES:
    s = scores[ont]
    for clab, groups, split_fn, ctag in CONTRASTS:
        lt = next(letters)
        fig, ax = plt.subplots(figsize=PANEL_SIZE)
        g0, g1 = split_fn(s)
        (l0, col0), (l1, col1) = groups
        parts = ax.violinplot([g0, g1], positions=[0, 1], showmeans=False, showmedians=False, showextrema=False)
        for i, pc in enumerate(parts["bodies"]):
            pc.set_facecolor(col0 if i == 0 else col1)
            pc.set_alpha(0.7)
            pc.set_edgecolor("none")
        for i, vals in enumerate([g0, g1]):
            q1, med, q3 = np.percentile(vals, [25, 50, 75])
            ax.vlines(i, q1, q3, color="black", linewidth=1.2)
            ax.scatter(i, med, color="white", s=10, zorder=5, edgecolors="black", linewidth=0.4)
        d = cohens_d(g1, g0)  # + = higher in Reduced / TCF4-expressing
        ax.text(0.5, 0.97, f"Cohen's d = {d:+.2f}", transform=ax.transAxes, ha="center", va="top", fontsize=8)
        ax.set_xticks([0, 1])
        ax.set_xticklabels([f"{l0}\n(n={len(g0):,})", f"{l1}\n(n={len(g1):,})"], fontsize=8)
        ax.tick_params(axis="y", labelsize=8, length=2)
        ax.set_ylabel(f"{ont}\nscore", fontsize=8)
        # The heading clab ('Preserved vs\nReduced', etc.) is not drawn (it is given in the figure legend)
        out = OUT_DIR / f"Supp_S6_{lt}_{ONT_TAG[ont]}_{ctag}.pdf"
        save_panel(fig, str(out))
        for nm_, v_ in ((l0, g0), (l1, g1)):
            q1_, med_, q3_ = np.percentile(v_, [25, 50, 75])
            print(f"      {nm_}: q1={q1_:.5f} median={med_:.5f} q3={q3_:.5f}")
        print(f"  [{lt}] {ont} | {clab.replace(chr(10), ' ')}  d={d:+.3f}  n={len(g0)}/{len(g1)}")

print("\nReported in Results 3.3 (Supplemental Figure S6A–D): d = +0.36, +0.38, +0.28, +0.27")
