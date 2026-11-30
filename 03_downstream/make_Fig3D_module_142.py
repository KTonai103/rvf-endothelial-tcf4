#!/usr/bin/env python
"""Figure 3F — CausalCore (142 genes) module-score violins, Vascular EC pool of PAB, TAC and
human RVF. (The file name keeps the numbering used during the analysis, "Fig3D".)

Computes the cell-level Cohen's d values reported in Results 3.3 (Figure 3F); also draws the
three panels. Per cohort: normalize_total 1e4 -> log1p -> scanpy score_genes on the
knockdown-anchored 142-gene CausalCore (TCF4 not included; ctrl_size=50, n_bins=25, seed 42),
then Cohen's d (disease vs control, n-weighted pooled SD). Colours from
Nb14_utils.CONDITION_PALETTE (control blue, disease red).

Inputs : reconstruction/h5ad/04_vascularEC/{mouse_PAB,mouse_TAC,human_RVF}_EC_for_scenic.h5ad
         bulk_RNAseq/results_bulk_RNAseq/gene_modules/CausalCore_KD142_positive.txt
Outputs: reconstruction/figures/Fig3/Fig3_F_module_{PAB,TAC,Human}.pdf (Figure 3F)
Run: conda activate scrna-main-2026Feb && python make_Fig3D_module_142.py
"""
import sys, gc, warnings
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd, scanpy as sc

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_style import apply_style, panel_figsize, save_panel
apply_style()  # AHA style (all text >= 8 pt; no bbox tight)

BASE = Path("/path/to/RVFailure_scRNA_TCF4")
sys.path.insert(0, str(BASE / "reconstruction/scripts"))
from Nb14_utils import setup_publication_style, CONDITION_PALETTE, save_figure, verify_figure  # noqa

# setup_publication_style() is not called: it resets tick and legend text to 7 pt.
# The style is set by apply_style() above (AHA: text in figures >= 8 pt).
H5 = BASE / "reconstruction/h5ad/04_vascularEC"
FIG3 = BASE / "reconstruction/figures/Fig3"
FIG3.mkdir(parents=True, exist_ok=True)
MOD = BASE / "bulk_RNAseq/results_bulk_RNAseq/gene_modules/CausalCore_KD142_positive.txt"

CONFIGS = [
    {"key": "PAB", "h5ad": "mouse_PAB_EC_for_scenic.h5ad", "ctrl": "Sham", "dis": "PAB", "mouse": True},
    {"key": "TAC", "h5ad": "mouse_TAC_EC_for_scenic.h5ad", "ctrl": "Sham", "dis": "TAC", "mouse": True},
    {"key": "Human", "h5ad": "human_RVF_EC_for_scenic.h5ad", "ctrl": "Preserved", "dis": "Reduced", "mouse": False},
]
TITLE = {"PAB": "Mouse PAB (Vascular EC)", "TAC": "Mouse TAC (Vascular EC)", "Human": "Human RVF (Vascular EC)"}

def to_mouse(g): return g[0].upper() + g[1:].lower() if g else g
def cohens_d(a, b):
    # n-weighted pooled SD
    nx, ny = len(a), len(b)
    sp = np.sqrt(((nx - 1) * np.var(a, ddof=1) + (ny - 1) * np.var(b, ddof=1)) / (nx + ny - 2))
    return (np.mean(b) - np.mean(a)) / sp if sp > 0 else np.nan

genes_h = [l.strip() for l in open(MOD) if l.strip()]
print(f"CausalCore 142: {len(genes_h)} genes")

for cfg in CONFIGS:
    ad = sc.read_h5ad(H5 / cfg["h5ad"])
    sc.pp.normalize_total(ad, target_sum=1e4); sc.pp.log1p(ad)
    gl = [to_mouse(g) for g in genes_h] if cfg["mouse"] else list(genes_h)
    gl = [g for g in gl if g in ad.var_names]
    sc.tl.score_genes(ad, gl, score_name="S", ctrl_size=50, n_bins=25, random_state=42, use_raw=False)
    cond = ad.obs["condition"].astype(str).values
    ctrl = ad.obs.loc[cond == cfg["ctrl"], "S"].values
    dis = ad.obs.loc[cond == cfg["dis"], "S"].values
    d = cohens_d(ctrl, dis)
    print(f"  {cfg['key']}: {len(gl)} genes used | ctrl n={len(ctrl)} dis n={len(dis)} | Cohen's d={d:+.4f}")

    c_ctrl = CONDITION_PALETTE.get(cfg["ctrl"], "#4292C6")
    c_dis = CONDITION_PALETTE.get(cfg["dis"], "#E64B35")
    fig, ax = plt.subplots(
        figsize=panel_figsize("Fig3/Fig3_F_module_PAB.pdf"))
    parts = ax.violinplot([ctrl, dis], positions=[0, 1], showmeans=False, showmedians=False, showextrema=False)
    for i, pc in enumerate(parts["bodies"]):
        pc.set_facecolor(c_ctrl if i == 0 else c_dis); pc.set_alpha(0.7); pc.set_edgecolor("none")
    for i, vals in enumerate([ctrl, dis]):
        q1, med, q3 = np.percentile(vals, [25, 50, 75])
        ax.vlines(i, q1, q3, color="black", linewidth=1.5)
        ax.scatter(i, med, color="white", s=15, zorder=5, edgecolors="black", linewidth=0.5)
    ymax = max(ctrl.max(), dis.max()); ymin = min(ctrl.min(), dis.min())
    span = ymax - ymin if ymax > ymin else 1e-3
    by = ymax + span * 0.06
    ax.plot([0, 0, 1, 1], [by, by + span * 0.03, by + span * 0.03, by], lw=0.8, color="black")
    # The effect-size symbol d is italic (as in Figures 2A–2C); the minus sign is U+2212.
    d_txt = f"{d:+.2f}".replace("-", "\u2212")
    ax.text(0.5, by + span * 0.05, rf"Cohen's $\it{{d}}$ = {d_txt}", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(ymin - span * 0.10, by + span * 0.30)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"{cfg['ctrl']}\n(n={len(ctrl):,})", f"{cfg['dis']}\n(n={len(dis):,})"], fontsize=8)
    ax.set_ylabel("CausalCore (142) score", fontsize=8)
    ax.tick_params(axis="y", labelsize=8, length=2)
    out = FIG3 / f"Fig3_F_module_{cfg['key']}.pdf"
    save_panel(fig, str(out))
    del ad; gc.collect()

print("\nReported in Results 3.3 (Figure 3F): PAB +0.21 / TAC +0.00 / Human +0.25")
verify_figure(str(FIG3 / "Fig3_F_module_Human.pdf"))
