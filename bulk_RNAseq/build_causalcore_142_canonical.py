#!/usr/bin/env python
"""Knockdown-anchored CausalCore (142 genes) and its module score in the mouse and human Vascular EC pools.

1. CausalCore: genes decreased by both TCF4 siRNAs (KD1 and KD2 versus siCtrl, PyDESeq2) at
   padj < 0.01 and log2FC < -0.585 (Figure 3E; Supplemental Table S4). The run prints whether TCF4
   itself is in the set. Later steps read the gene list, e.g. 03_downstream/make_Fig3D_module_142.py
   (Figure 3F) and bulk_RNAseq/xian_concordance_v6.py (Supplemental Figure S1D).
2. Module score in the Vascular EC pool of each cohort. The h5ad .X holds raw counts, so the counts are
   normalized first (normalize_total, 1e4 per cell, then log1p); then Scanpy score_genes (ctrl_size 50,
   n_bins 25, random_state 42). Human symbols are matched to mouse symbols by capitalization
   (e.g. CD34 -> Cd34). Per cohort: Cohen's d (disease minus control, cell level) and a two-sided
   Mann-Whitney U P. The d values are those reported with Figure 3F; the Mann-Whitney P is not reported
   in the manuscript.

Inputs : bulk_RNAseq/results_bulk_RNAseq/DEG_KD{1,2}_vs_siCtrl_all.csv  (bulk_RNAseq/KD_PyDESeq2.py)
         reconstruction/h5ad/04_vascularEC/{mouse_PAB,mouse_TAC,human_RVF}_EC_for_scenic.h5ad
Outputs: bulk_RNAseq/results_bulk_RNAseq/gene_modules/CausalCore_KD142_positive.txt  (gene list)
         bulk_RNAseq/results_bulk_RNAseq/gene_modules/CausalCore_KD142_positive.csv  (with the KD1 and KD2
           log2FC and padj; Supplemental Table S4)
         bulk_RNAseq/results_bulk_RNAseq/CausalCore_variants/CausalCore_KD142_projection_normalized.csv
           (module score per cohort)
Run: python bulk_RNAseq/build_causalcore_142_canonical.py
"""
import os, warnings, numpy as np, pandas as pd, scanpy as sc, scipy.sparse as sp
from scipy.stats import mannwhitneyu
warnings.filterwarnings("ignore"); SEED = 42

REPO = "/path/to/RVFailure_scRNA_TCF4"
BULK = f"{REPO}/bulk_RNAseq/results_bulk_RNAseq"
GM   = f"{BULK}/gene_modules"
VAR  = f"{BULK}/CausalCore_variants"
H5   = f"{REPO}/reconstruction/h5ad/04_vascularEC"
PADJ, FC = 0.01, 0.585

# ---------- 1. CausalCore gene list ----------
def load(p):
    d = pd.read_csv(p)
    d = d.loc[:, ~d.columns.duplicated()]
    return d[["symbol", "log2FoldChange", "padj", "baseMean"]].dropna(subset=["symbol"])

KD1 = load(f"{BULK}/DEG_KD1_vs_siCtrl_all.csv")
KD2 = load(f"{BULK}/DEG_KD2_vs_siCtrl_all.csv")
def dn(de): return set(de.loc[(de.padj < PADJ) & (de.log2FoldChange < -FC), "symbol"])
d1, d2 = dn(KD1), dn(KD2)
CORE = sorted(d1 & d2)
print("=" * 68)
print(f"[CausalCore] KD1 down AND KD2 down (padj<{PADJ}, log2FC<-{FC}) = {len(CORE)} genes")
print(f"           KD1↓={len(d1)}  KD2↓={len(d2)}  TCF4 self-inclusion={('TCF4' in CORE)}")

# table of the CausalCore genes with their KD1/KD2 statistics (Supplemental Table S4)
k1 = KD1.set_index("symbol"); k2 = KD2.set_index("symbol")
tbl = pd.DataFrame({"gene": CORE})
tbl["KD1_log2FC"] = tbl.gene.map(k1.log2FoldChange).round(3)
tbl["KD1_padj"]   = tbl.gene.map(k1.padj)
tbl["KD2_log2FC"] = tbl.gene.map(k2.log2FoldChange).round(3)
tbl["KD2_padj"]   = tbl.gene.map(k2.padj)

# ---------- 2. Module score on normalized data ----------
def map_mouse(genes, var):
    vs = set(var); out = []
    for g in genes:
        for c in (g, g.capitalize(), g[0]+g[1:].lower()):
            if c in vs: out.append(c); break
    return out
def cohens_d(x, y):
    nx, ny = len(x), len(y)
    s = np.sqrt(((nx-1)*x.var(ddof=1)+(ny-1)*y.var(ddof=1))/(nx+ny-2))
    return (x.mean()-y.mean())/s if s > 0 else np.nan

DS = [("mouse_PAB", "mouse_PAB_EC_for_scenic.h5ad", "Sham", "PAB", True),
      ("mouse_TAC", "mouse_TAC_EC_for_scenic.h5ad", "Sham", "TAC", True),
      ("human",     "human_RVF_EC_for_scenic.h5ad", "Preserved", "Reduced", False)]
print("=" * 68)
print("[module score] CausalCore (142 genes) after normalize_total(1e4) -> log1p")
rows = []
for tag, h5, cc, dc, mouse in DS:
    a = sc.read_h5ad(f"{H5}/{h5}")
    sc.pp.normalize_total(a, target_sum=1e4)   # .X holds raw counts: normalize to 1e4 per cell
    sc.pp.log1p(a)                             # then log1p
    used = map_mouse(CORE, a.var_names) if mouse else [g for g in CORE if g in set(a.var_names)]
    sc.tl.score_genes(a, used, score_name="S", ctrl_size=50, n_bins=25, random_state=SEED, use_raw=False)
    s = pd.Series(a.obs["S"].values); cond = a.obs["condition"].values
    ctrl = s[cond == cc].values; case = s[cond == dc].values
    d = cohens_d(case, ctrl); p = mannwhitneyu(case, ctrl, alternative="two-sided")[1]
    rows.append(dict(dataset=tag, n_genes_detected=len(used), n_genes_total=len(CORE),
                     ctrl_label=cc, case_label=dc, ctrl_n=len(ctrl), case_n=len(case),
                     ctrl_mean=round(np.mean(ctrl),5), case_mean=round(np.mean(case),5),
                     cohens_d=round(d,4), mwu_p=p))
proj = pd.DataFrame(rows)
print(proj[["dataset","n_genes_detected","ctrl_n","case_n","cohens_d","mwu_p"]].to_string(index=False))
print("\n[Cohen's d in the article, Figure 3F]  PAB +0.21 / TAC +0.00 / Human +0.25")

# ---------- Save ----------
tbl.to_csv(f"{GM}/CausalCore_KD142_positive.csv", index=False)
pd.Series(CORE).to_csv(f"{GM}/CausalCore_KD142_positive.txt", index=False, header=False)
proj.to_csv(f"{VAR}/CausalCore_KD142_projection_normalized.csv", index=False)
print("=" * 68)
print("saved:")
print(f"  {GM}/CausalCore_KD142_positive.txt  ({len(CORE)} genes)")
print(f"  {GM}/CausalCore_KD142_positive.csv  (+KD1/KD2 stats)")
print(f"  {VAR}/CausalCore_KD142_projection_normalized.csv")
print("done.")
