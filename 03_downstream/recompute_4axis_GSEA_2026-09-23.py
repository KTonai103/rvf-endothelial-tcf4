#!/usr/bin/env python
"""
Four-axis preranked GSEA for Figure 3D (the four ORA terms) and Supplemental Figure S6E
(the "mesenchymal transition" terms).

Computes the NES, nominal P and within-family FDR shown in Figure 3D and Supplemental
Figure S6E (Results 3.3), as specified in Expanded Methods S2.7: Enrichr
`GO_Biological_Process_2021`, gseapy preranked, 10,000 permutations, seed 42.

Rankings of the four axes
-------------------------
  KD1 / KD2
      PyDESeq2 Wald stat of bulk_RNAseq/results_bulk_RNAseq/DEG_KD{1,2}_vs_siCtrl_all.csv,
      sign-inverted (-stat). Positive = siCtrl (TCF4-intact) side.
  Human Reduced vs Preserved
      Wilcoxon score over the 7,220 human Vascular ECs. Positive = higher in Reduced
      (= the TCF4-high side; TCF4 is higher in Reduced).
  TCF4-expressing vs non-expressing
      The same 7,220 cells split by TCF4 > 0 / = 0, Wilcoxon score. Positive = TCF4-expressing side.
  -> On all four axes, positive NES = TCF4-high side; no further sign flip is needed.

  Note on the cell-level tests:
    .X of the h5ad holds raw counts. After normalize_total(1e4) + log1p,
    sc.tl.rank_genes_groups is called without use_raw, so scanpy tests on .raw
    (the stored log1p-CP10k values, 13,921 genes). The .raw values equal the
    normalization done here (ratio 1.000); the only difference is the gene universe
    (.raw 13,921 vs .X 14,875 genes).

GSEA
----
  gseapy.prerank(permutation_num=10000, seed=42, min_size=5, max_size=2000, threads=4)
  (a) ORA4   : the 4 terms with FDR < 0.05 in the regulon ORA (Figure 3C), matched by GO ID
               (term names are lower-case in the 2021 library and written differently
               from the 2025 library).
  (b) EndoMT : all GO:BP terms whose names match the regex
               r"mesenchymal transition|endotheli.*mesenchym|mesenchym.*endotheli"
               (case-insensitive).
  FDR is computed within each family (Expanded Methods S2.7: FDR within the pre-defined
  sets, not a genome-wide GO:BP scan).
  Terms that gseapy drops (set size outside min_size / max_size) are kept as rows with
  NES/NOM_p/FDR = NaN.

Outputs
-------
  reconstruction/results_additional/4axis_GSEA_ORA4_2026-09-23.csv    (Figure 3D)
  reconstruction/results_additional/4axis_GSEA_EndoMT_2026-09-23.csv  (Supplemental Figure S6E)
  columns: axis, term, NES, NOM_p, FDR, go_id, set_size (number of genes present in the ranking)

Run:
  /path/to/home/miniforge3/envs/scrna-main-2026Feb/bin/python recompute_4axis_GSEA_2026-09-23.py
"""
import os
import re
import warnings

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import gseapy as gp

warnings.filterwarnings('ignore')

SEED = 42
NPERM = 10000
MIN_SIZE, MAX_SIZE = 5, 2000
GO_LIB = 'GO_Biological_Process_2021'

REPO = '/path/to/RVFailure_scRNA_TCF4'
BULK = f'{REPO}/bulk_RNAseq/results_bulk_RNAseq'
H5AD = f'{REPO}/reconstruction/h5ad/04_vascularEC/human_RVF_EC_for_scenic.h5ad'
OUTDIR = f'{REPO}/reconstruction/results_additional'
OUT_ORA4 = f'{OUTDIR}/4axis_GSEA_ORA4_2026-09-23.csv'
OUT_ENDO = f'{OUTDIR}/4axis_GSEA_EndoMT_2026-09-23.csv'

# Order as in Figure 3C (ORA FDR order); the EC proliferation and EC migration terms first.
ORA4_GOIDS = ['GO:0001937',   # negative regulation of endothelial cell proliferation
              'GO:0010596',   # negative regulation of endothelial cell migration
              'GO:0050773',   # regulation of dendrite development
              'GO:0022603']   # regulation of anatomical structure morphogenesis
ENDOMT_REGEX = r'mesenchymal transition|endotheli.*mesenchym|mesenchym.*endotheli'

# axis names = labels used in the figures
AX_KD1 = 'KD1'
AX_KD2 = 'KD2'
AX_RVP = 'Human Reduced vs Preserved'
AX_TCF4 = 'TCF4-expressing vs non-expressing'


def go_id(term):
    m = re.search(r'\((GO:\d+)\)', term)
    return m.group(1) if m else ''


# ------------------------------------------------------------------ rankings
# Rankings of the bulk (de_rank) and cell-level (cell_rank) axes.
def de_rank(fp):
    d = pd.read_csv(fp)
    d = d.loc[:, ~d.columns.duplicated()]
    s = -d.set_index('symbol')['stat'].dropna()
    s = s[~s.index.duplicated()].sort_values(ascending=False)
    return s.reset_index().set_axis(['gene', 'score'], axis=1)


def cell_rank(adata, key, grp, ref):
    # use_raw not given -> adata.raw exists, so the test runs on .raw (see the docstring)
    sc.tl.rank_genes_groups(adata, key, groups=[grp], reference=ref,
                            method='wilcoxon')
    df = sc.get.rank_genes_groups_df(adata, group=grp)[['names', 'scores']].dropna()
    s = df.set_index('names')['scores']
    s = s[~s.index.duplicated()].sort_values(ascending=False)
    return s.reset_index().set_axis(['gene', 'score'], axis=1)


def build_rankings():
    print('[rank] KD1 / KD2 (-Wald stat; + = siCtrl / TCF4-intact side)')
    rnk_kd1 = de_rank(f'{BULK}/DEG_KD1_vs_siCtrl_all.csv')
    rnk_kd2 = de_rank(f'{BULK}/DEG_KD2_vs_siCtrl_all.csv')

    print('[rank] human Vascular EC cell-level Wilcoxon')
    ah = sc.read_h5ad(H5AD)                       # .X = raw counts
    sc.pp.normalize_total(ah, target_sum=1e4)
    sc.pp.log1p(ah)
    x = ah[:, 'TCF4'].X
    tcf4 = np.asarray(x.todense()).ravel() if sp.issparse(x) else np.asarray(x).ravel()
    ah.obs['tcf4det'] = np.where(tcf4 > 0, 'TCF4pos', 'TCF4neg')
    print(f'    cells = {ah.n_obs:,}; '
          f'condition = {ah.obs["condition"].value_counts().to_dict()}; '
          f'TCF4 detection = {ah.obs["tcf4det"].value_counts().to_dict()}; '
          f'Wilcoxon on .raw = {ah.raw is not None} '
          f'({ah.raw.n_vars if ah.raw is not None else ah.n_vars:,} genes)')
    rnk_rvp = cell_rank(ah, 'condition', 'Reduced', 'Preserved')   # + = up in Reduced
    rnk_t = cell_rank(ah, 'tcf4det', 'TCF4pos', 'TCF4neg')          # + = up in TCF4+

    axes = [(AX_KD1, rnk_kd1), (AX_KD2, rnk_kd2),
            (AX_RVP, rnk_rvp), (AX_TCF4, rnk_t)]
    for name, r in axes:
        print(f'    {name:36s} n genes = {len(r):,}  '
              f'score range = [{r["score"].min():.2f}, {r["score"].max():.2f}]')
    return axes


# ------------------------------------------------------------------ GSEA
def run_family(axes, sets, family):
    print(f'\n[GSEA] {family}: {len(sets)} term(s) x {len(axes)} axes '
          f'(permutation_num={NPERM}, seed={SEED}, min_size={MIN_SIZE}, max_size={MAX_SIZE})')
    rows = []
    for axname, rnk in axes:
        pre = gp.prerank(rnk=rnk, gene_sets=sets, min_size=MIN_SIZE, max_size=MAX_SIZE,
                         permutation_num=NPERM, seed=SEED, outdir=None,
                         no_plot=True, threads=4)
        r = pre.res2d.copy()
        for c in ['NES', 'NOM p-val', 'FDR q-val']:
            r[c] = pd.to_numeric(r[c], errors='coerce')
        r = r.set_index('Term')
        in_rank = set(rnk['gene'])
        for term, genes in sets.items():
            n = len(set(genes) & in_rank)
            if term in r.index:
                rec = r.loc[term]
                rows.append(dict(axis=axname, term=term, NES=rec['NES'],
                                 NOM_p=rec['NOM p-val'], FDR=rec['FDR q-val'],
                                 go_id=go_id(term), set_size=n))
            else:          # dropped by gseapy (min_size / max_size)
                print(f'    !! {axname}: {term} with set_size={n} excluded')
                rows.append(dict(axis=axname, term=term, NES=np.nan, NOM_p=np.nan,
                                 FDR=np.nan, go_id=go_id(term), set_size=n))
    df = pd.DataFrame(rows)
    order = [a for a, _ in axes]
    piv = df.pivot(index='term', columns='axis', values='NES')[order]
    with pd.option_context('display.width', 250, 'display.max_colwidth', 90):
        print(piv.round(3).to_string())
    return df


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    print(f'gseapy {gp.__version__} / scanpy {sc.__version__}')
    print(f'[GO] {GO_LIB}: fetching...')
    lib = gp.get_library(GO_LIB)
    print(f'    {len(lib):,} terms')

    # (a) ORA4 — matched by GO ID
    sets4 = {}
    for gid in ORA4_GOIDS:
        hit = [k for k in lib if f'({gid})' in k]
        if len(hit) != 1:
            raise SystemExit(f'{GO_LIB} has no unique entry for {gid}: {hit}')
        sets4[hit[0]] = [g.upper() for g in lib[hit[0]]]

    # (b) EndoMT family — regex
    endo = {k: [g.upper() for g in v] for k, v in lib.items()
            if re.search(ENDOMT_REGEX, k, re.I)}
    print(f'[GO] EndoMT regex hits = {len(endo)}')
    for k in endo:
        print(f'    {len(endo[k]):3d} genes  {k}')

    axes = build_rankings()

    df4 = run_family(axes, sets4, 'ORA4')
    df4.to_csv(OUT_ORA4, index=False)
    print(f'  -> {OUT_ORA4}')

    dfe = run_family(axes, endo, 'EndoMT')
    dfe.to_csv(OUT_ENDO, index=False)
    print(f'  -> {OUT_ENDO}')
    print('\ndone.')


if __name__ == '__main__':
    main()
