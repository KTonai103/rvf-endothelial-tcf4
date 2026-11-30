#!/usr/bin/env python
"""External concordance in GSE242102 (HUVEC TCF4 shRNA knockdown; Xian et al., Nucleic Acids Res 2025,
reference 24): are the CausalCore genes (142) and the human TCF4(+) regulon targets (42) decreased by the
knockdown? (Supplemental Figure S1D; Expanded Methods S2.7)

Uses the authors' differential-expression table (knockdown versus control). In that table, genes with
FPKM 0 in all four samples (not detected) have log2FC = 0, so the universe is the detected genes
(FPKM > 0 in at least one sample). For each gene set, genes decreased (log2FC < 0) inside versus outside
the set: Fisher's exact test (odds ratio, one- and two-sided P) and a two-sided Mann-Whitney U test on
log2FC; and preranked GSEA of the set (gseapy, 10,000 permutations, seed 42).

Reported in the article (Supplemental Figure S1D; Expanded Methods S2.7): from the detected universe
('detected' in the JSON), the percentage of decreased genes in the CausalCore, in the regulon and outside
the CausalCore, and for the CausalCore the odds ratio and the two-sided Fisher P ('P_two').
Not reported in the manuscript: the same counts over every gene of the table ('v5_all_genes', where the
undetected genes count as not decreased), the one-sided Fisher P, the Mann-Whitney P, the median log2FC,
the FDR < 0.05 counts and the preranked GSEA ('prerank_detected').

Inputs (under ROOT)
  bulk_RNAseq/results_bulk_RNAseq/gene_modules/CausalCore_KD142_positive.txt
      (bulk_RNAseq/build_causalcore_142_canonical.py)
  reconstruction/pySCENIC_3rd/results_scenic_human/regulons.pkl
      (human regulons; 02_pyscenic/definitive_human/Nb05_pySCENIC_human.py)
  reconstruction/external_data/Xian2025/Xian2025_TCF4_KD_DEG.csv
      the knockdown-versus-control part of the authors' differential-expression table for GSE242102,
      one row per gene, with the columns
        gene                                    gene symbol
        log2FC                                  log2 fold change, knockdown versus control
        FDR                                     the authors' false discovery rate
        FPKM_CT1, FPKM_CT2, FPKM_KD1, FPKM_KD2  FPKM of the two control and the two knockdown samples
                                                (KD1/KD2 in these names are the two knockdown samples,
                                                not the KD1/KD2 siRNAs of this study)
      Making this file from the GEO supplementary table is not part of this release.
Outputs (under $PROJECT_ROOT/results_GSE242102_validation/, default ROOT; the analysis/ folder must exist)
  analysis/xian_concordance_v6.json      all numbers, and the CausalCore genes absent from or not detected
                                         in the table
  figures/S1D_draft_GSE242102.{pdf,png}  plot for Supplemental Figure S1D
Run (environment scrna-main-2026Feb, with common/ on PYTHONPATH): python bulk_RNAseq/xian_concordance_v6.py
"""
import json
import os
import pickle
import sys
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import gseapy as gp  # noqa: E402
from scipy.stats import fisher_exact, mannwhitneyu  # noqa: E402

warnings.filterwarnings('ignore')
ROOT = '/path/to/RVFailure_scRNA_TCF4'
HERE = os.path.join(os.environ.get('PROJECT_ROOT', '/path/to/RVFailure_scRNA_TCF4'), 'results_GSE242102_validation')
sys.path.insert(0, ROOT + '/reconstruction/scripts')
from figure_style import apply_style  # noqa: E402

SEED, NPERM = 42, 10000

cc = [g.strip() for g in open(ROOT + '/bulk_RNAseq/results_bulk_RNAseq/gene_modules/CausalCore_KD142_positive.txt')
      if g.strip() and g.strip() != 'TCF4']
assert len(cc) == 142, len(cc)
regs = pickle.load(open(ROOT + '/reconstruction/pySCENIC_3rd/results_scenic_human/regulons.pkl', 'rb'))  # this project's own output (human pySCENIC regulons)
reg = [r for r in regs['signatures'] if getattr(r, 'name', '') == 'TCF4(+)'][0]
regulon = sorted(set(reg.gene2weight.keys()) - {'TCF4'})
assert len(regulon) == 42, len(regulon)

kd = pd.read_csv(ROOT + '/reconstruction/external_data/Xian2025/Xian2025_TCF4_KD_DEG.csv')
kd = kd.drop_duplicates('gene').set_index('gene').dropna(subset=['log2FC'])
fpkm = kd[['FPKM_CT1', 'FPKM_CT2', 'FPKM_KD1', 'FPKM_KD2']]
detected = fpkm.sum(axis=1) > 0
# check: in the authors' table, the undetected genes (FPKM 0 in all samples) are exactly those with log2FC = 0
assert ((kd.log2FC == 0) == ~detected).all()
assert kd.loc['TCF4', 'log2FC'] < -3          # log2FC < 0 = decreased by the knockdown


def concord(genes, universe):
    """Decreased genes (log2FC < 0) inside versus outside `genes`, within `universe` (a mask over the table)."""
    s = kd[universe]
    ins = s.index.isin(genes)
    a = int(((s.log2FC < 0) & ins).sum()); b = int(((s.log2FC >= 0) & ins).sum())
    c = int(((s.log2FC < 0) & ~ins).sum()); d = int(((s.log2FC >= 0) & ~ins).sum())
    or1, p1 = fisher_exact([[a, b], [c, d]], alternative='greater')
    _, p2 = fisher_exact([[a, b], [c, d]], alternative='two-sided')
    mw = mannwhitneyu(s.log2FC[ins], s.log2FC[~ins], alternative='two-sided').pvalue
    sig = s[ins & (s.FDR < 0.05)]
    return dict(universe=int(len(s)), n_in=a + b, dec=a, pct=100 * a / (a + b), bg_pct=100 * c / (c + d),
                OR=or1, P_one=p1, P_two=p2, MWU_two=mw, median_in=float(s.log2FC[ins].median()),
                median_bg=float(s.log2FC[~ins].median()), fdr05=int(len(sig)), fdr05_dec=int((sig.log2FC < 0).sum()))


def prerank(genes, universe):
    """Preranked GSEA of `genes` within `universe`; rank score = -log2FC (not reported in the manuscript)."""
    s = kd[universe]
    rnk = pd.DataFrame({'gene': s.index, 'score': -s.log2FC.values})   # positive = TCF4-high (control) side, as in Figure 3B
    rnk = rnk.sort_values('score', ascending=False).reset_index(drop=True)
    res = gp.prerank(rnk=rnk, gene_sets={'set': list(genes)}, min_size=5, max_size=1000,
                     permutation_num=NPERM, seed=SEED, outdir=None, no_plot=True)
    r = res.results['set']
    return dict(NES=float(r['nes']), P=float(r['pval']))


allg = pd.Series(True, index=kd.index)
# 'v5_all_genes': universe = every gene of the table (not reported in the manuscript);
# 'detected': universe = the detected genes (Supplemental Figure S1D)
out = {
    'note': 'GSE242102 author DE table; detected = FPKM > 0 in at least one of 4 samples',
    'n_genes_table': int(len(kd)), 'n_undetected': int((~detected).sum()),
    'CausalCore': {'v5_all_genes': concord(cc, allg), 'detected': concord(cc, detected),
                   'prerank_detected': prerank(cc, detected)},
    'Regulon42': {'v5_all_genes': concord(regulon, allg), 'detected': concord(regulon, detected),
                  'prerank_detected': prerank(regulon, detected)},
    'CausalCore_not_quantified': sorted(set(cc) - set(kd.index)),
    'CausalCore_undetected': sorted(set(cc) & set(kd.index[~detected])),
}
json.dump(out, open(os.path.join(HERE, 'analysis', 'xian_concordance_v6.json'), 'w'), indent=1)
for k in ('CausalCore', 'Regulon42'):
    for u in ('v5_all_genes', 'detected'):
        x = out[k][u]
        print('%-10s %-13s %d/%d decreased (%.1f%%) vs %.1f%%  OR %.2f  P1 %.2e  P2 %.2e  MWU %.2e  FDR<.05 %d (dec %d)'
              % (k, u, x['dec'], x['n_in'], x['pct'], x['bg_pct'], x['OR'], x['P_one'], x['P_two'], x['MWU_two'],
                 x['fdr05'], x['fdr05_dec']))
    print('%-10s prerank (detected): NES %.2f, P %.4g' % (k, out[k]['prerank_detected']['NES'],
                                                         out[k]['prerank_detected']['P']))

# ── Plot for Supplemental Figure S1D (left: log2FC of the detected genes; right: percentage decreased)
apply_style(supplementary=True)
s = kd[detected]
groups = [('Other\ngenes', s.log2FC[~s.index.isin(cc) & ~s.index.isin(regulon)].values, '#9E9E9E'),
          ('Regulon\n(n = %d)' % int(s.index.isin(regulon).sum()), s.log2FC[s.index.isin(regulon)].values, '#6BAED6'),
          ('CausalCore\n(n = %d)' % int(s.index.isin(cc).sum()), s.log2FC[s.index.isin(cc)].values, '#2171B5')]
fig = plt.figure(figsize=(5.2, 2.5))
ax1 = fig.add_axes([0.13, 0.22, 0.42, 0.74])   # fixed axes positions (not changed by the layout settings of apply_style)
ax2 = fig.add_axes([0.72, 0.22, 0.27, 0.74])
for i, (lab, vals, col) in enumerate(groups):
    vals = np.clip(vals, -4, 4)
    parts = ax1.violinplot(vals, positions=[i], widths=0.8, showextrema=False)
    for pc in parts['bodies']:
        pc.set_facecolor(col); pc.set_edgecolor('none'); pc.set_alpha(0.75)
    q1, med, q3 = np.percentile(vals, [25, 50, 75])
    ax1.vlines(i, q1, q3, color='k', lw=2.2); ax1.scatter([i], [med], color='white', s=10, zorder=3)
ax1.axhline(0, color='#555555', lw=0.6, ls='--')
ax1.set_xticks(range(3)); ax1.set_xticklabels([g[0] for g in groups])
ax1.set_ylabel('log$_2$FC, TCF4 shRNA vs control\n(GSE242102)')
ax1.set_ylim(-4.2, 4.2)
for sp in ('top', 'right'):
    ax1.spines[sp].set_visible(False)
d_cc, d_rg = out['CausalCore']['detected'], out['Regulon42']['detected']
bars = [('Other\ngenes', d_cc['bg_pct'], '#9E9E9E'), ('Regulon', d_rg['pct'], '#6BAED6'),
        ('Causal-\nCore', d_cc['pct'], '#2171B5')]
ax2.bar(range(3), [b[1] for b in bars], color=[b[2] for b in bars], width=0.7)
for i, b in enumerate(bars):
    ax2.text(i, b[1] + 2, '%.0f%%' % b[1], ha='center', va='bottom')
ax2.set_xticks(range(3)); ax2.set_xticklabels([b[0] for b in bars])
ax2.set_ylabel('Genes decreased by\nTCF4 shRNA (%)'); ax2.set_ylim(0, 100)
for sp in ('top', 'right'):
    ax2.spines[sp].set_visible(False)
os.makedirs(os.path.join(HERE, 'figures'), exist_ok=True)
fig.savefig(os.path.join(HERE, 'figures', 'S1D_draft_GSE242102.pdf'))
fig.savefig(os.path.join(HERE, 'figures', 'S1D_draft_GSE242102.png'), dpi=220)
print('figure written')
