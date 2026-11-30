#!/usr/bin/env python
"""GO:BP over-representation of the human TCF4(+) regulon targets (Figure 3C; Expanded Methods S2.7).

Gene list: the targets of the TCF4(+) regulon of the definitive human pySCENIC reconstruction
(43 genes; TCF4 itself removed, 42 genes).
Background (universe): the genes detected in at least 3 cells of the human Vascular EC pool
(raw counts in .X of human_RVF_EC_for_scenic.h5ad).
Gene sets: the Enrichr library GO_Biological_Process_2025 (downloaded by gseapy.get_library).
Test: gseapy.enrich, hypergeometric test against the background, Benjamini-Hochberg adjusted P.

The table written here is read by fig0_regulon_GOBP_ORA.py, which writes the GO:BP table and the plot
of Figure 3C. The four terms with adjusted P < 0.05 are the terms tested by the four-axis GSEA of
Figure 3D (recompute_4axis_GSEA_2026-09-23.py). The run ends by printing those terms next to the
adjusted P values reported in the article (Results 3.3, Figure 3C).

Inputs (under ROOT):
  reconstruction/pySCENIC_3rd/results_scenic_human/regulons.pkl
      (02_pyscenic/definitive_human/Nb05_pySCENIC_human.py)
  reconstruction/h5ad/04_vascularEC/human_RVF_EC_for_scenic.h5ad
      (01_qc_integration/Nb04_EC_Subclustering.ipynb)
Output (under ROOT, or --out):
  reconstruction/results_regulon_ORA/regulon_ORA_results.csv
      one row per GO:BP term (gseapy columns, plus db = "GOBP"), sorted by adjusted P

Run (needs internet access for the gene-set library):
  python 03_downstream/regulon_GOBP_ORA.py [--out DIR]
"""
import argparse
import os
import pickle
import warnings

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import gseapy as gp

warnings.filterwarnings('ignore')
ROOT = os.environ.get('PROJECT_ROOT', '/path/to/RVFailure_scRNA_TCF4')
REGULONS = f'{ROOT}/reconstruction/pySCENIC_3rd/results_scenic_human/regulons.pkl'
H5AD = f'{ROOT}/reconstruction/h5ad/04_vascularEC/human_RVF_EC_for_scenic.h5ad'
LIBRARY = 'GO_Biological_Process_2025'
MIN_CELLS = 3

# adjusted P values of the four terms reported in the article (Results 3.3, Figure 3C)
ARTICLE = {
    'Negative Regulation of Endothelial Cell Proliferation (GO:0001937)': 9.4e-4,
    'Negative Regulation of Endothelial Cell Migration (GO:0010596)': 0.017,
    'Regulation of Dendrite Development (GO:0050773)': 0.017,
    'Regulation of Anatomical Structure Morphogenesis (GO:0022603)': 0.035,
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', default=f'{ROOT}/reconstruction/results_regulon_ORA',
                    help='output folder (default: reconstruction/results_regulon_ORA under ROOT)')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # 1. Gene list: TCF4(+) regulon targets, TCF4 removed
    regs = pickle.load(open(REGULONS, 'rb'))  # this project's own output (human pySCENIC regulons)
    reg = [r for r in regs['signatures'] if getattr(r, 'name', '') == 'TCF4(+)'][0]
    genes = sorted(set(reg.gene2weight.keys()) - {'TCF4'})
    assert len(genes) == 42, len(genes)

    # 2. Background: genes detected (count > 0) in at least MIN_CELLS cells of the human Vascular EC pool
    a = sc.read_h5ad(H5AD)
    X = a.X if sp.issparse(a.X) else sp.csr_matrix(a.X)
    n_cells = np.asarray((X > 0).sum(axis=0)).ravel()
    background = sorted(set(a.var_names[n_cells >= MIN_CELLS]))
    missing = sorted(set(genes) - set(background))
    print(f'gene list: {len(genes)} genes; background: {len(background)} genes '
          f'(detected in >= {MIN_CELLS} of {a.n_obs} cells); list genes not in background: {missing or "none"}')

    # 3. Over-representation test against the background
    lib = gp.get_library(name=LIBRARY, organism='Human')
    print(f'{LIBRARY}: {len(lib)} terms (gseapy {gp.__version__})')
    enr = gp.enrich(gene_list=genes, gene_sets=lib, background=background, outdir=None)
    res = enr.results.copy()
    res['Adjusted P-value'] = pd.to_numeric(res['Adjusted P-value'], errors='coerce')
    res['Genes'] = res['Genes'].map(lambda g: ';'.join(sorted(str(g).split(';'))))  # fixed order (gseapy's order varies between runs)
    res['db'] = 'GOBP'
    res = res.sort_values(['Adjusted P-value', 'P-value', 'Term']).reset_index(drop=True)
    out_csv = os.path.join(args.out, 'regulon_ORA_results.csv')
    res.to_csv(out_csv, index=False)
    print(f'saved {out_csv} ({len(res)} terms tested)')

    # 4. Terms with adjusted P < 0.05, next to the values in the article
    sig = res[res['Adjusted P-value'] < 0.05]
    print(f'\nadjusted P < 0.05: {len(sig)} terms')
    for _, row in sig.iterrows():
        art = ARTICLE.get(row['Term'])
        art_txt = f'article {art:.2g}' if art is not None else 'not in the article'
        print(f"  {row['Term']:70s} overlap {row['Overlap']:>6s}  adj. P {row['Adjusted P-value']:.2g}  ({art_txt})")
    same = (set(sig['Term']) == set(ARTICLE) and
            all(f'{sig.set_index("Term").loc[t, "Adjusted P-value"]:.2g}' == f'{v:.2g}' for t, v in ARTICLE.items()))
    print('\nmatches the article (same four terms, same adjusted P at two significant digits):', same)


if __name__ == '__main__':
    main()
