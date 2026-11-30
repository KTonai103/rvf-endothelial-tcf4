#!/usr/bin/env python
"""HUVEC TCF4 knockdown bulk RNA-seq: count filtering and PyDESeq2 (KD1 and KD2 vs siCtrl).

Extracted, knockdown arm only, from the project notebook Nb13 (the notebook also processed an
experiment that is not part of this study). Logic and parameters are unchanged.

Inputs
  F10767_vx0229_raw_count.tsv   Cuffdiff gene-level counts from the sequencing facility (GEO processed file
  in GSE353873)
  or, to skip step 1, HUVEC_TCF4KD_filtered_counts_symbol.csv (GEO processed file in GSE353873;
  the exact PyDESeq2 input)
  Sample columns: siCtrl1-siCtrl4, TCF4KD11-TCF4KD14 (KD1), TCF4KD21-TCF4KD24 (KD2)
Outputs (in the --out folder)
  filtered_counts_KD_symbol.csv, filtered_counts_KD_ensembl.csv
  DEG_KD1_vs_siCtrl_{all,up,down}.csv, DEG_KD2_vs_siCtrl_{all,up,down}.csv,
  DEG_KD_combined_vs_siCtrl_{all,up,down}.csv
Used by: DEG_KD1_vs_siCtrl_all.csv and DEG_KD2_vs_siCtrl_all.csv are read by
  bulk_RNAseq/build_causalcore_142_canonical.py (CausalCore; Figure 3E, Supplemental Table S4),
  03_downstream/make_Fig3B_GSEA_KD1_KD2.py (Figure 3B) and 03_downstream/recompute_4axis_GSEA_2026-09-23.py
  (Figure 3D); the volcano plots of Supplemental Figure S1B-C show these two tables.
Not reported in the manuscript: the combined KD1 + KD2 versus siCtrl comparison (DEG_KD_combined_*; the
  article reports each siRNA separately) and the _up/_down lists (padj < 0.05 and |log2FC| > 1).
Environment: PyDESeq2 0.5.2 (see environment/); step 1 also needs pybiomart (0.2.0, Expanded Methods S2.10).
Gene annotation (step 1): ENSEMBL IDs are mapped to HGNC symbols by querying Ensembl BioMart at
  www.ensembl.org when the script runs. That host serves the current Ensembl release; no release is pinned.

Usage
  python KD_PyDESeq2.py --raw F10767_vx0229_raw_count.tsv --out results_bulk_RNAseq
  python KD_PyDESeq2.py --filtered HUVEC_TCF4KD_filtered_counts_symbol.csv --out results_bulk_RNAseq
"""
import argparse
from pathlib import Path

import pandas as pd
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats

SICTRL = [f'siCtrl{i}' for i in range(1, 5)]
KD1 = [f'TCF4KD1{i}' for i in range(1, 5)]
KD2 = [f'TCF4KD2{i}' for i in range(1, 5)]


def step1_filter(raw_path, out_dir):
    """Round Cuffdiff counts, map ENSEMBL -> HGNC symbol (pybiomart), keep genes with total count >= 10.

    Note: the symbol mapping queries Ensembl BioMart (www.ensembl.org) at run time. That host serves
    the current Ensembl release and no release is pinned here, so a run under a different Ensembl
    release can change a small number of mapped genes. The filtered matrix used in the article is
    deposited in GEO (HUVEC_TCF4KD_filtered_counts_symbol.csv, GSE353873); start from it with
    --filtered for an exact rerun.
    """
    from pybiomart import Dataset
    raw = pd.read_csv(raw_path, sep='\t', index_col=0)
    counts = raw.round().astype(int)
    # BioMart query at www.ensembl.org: the current Ensembl release at run time (not pinned)
    gene_map = Dataset(name='hsapiens_gene_ensembl', host='http://www.ensembl.org').query(
        attributes=['ensembl_gene_id', 'hgnc_symbol'])
    gene_map = gene_map.dropna(subset=['HGNC symbol'])
    gene_map = gene_map[gene_map['HGNC symbol'] != '']
    gene_map = gene_map.drop_duplicates(subset='Gene stable ID', keep='first')
    ens2sym = dict(zip(gene_map['Gene stable ID'], gene_map['HGNC symbol']))
    df = counts.copy()
    df['symbol'] = df.index.map(lambda x: ens2sym.get(x, ''))
    mapped = df[df['symbol'] != ''].drop_duplicates(subset='symbol', keep='first').set_index('symbol')
    nonzero = mapped.loc[mapped.sum(axis=1) > 0]
    filt = nonzero.loc[nonzero.sum(axis=1) >= 10]
    sym2ens = {v: k for k, v in ens2sym.items()}
    ens_ids = [sym2ens[s] for s in filt.index if s in sym2ens]
    filt.to_csv(out_dir / 'filtered_counts_KD_symbol.csv')
    counts.loc[counts.index.isin(ens_ids)].to_csv(out_dir / 'filtered_counts_KD_ensembl.csv')
    return filt


def run_deseq2(counts_sym, samples_a, samples_b, label_a, label_b):
    """PyDESeq2, design ~condition; positive log2FC = higher in label_b."""
    cols = samples_a + samples_b
    sub = counts_sym[cols].copy()
    metadata = pd.DataFrame({'condition': [label_a] * len(samples_a) + [label_b] * len(samples_b)}, index=cols)
    dds = DeseqDataSet(counts=sub.T, metadata=metadata, design="~condition")
    dds.deseq2()
    stat_res = DeseqStats(dds, contrast=['condition', label_b, label_a])
    stat_res.summary()
    res = stat_res.results_df.copy()
    res['symbol'] = res.index
    return res.sort_values('padj')


def save_deg(res, prefix, out_dir, padj_thr=0.05, lfc_thr=1.0):
    """Write all genes ({prefix}_all.csv) and the genes with padj < padj_thr and log2FC above lfc_thr
    ({prefix}_up.csv) or below -lfc_thr ({prefix}_down.csv). The _up/_down lists are not reported in
    the manuscript; the CausalCore thresholds are applied in build_causalcore_142_canonical.py."""
    sig = res[res['padj'] < padj_thr]
    res.to_csv(out_dir / f'{prefix}_all.csv')
    sig[sig['log2FoldChange'] > lfc_thr].to_csv(out_dir / f'{prefix}_up.csv')
    sig[sig['log2FoldChange'] < -lfc_thr].to_csv(out_dir / f'{prefix}_down.csv')


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--raw')
    g.add_argument('--filtered')
    ap.add_argument('--out', default='results_bulk_RNAseq')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    filt = step1_filter(a.raw, out) if a.raw else pd.read_csv(a.filtered, index_col=0)
    save_deg(run_deseq2(filt, SICTRL, KD1, 'siCtrl', 'TCF4KD1'), 'DEG_KD1_vs_siCtrl', out)
    save_deg(run_deseq2(filt, SICTRL, KD2, 'siCtrl', 'TCF4KD2'), 'DEG_KD2_vs_siCtrl', out)
    # KD1 and KD2 pooled versus siCtrl: not reported in the manuscript (each siRNA is reported separately)
    save_deg(run_deseq2(filt, SICTRL, KD1 + KD2, 'siCtrl', 'TCF4KD'), 'DEG_KD_combined_vs_siCtrl', out)


if __name__ == '__main__':
    main()
