#!/usr/bin/env python3
"""
Nb08: Human Vascular EC pseudobulk differential expression (PyDESeq2)

Used for Expanded Methods S2.5 (human EC pseudobulk analysis). The genes at padj < 0.05 are the
input of the exact label-permutation check in A2_Pseudobulk_Permutation_FDR.py.

Input : reconstruction/h5ad/04_vascularEC/human_RVF_EC_for_scenic.h5ad
        (human Vascular EC pool; layers['counts'], obs condition and patient_id)
Method: Sum counts per patient (4 Reduced, 4 Preserved); keep genes with a non-zero count in at
        least 3 of the 8 pseudobulks; PyDESeq2 (design ~ condition, Cook's-distance refit), Wald
        test Reduced vs Preserved. lfc_shrink() is then applied, so the log2FoldChange column
        of the output is shrunken; pvalue and padj come from the Wald test and are not changed
        by the shrinkage.
Outputs (reconstruction/results_pseudobulk_DE/ unless stated):
  pseudobulk_DE_Reduced_vs_Preserved.csv  (S2.5; read by A2_Pseudobulk_Permutation_FDR.py)
  tcf4_targets_enrichment.csv  (one-sided Fisher's exact test of the human TCF4(+) regulon targets
                                among the padj < 0.05 genes; not reported in the manuscript)
  reconstruction/figures/Nb08_volcano_pseudobulk.pdf  (not reported in the manuscript)
  a short run log (md_path at the end of this script)

Run (environment scrna-main-2026Feb):
  python 03_downstream/Nb08_Pseudobulk_DE.py
"""

import scanpy as sc
import numpy as np
import pandas as pd
import pickle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import fisher_exact
import warnings
warnings.filterwarnings('ignore')

sc.settings.verbosity = 2

BASE_DIR = Path('/path/to/RVFailure_scRNA_TCF4')
VASC_DIR = BASE_DIR / 'reconstruction' / 'h5ad' / '04_vascularEC'
OUT_DIR = BASE_DIR / 'reconstruction' / 'results_pseudobulk_DE'
FIG_DIR = BASE_DIR / 'reconstruction' / 'figures'
SCENIC_DIR = BASE_DIR / 'reconstruction' / 'pySCENIC_3rd' / 'results_scenic_human'
MODULE_DIR = BASE_DIR / 'bulk_RNAseq' / 'results_bulk_RNAseq' / 'gene_modules'
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_tcf4_targets():
    """Human TCF4(+) regulon genes from the definitive human pySCENIC reconstruction (pySCENIC_3rd; S2.4)."""
    reg_path = SCENIC_DIR / 'regulons.pkl'
    if not reg_path.exists():
        print("  [WARN] regulons.pkl not found, skipping TCF4 enrichment")
        return None
    with open(reg_path, 'rb') as f:
        regulons = pickle.load(f)
    # Handle both dict format and list-of-GeneSignature format
    if isinstance(regulons, dict) and 'regulon_dict' in regulons:
        rd = regulons['regulon_dict']
        tcf4_keys = [k for k in rd if 'TCF4' in k]
        if tcf4_keys:
            targets = list(rd[tcf4_keys[0]])
            print(f"  TCF4 regulon: {tcf4_keys[0]}, {len(targets)} targets")
            return targets
    elif isinstance(regulons, (list, tuple)):
        for reg in regulons:
            name = reg.name if hasattr(reg, 'name') else str(reg)
            if 'TCF4' in name:
                genes = list(reg.genes) if hasattr(reg, 'genes') else []
                print(f"  TCF4 regulon: {name}, {len(genes)} targets")
                return genes
    print("  [WARN] TCF4 regulon not found in regulons.pkl")
    return None


def run_pseudobulk_de():
    vasc_path = VASC_DIR / 'human_RVF_EC_for_scenic.h5ad'
    if not vasc_path.exists():
        print("[SKIP] human_RVF_EC_for_scenic.h5ad not found")
        return None

    print("=" * 60)
    print("  Nb08: Human Pseudobulk DE (PyDESeq2)")
    print("=" * 60)

    adata = sc.read_h5ad(vasc_path)
    print(f"  Cells: {adata.n_obs:,}")
    print(f"  Conditions: {adata.obs['condition'].value_counts().to_dict()}")

    # grouping column: patient_id if present, otherwise sample
    group_col = 'patient_id' if 'patient_id' in adata.obs.columns else 'sample'
    print(f"  Grouping by: {group_col}")

    # --- 1. Pseudobulk aggregation (sum of counts per patient) ---
    if 'counts' in adata.layers:
        count_matrix = adata.layers['counts']
    else:
        count_matrix = adata.X

    if hasattr(count_matrix, 'toarray'):
        count_matrix = count_matrix.toarray()

    groups = adata.obs[group_col].values
    conditions = adata.obs['condition'].values
    unique_groups = np.unique(groups)

    pb_counts = {}
    pb_condition = {}
    for g in unique_groups:
        mask = groups == g
        pb_counts[g] = count_matrix[mask].sum(axis=0)
        pb_condition[g] = conditions[mask][0]

    pb_df = pd.DataFrame(pb_counts, index=adata.var_names).T
    pb_meta = pd.DataFrame({'condition': pb_condition})

    print(f"  Pseudobulk samples: {len(unique_groups)}")
    print(f"  Preserved: {sum(v == 'Preserved' for v in pb_condition.values())}")
    print(f"  Reduced: {sum(v == 'Reduced' for v in pb_condition.values())}")

    # --- 2. PyDESeq2 ---
    try:
        from pydeseq2.dds import DeseqDataSet
        from pydeseq2.ds import DeseqStats
    except ImportError:
        print("[ERROR] pydeseq2 not installed. pip install pydeseq2")
        print("  Falling back to Wilcoxon test...")
        _fallback_de(adata, OUT_DIR)
        del adata
        return None

    # filter: non-zero count in at least 3 pseudobulks
    gene_filter = (pb_df > 0).sum(axis=0) >= 3
    pb_df_filtered = pb_df.loc[:, gene_filter]
    print(f"  Genes after filter: {pb_df_filtered.shape[1]:,}")

    dds = DeseqDataSet(
        counts=pb_df_filtered,
        metadata=pb_meta,
        design_factors="condition",
        refit_cooks=True,
    )
    dds.deseq2()

    stat_res = DeseqStats(dds, contrast=["condition", "Reduced", "Preserved"])
    stat_res.summary()
    # pydeseq2 v0.5+ uses formulaic naming: "condition[T.Reduced]"
    lfc_coeffs = list(stat_res.LFC.columns) if hasattr(stat_res, 'LFC') else []
    coeff_name = None
    for c in lfc_coeffs:
        if 'Reduced' in c:
            coeff_name = c
            break
    if coeff_name is None:
        # Try legacy naming
        coeff_name = "condition_Reduced_vs_Preserved"
    print(f"  LFC shrinkage coeff: {coeff_name}")
    # shrinks log2FoldChange in results_df; pvalue and padj are left unchanged
    stat_res.lfc_shrink(coeff=coeff_name)

    results = stat_res.results_df.copy()
    results = results.sort_values('padj')

    # --- 3. Save results ---
    results.to_csv(OUT_DIR / 'pseudobulk_DE_Reduced_vs_Preserved.csv')

    n_sig = (results['padj'] < 0.05).sum()
    print(f"\n  Significant genes (padj<0.05): {n_sig}")
    print(f"  Expanded Methods S2.5 reports 13 genes at padj < 0.05")

    # Key genes
    for gene in ['APLNR', 'SMAD7', 'TCF4', 'ICA1L', 'FAM118A', 'LRRC4B', 'TMEM163']:
        if gene in results.index:
            r = results.loc[gene]
            sig = '***' if r['padj'] < 0.001 else '**' if r['padj'] < 0.01 else '*' if r['padj'] < 0.05 else 'n.s.'
            print(f"  {gene}: LFC={r['log2FoldChange']:.2f}, padj={r['padj']:.2e} {sig}")

    # --- 4. Volcano plot (not reported in the manuscript) ---
    fig, ax = plt.subplots(figsize=(8, 6))
    results['neg_log10_padj'] = -np.log10(results['padj'].clip(lower=1e-300))
    sig_mask = results['padj'] < 0.05

    ax.scatter(results.loc[~sig_mask, 'log2FoldChange'],
               results.loc[~sig_mask, 'neg_log10_padj'],
               c='grey', alpha=0.5, s=5, label='n.s.')
    ax.scatter(results.loc[sig_mask, 'log2FoldChange'],
               results.loc[sig_mask, 'neg_log10_padj'],
               c='red', alpha=0.7, s=15, label=f'padj<0.05 (n={sig_mask.sum()})')

    # Label key genes
    for gene in ['APLNR', 'SMAD7', 'TCF4', 'TMEM163']:
        if gene in results.index and results.loc[gene, 'padj'] < 0.1:
            ax.annotate(gene,
                        (results.loc[gene, 'log2FoldChange'],
                         results.loc[gene, 'neg_log10_padj']),
                        fontsize=9, fontweight='bold')

    ax.set_xlabel('log2 Fold Change (Reduced / Preserved)')
    ax.set_ylabel('-log10(padj)')
    ax.set_title('Pseudobulk DE: Human RV Vascular EC')
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'Nb08_volcano_pseudobulk.pdf', bbox_inches='tight', dpi=150)
    plt.close()
    print(f"  Volcano plot saved")

    del adata
    return results


def run_tcf4_enrichment(results):
    """One-sided Fisher's exact test of TCF4(+) regulon targets among the padj < 0.05 genes.

    Not reported in the manuscript.
    """
    if results is None:
        return

    tcf4_targets = load_tcf4_targets()
    if tcf4_targets is None:
        return

    print("\n" + "=" * 60)
    print("  TCF4 Targets Enrichment in DEGs")
    print("=" * 60)

    all_genes = set(results.dropna(subset=['padj']).index)
    sig_genes = set(results[results['padj'] < 0.05].index)
    tcf4_set = set(tcf4_targets) & all_genes

    # Fisher exact test
    a = len(sig_genes & tcf4_set)          # DEG & TCF4 target
    b = len(sig_genes - tcf4_set)          # DEG & not target
    c = len(tcf4_set - sig_genes)          # not DEG & target
    d = len(all_genes - sig_genes - tcf4_set)  # neither

    table = np.array([[a, b], [c, d]])
    odds, pval = fisher_exact(table, alternative='greater')

    print(f"  TCF4 targets in dataset: {len(tcf4_set)}")
    print(f"  DEGs (padj<0.05): {len(sig_genes)}")
    print(f"  Overlap: {a} genes")
    if a > 0:
        overlap_genes = sig_genes & tcf4_set
        for g in overlap_genes:
            r = results.loc[g]
            print(f"    {g}: LFC={r['log2FoldChange']:.2f}, padj={r['padj']:.2e}")
    print(f"  Fisher exact: OR={odds:.2f}, p={pval:.4e}")

    # Save enrichment result
    enrich_df = pd.DataFrame({
        'test': ['TCF4_targets_in_DEG'],
        'overlap': [a], 'deg_only': [b], 'target_only': [c], 'neither': [d],
        'odds_ratio': [odds], 'pvalue': [pval],
        'overlap_genes': [','.join(sig_genes & tcf4_set) if a > 0 else '']
    })
    enrich_df.to_csv(OUT_DIR / 'tcf4_targets_enrichment.csv', index=False)

    # Also check relaxed threshold (padj<0.1)
    sig_genes_10 = set(results[results['padj'] < 0.1].index)
    a10 = len(sig_genes_10 & tcf4_set)
    if a10 > a:
        print(f"\n  Relaxed (padj<0.1): {a10} TCF4 targets")
        for g in (sig_genes_10 & tcf4_set) - (sig_genes & tcf4_set):
            r = results.loc[g]
            print(f"    {g}: LFC={r['log2FoldChange']:.2f}, padj={r['padj']:.2e}")


def _fallback_de(adata, out_dir):
    """Fallback used only when PyDESeq2 is not installed: cell-level Wilcoxon test (not used in the manuscript)."""
    sc.tl.rank_genes_groups(adata, groupby='condition', reference='Preserved',
                            method='wilcoxon', key_added='de_wilcoxon')
    result = sc.get.rank_genes_groups_df(adata, group='Reduced', key='de_wilcoxon')
    result.to_csv(out_dir / 'pseudobulk_DE_wilcoxon_fallback.csv', index=False)
    print(f"  Wilcoxon DE saved (fallback). Install pydeseq2 for proper analysis.")


if __name__ == '__main__':
    results = run_pseudobulk_de()
    run_tcf4_enrichment(results)

    # short run log (date and output file names only)
    md_path = BASE_DIR / 'reconstruction' / 'Nb08_PROGRESS.md'
    with open(md_path, 'w') as f:
        f.write("# Nb08: Human Pseudobulk DE — run log\n\n")
        f.write(f"**Run date**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}\n\n")
        f.write("## Outputs\n\n")
        f.write("→ `results_pseudobulk_DE/pseudobulk_DE_Reduced_vs_Preserved.csv`\n\n")
        f.write("→ `results_pseudobulk_DE/tcf4_targets_enrichment.csv` TCF4 enrichment\n\n")
        f.write("## Status: ✅ done\n")
    print(f"\nProgress saved to {md_path}")
    print("Done.")
