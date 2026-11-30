#!/usr/bin/env python
"""
Nb12b: PAB vs TAC pseudobulk DE per cell type

Used for Figure 1E (number of PAB-versus-TAC DEGs per cell type at padj < 0.05;
Expanded Methods S2.6).

Design: all four PAB samples vs all four TAC samples (Sham samples included; 4 vs 4)
Method: Per cell type, sum counts per sample (samples with >= 10 cells of the type; >= 3
        samples per model); keep genes with a non-zero count in >= 3 samples and a total count
        >= 15; PyDESeq2 Wald test (design ~ model, PAB vs TAC, Cook's-distance refit);
        DEGs at Benjamini-Hochberg padj < 0.05 (n_deg_005) and < 0.1 (n_deg_01); Storey's π₁.
Input:  h5ad/03_annotated/mouse_PAB_TAC_full_annotated.h5ad
        (58,564 cells = PAB 31,315 + TAC 27,249; Supplemental Table S1)
Output: results_celltype_screening/pab_vs_tac_DE_<cell type>.csv  (full DE table per cell type)
        results_celltype_screening/pab_vs_tac_pseudobulk_all_celltypes.csv
        results_celltype_screening/pab_vs_tac_pi1_by_celltype.csv
            (the Figure 1E panel is drawn from its n_deg_005 column by a plotting script that
            is not included)
        figures/Nb12b_PAB_vs_TAC_celltype_DEG.pdf  (overview plot)
Not reported in the manuscript: the PAB-versus-TAC π₁ (pi1 column; second page of the PDF)
and the padj < 0.1 count.

Run (environment scrna-main-2026Feb):
  python 03_downstream/Nb12b_PAB_vs_TAC_CellType_DE.py
"""

import os
import warnings
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats

warnings.filterwarnings('ignore')

# ── Paths ──────────────────────────────────────────────────
BASE = '/path/to/RVFailure_scRNA_TCF4/reconstruction'
H5AD = os.path.join(BASE, 'h5ad/03_annotated/mouse_PAB_TAC_full_annotated.h5ad')
OUTDIR = os.path.join(BASE, 'results_celltype_screening')
FIGDIR = os.path.join(BASE, 'figures')
os.makedirs(OUTDIR, exist_ok=True)
os.makedirs(FIGDIR, exist_ok=True)

MIN_CELLS_PER_SAMPLE = 10  # minimum cells per pseudobulk sample
MIN_SAMPLES_PER_GROUP = 3  # minimum samples per condition (PAB or TAC)


# ── Helper: Storey's π₁ ───────────────────────────────────
def estimate_pi1(pvals, lambda_range=np.arange(0.05, 0.96, 0.05)):
    """Storey's π₁ = 1 − π₀, with π₀ = min over λ of π̂₀(λ), clipped to [0, 1] (as in Nb12)."""
    pvals = np.array(pvals)
    pvals = pvals[~np.isnan(pvals)]
    if len(pvals) < 20:
        return np.nan
    m = len(pvals)
    pi0_hat = np.array([np.sum(pvals > lam) / (m * (1 - lam))
                        for lam in lambda_range])
    pi0 = min(np.min(pi0_hat), 1.0)
    pi0 = max(pi0, 0.0)
    return 1.0 - pi0


# ══════════════════════════════════════════════════════════
# Pseudobulk DE per cell type: PAB (4) vs TAC (4)
# ══════════════════════════════════════════════════════════
def pseudobulk_pab_vs_tac(adata):
    """PyDESeq2 per cell type: PAB vs TAC (model column, 4v4)."""
    print('\n=== Pseudobulk DE: PAB vs TAC per cell type ===')
    cell_types = sorted(adata.obs['cell_type'].unique())
    results = {}
    all_de = {}

    for ct in cell_types:
        print(f'\n  [{ct}]')
        sub = adata[adata.obs['cell_type'] == ct].copy()

        # Count cells per sample, filter samples with enough cells
        sample_counts = sub.obs.groupby('sample').size()
        valid_samples = sample_counts[sample_counts >= MIN_CELLS_PER_SAMPLE].index.tolist()
        sub = sub[sub.obs['sample'].isin(valid_samples)].copy()

        n_pab = sub.obs.loc[sub.obs['model'] == 'PAB', 'sample'].nunique()
        n_tac = sub.obs.loc[sub.obs['model'] == 'TAC', 'sample'].nunique()
        print(f'    Samples (>={MIN_CELLS_PER_SAMPLE} cells): PAB={n_pab}, TAC={n_tac}')

        if n_pab < MIN_SAMPLES_PER_GROUP or n_tac < MIN_SAMPLES_PER_GROUP:
            print(f'    SKIP: insufficient samples')
            results[ct] = {'n_cells': len(sub), 'n_genes_tested': 0,
                           'pi1': np.nan, 'n_deg_005': 0, 'n_deg_01': 0,
                           'reason': 'insufficient_samples'}
            continue

        # Create pseudobulk: sum counts per sample
        counts_raw = sub.layers['counts'] if 'counts' in sub.layers else sub.X
        if hasattr(counts_raw, 'toarray'):
            counts_raw = counts_raw.toarray()

        samples = sub.obs['sample'].values
        unique_samples = sorted(set(samples))
        pb_counts = {}
        pb_model = {}
        for s in unique_samples:
            mask = samples == s
            pb_counts[s] = counts_raw[mask].sum(axis=0)
            pb_model[s] = sub.obs.loc[sub.obs['sample'] == s, 'model'].iloc[0]

        counts_df = pd.DataFrame(pb_counts, index=sub.var_names).T.astype(int)
        meta = pd.DataFrame({'model': pb_model})
        meta['model'] = meta['model'].astype(str)

        # Filter genes: expressed in at least 3 samples
        gene_filter = (counts_df > 0).sum(axis=0) >= 3
        counts_df = counts_df.loc[:, gene_filter]

        # Additional: min total count
        gene_total = counts_df.sum(axis=0)
        counts_df = counts_df.loc[:, gene_total >= 15]

        if counts_df.shape[1] < 100:
            print(f'    SKIP: too few genes after filtering ({counts_df.shape[1]})')
            results[ct] = {'n_cells': len(sub), 'n_genes_tested': counts_df.shape[1],
                           'pi1': np.nan, 'n_deg_005': 0, 'n_deg_01': 0,
                           'reason': 'few_genes'}
            continue

        print(f'    Pseudobulk: {counts_df.shape[0]} samples × {counts_df.shape[1]} genes')

        # Run PyDESeq2
        try:
            dds = DeseqDataSet(counts=counts_df, metadata=meta,
                               design_factors="model", refit_cooks=True)
            dds.deseq2()
            stat = DeseqStats(dds, contrast=['model', 'PAB', 'TAC'], quiet=True)
            stat.summary()

            de_results = stat.results_df.copy()
            pvals = de_results['pvalue'].dropna().values

            pi1 = estimate_pi1(pvals)
            n_deg_005 = (de_results['padj'] < 0.05).sum()
            n_deg_01 = (de_results['padj'] < 0.1).sum()

            print(f'    Genes tested: {len(pvals)}, π₁={pi1:.3f}, '
                  f'DEG(padj<0.05)={n_deg_005}, DEG(padj<0.1)={n_deg_01}')

            results[ct] = {
                'n_cells': len(sub),
                'n_genes_tested': len(pvals),
                'pi1': pi1,
                'n_deg_005': n_deg_005,
                'n_deg_01': n_deg_01,
                'mean_abs_lfc': np.abs(de_results['log2FoldChange'].dropna()).mean(),
                'reason': 'ok'
            }

            # Save full DE results for this cell type
            ct_safe = ct.replace('/', '_').replace(' ', '_')
            de_results.to_csv(os.path.join(OUTDIR, f'pab_vs_tac_DE_{ct_safe}.csv'))
            all_de[ct] = de_results

        except Exception as e:
            print(f'    ERROR: {e}')
            results[ct] = {'n_cells': len(sub), 'n_genes_tested': 0,
                           'pi1': np.nan, 'n_deg_005': 0, 'n_deg_01': 0,
                           'reason': str(e)}

    return pd.DataFrame(results).T, all_de


# ══════════════════════════════════════════════════════════
# Figures
# ══════════════════════════════════════════════════════════
def plot_results(summary_df, outpath):
    """Multi-panel figure: DEG count bar plot + π₁ ranking."""
    df_ok = summary_df[summary_df['reason'] == 'ok'].copy()
    if df_ok.empty:
        print('  No valid cell types to plot')
        return

    with PdfPages(outpath) as pdf:
        # ── Panel 1: DEG count bar plot (padj < 0.05) ──
        fig, ax = plt.subplots(figsize=(8, 6))
        df_sorted = df_ok.sort_values('n_deg_005', ascending=True)

        colors = ['#e74c3c' if 'Endothelial' in ct and 'Lymphatic' not in ct
                  else '#3498db' for ct in df_sorted.index]

        bars = ax.barh(range(len(df_sorted)), df_sorted['n_deg_005'].astype(int),
                        color=colors)
        ax.set_yticks(range(len(df_sorted)))
        ax.set_yticklabels(df_sorted.index, fontsize=10)
        ax.set_xlabel('Number of DEGs (padj < 0.05)')
        ax.set_title('PAB vs TAC: DEG count per cell type\n(PyDESeq2, 4 vs 4 samples)')

        # Annotate values
        for i, (ct, row) in enumerate(df_sorted.iterrows()):
            val = int(row['n_deg_005'])
            ax.text(val + max(df_sorted['n_deg_005']) * 0.01, i,
                    str(val), va='center', fontsize=9)

        # Legend
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor='#e74c3c', label='Endothelial Cells'),
                           Patch(facecolor='#3498db', label='Other')]
        ax.legend(handles=legend_elements, loc='lower right')

        plt.tight_layout()
        pdf.savefig(fig, bbox_inches='tight', dpi=150)
        plt.close()

        # ── Panel 2: π₁ ranking (PAB vs TAC π₁; not reported in the manuscript) ──
        fig, ax = plt.subplots(figsize=(8, 6))
        df_sorted = df_ok.sort_values('pi1', ascending=True)

        colors = ['#e74c3c' if 'Endothelial' in ct and 'Lymphatic' not in ct
                  else '#3498db' for ct in df_sorted.index]

        ax.barh(range(len(df_sorted)), df_sorted['pi1'], color=colors)
        ax.set_yticks(range(len(df_sorted)))
        ax.set_yticklabels(df_sorted.index, fontsize=10)
        ax.set_xlabel("Storey's π₁ (1 − π₀)")
        ax.set_title('PAB vs TAC: π₁ per cell type\n(proportion of true non-null p-values)')

        for i, (ct, row) in enumerate(df_sorted.iterrows()):
            ax.text(row['pi1'] + 0.005, i, f'{row["pi1"]:.3f}', va='center', fontsize=9)

        ax.axvline(0, color='grey', ls='--', lw=0.5)
        ax.legend(handles=legend_elements, loc='lower right')

        plt.tight_layout()
        pdf.savefig(fig, bbox_inches='tight', dpi=150)
        plt.close()

    print(f'  Saved: {outpath}')


# ══════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════
def main():
    print('=' * 60)
    print('Nb12b: PAB vs TAC — Cell Type Pseudobulk DE')
    print('=' * 60)

    # Load PAB+TAC integrated annotated h5ad
    print('\n>>> Loading mouse_PAB_TAC_full_annotated.h5ad...')
    adata = sc.read_h5ad(H5AD)
    print(f'  {adata.shape[0]:,} cells × {adata.shape[1]:,} genes')
    print(f'  Cell types: {sorted(adata.obs["cell_type"].unique())}')
    print(f'  Models: {adata.obs["model"].value_counts().to_dict()}')
    print(f'  Samples: {sorted(adata.obs["sample"].unique())}')

    # Run pseudobulk DE
    summary_df, all_de = pseudobulk_pab_vs_tac(adata)

    # Save summary
    summary_df.to_csv(os.path.join(OUTDIR, 'pab_vs_tac_pseudobulk_all_celltypes.csv'))

    # π₁ ranking
    pi1_df = summary_df[summary_df['reason'] == 'ok'][['n_cells', 'n_genes_tested',
                                                         'pi1', 'n_deg_005', 'n_deg_01',
                                                         'mean_abs_lfc']].copy()
    pi1_df = pi1_df.sort_values('pi1', ascending=False)
    pi1_df.to_csv(os.path.join(OUTDIR, 'pab_vs_tac_pi1_by_celltype.csv'))

    # Print summary
    print('\n' + '=' * 60)
    print('PAB vs TAC: Cell Type Ranking')
    print('=' * 60)
    print(f'\n{"Cell Type":<30} {"π₁":>6} {"DEG(0.05)":>10} {"DEG(0.1)":>9} {"Genes":>7}')
    print('-' * 65)
    for ct, row in pi1_df.iterrows():
        marker = ' ★' if 'Endothelial' in ct and 'Lymphatic' not in ct else ''
        print(f'{ct:<30} {row["pi1"]:>6.3f} {int(row["n_deg_005"]):>10} '
              f'{int(row["n_deg_01"]):>9} {int(row["n_genes_tested"]):>7}{marker}')

    # Plot
    print('\n>>> Generating figures...')
    plot_results(summary_df, os.path.join(FIGDIR, 'Nb12b_PAB_vs_TAC_celltype_DEG.pdf'))

    # Cleanup
    del adata
    print('\n✓ Nb12b complete')


if __name__ == '__main__':
    main()
