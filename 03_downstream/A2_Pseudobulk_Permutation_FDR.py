#!/usr/bin/env python
"""
A2: Exact label-permutation check of the human Vascular EC pseudobulk DE

Used for Expanded Methods S2.5 (exact label-permutation check of the PyDESeq2 results).

Inputs:
  h5ad/04_vascularEC/human_RVF_EC_for_scenic.h5ad  (human Vascular EC pool)
  results_pseudobulk_DE/pseudobulk_DE_Reduced_vs_Preserved.csv  (PyDESeq2 results written by
      Nb08_Pseudobulk_DE.py)

Method (4 Reduced vs 4 Preserved patients):
  1. Sum adata.raw.X (adata.X if .raw is absent) over each patient's cells and convert the
     per-patient profiles to log2(CPM + 1).
  2. For each gene, compute the Welch t statistic for the observed labels and for all
     C(8,4) = 70 label assignments.
  3. Two-sided empirical p = fraction of assignments with |t| >= observed |t|;
     empirical FDR = Benjamini-Hochberg over all tested genes.

Outputs:
  results_pseudobulk_DE/permutation_FDR.csv  (all tested genes)
  results_pseudobulk_DE/permutation_FDR_summary.csv  (genes with PyDESeq2 padj < 0.05:
      log2FoldChange, nominal padj, empirical p, empirical FDR)
  figures/A2_permutation_FDR_comparison.pdf

S2.5 reports, from these outputs, how many of the padj < 0.05 genes reach empirical p <= 0.05
and the empirical FDR. The "robust" label (empirical p < 0.10) in the printout and the PDF is
not reported in the manuscript.

Run (environment scrna-main-2026Feb), after Nb08_Pseudobulk_DE.py:
  python 03_downstream/A2_Pseudobulk_Permutation_FDR.py
"""

import os
import warnings
import itertools
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import scanpy as sc

warnings.filterwarnings('ignore')

# ── Paths ──
BASE = '/path/to/RVFailure_scRNA_TCF4/reconstruction'
H5AD_PATH = os.path.join(BASE, 'h5ad/04_vascularEC/human_RVF_EC_for_scenic.h5ad')
DE_PATH = os.path.join(BASE, 'results_pseudobulk_DE/pseudobulk_DE_Reduced_vs_Preserved.csv')
OUT_DIR = os.path.join(BASE, 'results_pseudobulk_DE')
FIG_DIR = os.path.join(BASE, 'figures')

PADJ_CUTOFF = 0.05


def main():
    print("=" * 60)
    print("A-2: Pseudobulk Permutation FDR")
    print("=" * 60)

    # ── 1. Load h5ad and create pseudobulk ──
    print("\n1. Loading h5ad and creating pseudobulk profiles...")
    adata = sc.read_h5ad(H5AD_PATH)
    print(f"   Cells: {adata.n_obs}, Genes: {adata.n_vars}")

    # Matrix to aggregate: adata.raw.X if .raw is present, otherwise adata.X
    if adata.raw is not None:
        count_matrix = adata.raw.X
        gene_names = adata.raw.var_names
        print("   Using .raw counts")
    else:
        count_matrix = adata.X
        gene_names = adata.var_names
        print("   Using .X (check if raw counts)")

    # Convert sparse to dense if needed
    if hasattr(count_matrix, 'toarray'):
        count_matrix = count_matrix.toarray()

    # Print the maximum of a 100 x 100 block to show the scale of the input matrix
    max_val = np.max(count_matrix[:100, :100])
    print(f"   Max value in sample: {max_val:.2f}")

    # Identify patient IDs and conditions
    # Try different column names
    patient_col = None
    condition_col = None
    for col in ['patient_id', 'patient', 'sample', 'donor']:
        if col in adata.obs.columns:
            patient_col = col
            break
    for col in ['condition', 'disease', 'group', 'status']:
        if col in adata.obs.columns:
            condition_col = col
            break

    if patient_col is None or condition_col is None:
        # Fallback: try to infer from sample column
        print(f"   Available obs columns: {list(adata.obs.columns[:15])}")
        # Use 'sample' as patient_id proxy
        if 'sample' in adata.obs.columns:
            patient_col = 'sample'
        if 'condition' in adata.obs.columns:
            condition_col = 'condition'

    print(f"   Patient column: {patient_col}")
    print(f"   Condition column: {condition_col}")

    patients = adata.obs[patient_col].unique()
    conditions = adata.obs[condition_col].unique()
    print(f"   Patients: {patients}")
    print(f"   Conditions: {conditions}")

    # Aggregate to pseudobulk (sum over each patient's cells)
    pseudobulk = {}
    patient_conditions = {}
    for patient in patients:
        mask = adata.obs[patient_col] == patient
        pseudobulk[patient] = count_matrix[mask].sum(axis=0)
        patient_conditions[patient] = adata.obs.loc[mask, condition_col].iloc[0]

    pseudobulk_df = pd.DataFrame(pseudobulk, index=gene_names).T
    print(f"   Pseudobulk matrix: {pseudobulk_df.shape}")

    # Convert to log2(CPM+1)
    lib_sizes = pseudobulk_df.sum(axis=1)
    cpm = pseudobulk_df.div(lib_sizes, axis=0) * 1e6
    log2cpm = np.log2(cpm + 1)
    print(f"   Log2(CPM+1) range: [{log2cpm.values.min():.2f}, {log2cpm.values.max():.2f}]")

    # ── 2. Load PyDESeq2 results ──
    print("\n2. Loading PyDESeq2 DE results...")
    de_results = pd.read_csv(DE_PATH, index_col=0)
    sig_genes = de_results[de_results['padj'] < PADJ_CUTOFF].index.tolist()
    print(f"   Total genes tested: {len(de_results)}")
    print(f"   Significant genes (padj<{PADJ_CUTOFF}): {len(sig_genes)}")

    # ── 3. Exact permutation test ──
    print("\n3. Running exact permutation test...")

    # Map patients to conditions
    patient_list = list(pseudobulk_df.index)
    n_patients = len(patient_list)
    n_disease = sum(1 for p in patient_list if patient_conditions[p] in ['Reduced', 'Disease', 'RVF'])

    # Identify disease condition name
    disease_cond = None
    for cond in conditions:
        if cond in ['Reduced', 'Disease', 'RVF']:
            disease_cond = cond
            break
    if disease_cond is None:
        disease_cond = conditions[0]
    print(f"   Disease condition: {disease_cond}")
    print(f"   n_disease={n_disease}, n_control={n_patients - n_disease}")

    # Original labels
    original_labels = np.array([1 if patient_conditions[p] == disease_cond else 0 for p in patient_list])

    # Generate all C(n, k) permutations
    all_perms = list(itertools.combinations(range(n_patients), n_disease))
    n_perms = len(all_perms)
    print(f"   Total unique permutations: {n_perms}")

    # Filter genes present in both DE results and pseudobulk
    common_genes = [g for g in de_results.index if g in log2cpm.columns]
    log2cpm_common = log2cpm[common_genes]
    print(f"   Common genes for testing: {len(common_genes)}")

    # Compute t-statistics for all genes under all permutations
    data_matrix = log2cpm_common.values  # (n_patients, n_genes)
    n_genes = data_matrix.shape[1]

    # Original t-statistics
    disease_mask = original_labels == 1
    control_mask = ~disease_mask

    def compute_t_stats(mask_d, mask_c, data):
        """Compute t-statistics for all genes given disease/control masks."""
        d_data = data[mask_d]
        c_data = data[mask_c]
        d_mean = d_data.mean(axis=0)
        c_mean = c_data.mean(axis=0)
        d_var = d_data.var(axis=0, ddof=1)
        c_var = c_data.var(axis=0, ddof=1)
        n_d = mask_d.sum()
        n_c = mask_c.sum()
        se = np.sqrt(d_var / n_d + c_var / n_c)
        se[se == 0] = np.inf
        t_stats = (d_mean - c_mean) / se
        return t_stats

    observed_t = compute_t_stats(disease_mask, control_mask, data_matrix)

    # Permutation t-statistics
    print("   Computing permutation statistics...")
    perm_t_abs = np.zeros((n_perms, n_genes))

    for i, perm in enumerate(all_perms):
        perm_labels = np.zeros(n_patients, dtype=bool)
        perm_labels[list(perm)] = True
        perm_t_abs[i] = np.abs(compute_t_stats(perm_labels, ~perm_labels, data_matrix))

    observed_t_abs = np.abs(observed_t)

    # Empirical p-values (two-sided)
    empirical_p = np.zeros(n_genes)
    for j in range(n_genes):
        empirical_p[j] = np.mean(perm_t_abs[:, j] >= observed_t_abs[j])

    # BH correction on empirical p-values
    from statsmodels.stats.multitest import multipletests
    _, empirical_fdr, _, _ = multipletests(empirical_p, method='fdr_bh')

    # ── 4. Assemble results ──
    print("\n4. Assembling results...")
    perm_results = pd.DataFrame({
        'gene': common_genes,
        'observed_t': observed_t,
        'empirical_p': empirical_p,
        'empirical_fdr': empirical_fdr,
        'nominal_pvalue': de_results.loc[common_genes, 'pvalue'].values,
        'nominal_padj': de_results.loc[common_genes, 'padj'].values,
        'log2FoldChange': de_results.loc[common_genes, 'log2FoldChange'].values,
    }).set_index('gene')

    # Save full results
    full_path = os.path.join(OUT_DIR, 'permutation_FDR.csv')
    perm_results.to_csv(full_path)
    print(f"   Saved: {full_path} ({len(perm_results)} genes)")

    # ── 5. Summary for the genes with PyDESeq2 padj < 0.05 ──
    # ("robust" = empirical p < 0.10; used only in this printout and the PDF, not in the manuscript)
    print("\n5. Comparing nominal vs permutation FDR for significant genes...")
    sig_in_perm = [g for g in sig_genes if g in perm_results.index]
    summary = perm_results.loc[sig_in_perm, [
        'log2FoldChange', 'nominal_padj', 'empirical_p', 'empirical_fdr'
    ]].copy()
    summary['nominal_sig'] = summary['nominal_padj'] < PADJ_CUTOFF
    summary['perm_sig_p005'] = summary['empirical_p'] < 0.05
    summary['perm_sig_fdr005'] = summary['empirical_fdr'] < 0.05
    summary = summary.sort_values('nominal_padj')

    summary_path = os.path.join(OUT_DIR, 'permutation_FDR_summary.csv')
    summary.to_csv(summary_path)
    print(f"   Saved: {summary_path}")

    print(f"\n   {'Gene':15s} {'LFC':>7s} {'nom.padj':>10s} {'perm.p':>8s} {'perm.FDR':>10s} {'robust':>7s}")
    print("   " + "-" * 62)
    n_robust = 0
    for gene in summary.index:
        row = summary.loc[gene]
        robust = "YES" if row['empirical_p'] < 0.10 else "no"
        if row['empirical_p'] < 0.10:
            n_robust += 1
        print(f"   {gene:15s} {row['log2FoldChange']:>+7.2f} {row['nominal_padj']:>10.2e} "
              f"{row['empirical_p']:>8.3f} {row['empirical_fdr']:>10.3f} {robust:>7s}")

    print(f"\n   Robust genes (perm p < 0.10): {n_robust}/{len(summary)}")

    # ── 6. Genome-wide permutation summary ──
    print("\n6. Genome-wide permutation summary...")
    n_nom_sig = (perm_results['nominal_padj'] < 0.05).sum()
    n_perm_sig = (perm_results['empirical_p'] < 0.05).sum()
    n_perm_fdr_sig = (perm_results['empirical_fdr'] < 0.05).sum()
    print(f"   Nominal padj < 0.05: {n_nom_sig}")
    print(f"   Permutation p < 0.05: {n_perm_sig}")
    print(f"   Permutation FDR < 0.05: {n_perm_fdr_sig}")

    # ── 7. Generate PDF ──
    print("\n7. Generating comparison PDF...")
    pdf_path = os.path.join(FIG_DIR, 'A2_permutation_FDR_comparison.pdf')

    with PdfPages(pdf_path) as pdf:
        # Page 1: Nominal vs Empirical p-value scatter
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # Panel A: -log10(nominal p) vs -log10(empirical p) for all genes
        ax = axes[0]
        valid = (perm_results['nominal_pvalue'] > 0) & (perm_results['empirical_p'] > 0)
        x = -np.log10(perm_results.loc[valid, 'nominal_pvalue'].values)
        y = -np.log10(perm_results.loc[valid, 'empirical_p'].values)
        ax.scatter(x, y, s=2, alpha=0.3, c='grey')

        # Highlight sig genes
        for gene in sig_in_perm:
            if gene in perm_results.index and valid.get(gene, False):
                gx = -np.log10(perm_results.loc[gene, 'nominal_pvalue'])
                gy = -np.log10(perm_results.loc[gene, 'empirical_p'])
                ax.scatter(gx, gy, s=40, c='red', zorder=5, edgecolors='black', linewidths=0.5)
                ax.annotate(gene, (gx, gy), fontsize=6, xytext=(3, 3),
                           textcoords='offset points')

        max_val = max(x.max(), y.max()) if len(x) > 0 else 5
        ax.plot([0, max_val], [0, max_val], 'k--', alpha=0.3, linewidth=0.8)
        ax.set_xlabel('-log10(nominal p-value)', fontsize=10)
        ax.set_ylabel('-log10(empirical p-value)', fontsize=10)
        ax.set_title('A. Nominal vs Permutation p-values', fontsize=11, fontweight='bold')

        # Panel B: Summary bar for sig genes
        ax = axes[1]
        if len(sig_in_perm) > 0:
            gene_labels = sig_in_perm[::-1]  # Reverse for bottom-up
            nom_vals = [-np.log10(max(summary.loc[g, 'nominal_padj'], 1e-300)) for g in gene_labels]
            perm_vals = [-np.log10(max(summary.loc[g, 'empirical_p'], 1e-300)) for g in gene_labels]

            y_pos = np.arange(len(gene_labels))
            bar_height = 0.35

            ax.barh(y_pos + bar_height/2, nom_vals, bar_height, label='Nominal padj', color='steelblue', alpha=0.8)
            ax.barh(y_pos - bar_height/2, perm_vals, bar_height, label='Permutation p', color='coral', alpha=0.8)

            # Add significance lines
            ax.axvline(-np.log10(0.05), color='black', linestyle='--', alpha=0.5, linewidth=0.8)
            ax.axvline(-np.log10(0.10), color='grey', linestyle=':', alpha=0.5, linewidth=0.8)
            ax.text(-np.log10(0.05) + 0.05, len(gene_labels) - 0.5, 'p=0.05', fontsize=7, alpha=0.6)
            ax.text(-np.log10(0.10) + 0.05, len(gene_labels) - 0.8, 'p=0.10', fontsize=7, alpha=0.4)

            ax.set_yticks(y_pos)
            ax.set_yticklabels(gene_labels, fontsize=9)
            ax.set_xlabel('-log10(p-value)', fontsize=10)
            ax.legend(fontsize=8, loc='lower right')

        ax.set_title('B. Significant Genes: Nominal vs Permutation', fontsize=11, fontweight='bold')

        fig.suptitle(f'Pseudobulk DE Permutation Validation (n=4 vs 4, {n_perms} exact permutations)',
                     fontsize=12, fontweight='bold', y=1.02)
        plt.tight_layout()
        pdf.savefig(fig, bbox_inches='tight')
        plt.close()

        # Page 2: Summary table
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.axis('off')

        table_data = []
        for gene in summary.index:
            row = summary.loc[gene]
            table_data.append([
                gene,
                f'{row["log2FoldChange"]:+.2f}',
                f'{row["nominal_padj"]:.2e}',
                f'{row["empirical_p"]:.3f}',
                f'{row["empirical_fdr"]:.3f}',
                'Yes' if row['empirical_p'] < 0.10 else 'No',
            ])

        tbl = ax.table(
            cellText=table_data,
            colLabels=['Gene', 'log2FC', 'Nominal padj', 'Perm. p', 'Perm. FDR', 'Robust\n(p<0.10)'],
            loc='center', cellLoc='center'
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(9)
        tbl.scale(1, 1.4)

        # Color robust genes
        for i, row_data in enumerate(table_data):
            if row_data[-1] == 'Yes':
                for j in range(len(row_data)):
                    tbl[i + 1, j].set_facecolor('#d4edda')
            else:
                for j in range(len(row_data)):
                    tbl[i + 1, j].set_facecolor('#f8d7da')

        ax.set_title(f'Permutation FDR Summary: {n_robust}/{len(summary)} genes robust (perm p < 0.10)',
                     fontsize=11, fontweight='bold', pad=20)
        plt.tight_layout()
        pdf.savefig(fig, bbox_inches='tight')
        plt.close()

    print(f"   Saved: {pdf_path}")
    print("\n" + "=" * 60)
    print(f"RESULT: {n_robust}/{len(summary)} significant genes pass permutation test (p<0.10)")
    print(f"NOTE: C(8,4)={n_perms} exact permutations used (exhaustive, not sampled)")
    print("=" * 60)


if __name__ == '__main__':
    main()
