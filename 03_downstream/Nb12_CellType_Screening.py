#!/usr/bin/env python
"""
Nb12: Cell type screening — disease-vs-control DE and Storey's π₁ per cell type

Used for Figure 1F and Supplemental Figure S5 (Expanded Methods S2.6):
  - the per-cell-type DE tables written here are read by A1_Pi1_Bootstrap_CI.py, whose π₁ and
    95% bootstrap CIs are plotted in Figure 1F;
  - the pi1 and n_sig (genes at adjusted P < 0.05) columns of *_pi1_by_celltype.csv are the π₁
    and DEG-count metrics of Supplemental Figure S5.

Methods:
  - Human: pseudobulk DE per cell type (decoupler pseudobulk of layers['counts'] by patient;
    patients with >= 10 cells of the type, >= 2 patients per condition; filter_by_expr with
    min_count = 10, min_total_count = 15; PyDESeq2, design ~ condition, Cook's-distance refit,
    Wald test, 4 Reduced vs 4 Preserved)
  - Mouse PAB/TAC: Wilcoxon rank-sum test per cell type on log-normalized expression (disease vs
    Sham; >= 30 cells per group; genes detected in >= 1% of the cells of the type)
  - Storey's π₁ per cell type = 1 − min over λ of π̂₀(λ) (λ = 0.05–0.95, step 0.05) on the
    unadjusted p-values; NaN when fewer than 20 p-values
  - Part 3, module scores of CausalCore_KD142_positive, KD_up and KD_down across all cell types:
    not reported in the manuscript (excluded because CausalCore and the other knockdown gene sets
    are derived from the TCF4 knockdown)

Inputs:
  h5ad/03_annotated/{human_RVF,mouse_PAB,mouse_TAC}_full_annotated.h5ad
  bulk_RNAseq/results_bulk_RNAseq/gene_modules/{CausalCore_KD142_positive,KD_up,KD_down}.txt (Part 3)
Outputs:
  results_celltype_screening/{human,mouse_PAB,mouse_TAC}_DE_<cell type>.csv  (read by A1)
  results_celltype_screening/{human,mouse_PAB,mouse_TAC}_pi1_by_celltype.csv
  results_celltype_screening/module_scores_all_celltypes.csv  (Part 3; not reported)
  figures/Nb12_pi1_celltype_ranking.pdf  (overview plot)
  figures/Nb12_module_scores_celltypes.pdf  (Part 3; not reported)

Run with decoupler 2.1.1 and PyDESeq2 0.5.4 (see README, Environments):
  python 03_downstream/Nb12_CellType_Screening.py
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
from scipy import stats
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats
import decoupler as dc

warnings.filterwarnings('ignore')

# ── Paths ──────────────────────────────────────────────────
BASE = '/path/to/RVFailure_scRNA_TCF4/reconstruction'
H5AD = os.path.join(BASE, 'h5ad/03_annotated')
MODULES = '/path/to/RVFailure_scRNA_TCF4/bulk_RNAseq/results_bulk_RNAseq/gene_modules'
OUTDIR = os.path.join(BASE, 'results_celltype_screening')
FIGDIR = os.path.join(BASE, 'figures')
os.makedirs(OUTDIR, exist_ok=True)
os.makedirs(FIGDIR, exist_ok=True)

MIN_CELLS_PER_SAMPLE = 10  # minimum cells per pseudobulk sample
MIN_CELLS_WILCOXON = 30    # minimum cells per group for Wilcoxon


# ── Helper: Storey's π₁ ───────────────────────────────────
def estimate_pi1(pvals, lambda_range=np.arange(0.05, 0.96, 0.05)):
    """Storey's π₁ = 1 − π₀, with π₀ = min over λ of π̂₀(λ) (Expanded Methods S2.6)."""
    pvals = np.array(pvals)
    pvals = pvals[~np.isnan(pvals)]
    if len(pvals) < 20:
        return np.nan
    m = len(pvals)

    # π̂₀(λ) = #{p > λ} / (m (1 − λ)) for λ = 0.05, 0.10, ..., 0.95
    pi0_hat = np.array([np.sum(pvals > lam) / (m * (1 - lam))
                        for lam in lambda_range])

    # π₀ = minimum of π̂₀(λ) over λ, clipped to [0, 1]. No bootstrap choice of λ is made;
    # the minimum is less conservative than a single bootstrap-selected λ (S2.6).
    min_pi0 = np.min(pi0_hat)
    pi0 = min(min_pi0, 1.0)
    pi0 = max(pi0, 0.0)

    return 1.0 - pi0


# ── Helper: Load gene modules ─────────────────────────────
def load_modules():
    """Load the knockdown gene modules used in Part 3 (not reported in the manuscript)."""
    modules = {}
    for name in ['CausalCore_KD142_positive', 'KD_up', 'KD_down']:
        fpath = os.path.join(MODULES, f'{name}.txt')
        if os.path.exists(fpath):
            with open(fpath) as f:
                modules[name] = [g.strip() for g in f.readlines() if g.strip()]
    return modules


# ══════════════════════════════════════════════════════════
# Part 1: Human pseudobulk DE per cell type → π₁
# ══════════════════════════════════════════════════════════
def human_pseudobulk_pi1(adata):
    """Run PyDESeq2 per cell type, return π₁ per cell type."""
    print('\n=== Human: Pseudobulk DE per cell type ===')
    cell_types = adata.obs['cell_type'].unique()
    results = {}

    for ct in sorted(cell_types):
        print(f'\n  {ct}:')
        sub = adata[adata.obs['cell_type'] == ct].copy()

        # Check samples per condition
        sample_counts = sub.obs.groupby(['patient_id', 'condition']).size().reset_index(name='n')
        sample_counts = sample_counts[sample_counts['n'] >= MIN_CELLS_PER_SAMPLE]

        n_preserved = sample_counts[sample_counts['condition'] == 'Preserved']['patient_id'].nunique()
        n_reduced = sample_counts[sample_counts['condition'] == 'Reduced']['patient_id'].nunique()
        print(f'    Samples with >={MIN_CELLS_PER_SAMPLE} cells: Preserved={n_preserved}, Reduced={n_reduced}')

        if n_preserved < 2 or n_reduced < 2:
            print(f'    SKIP: insufficient samples')
            results[ct] = {'n_cells': len(sub), 'n_genes_tested': 0,
                           'pi1': np.nan, 'n_sig': 0, 'reason': 'insufficient_samples'}
            continue

        # Create pseudobulk
        # Filter to samples with enough cells
        valid_samples = sample_counts['patient_id'].unique()
        sub = sub[sub.obs['patient_id'].isin(valid_samples)].copy()

        try:
            pdata = dc.pp.pseudobulk(
                sub,
                sample_col='patient_id',
                groups_col='cell_type',
                layer='counts',
            )
        except Exception as e:
            print(f'    SKIP: pseudobulk failed: {e}')
            results[ct] = {'n_cells': len(sub), 'n_genes_tested': 0,
                           'pi1': np.nan, 'n_sig': 0, 'reason': str(e)}
            continue

        # Filter genes (filter_by_expr inplace=True by default in dc 2.x)
        try:
            dc.pp.filter_by_expr(pdata, min_count=10, min_total_count=15)
        except Exception:
            # fallback: manual filter
            counts = pdata.X if not hasattr(pdata.X, 'toarray') else pdata.X.toarray()
            gene_counts = np.asarray(counts.sum(axis=0)).flatten()
            genes_keep = gene_counts >= 10
            pdata = pdata[:, genes_keep].copy()

        if pdata.shape[1] < 100:
            print(f'    SKIP: too few genes after filtering ({pdata.shape[1]})')
            results[ct] = {'n_cells': len(sub), 'n_genes_tested': pdata.shape[1],
                           'pi1': np.nan, 'n_sig': 0, 'reason': 'few_genes'}
            continue

        print(f'    Pseudobulk: {pdata.shape[0]} samples × {pdata.shape[1]} genes')

        # Run PyDESeq2
        try:
            counts_mat = pdata.X if not hasattr(pdata.X, 'toarray') else pdata.X.toarray()
            counts_df = pd.DataFrame(counts_mat, index=pdata.obs_names,
                                     columns=pdata.var_names).astype(int)
            meta = pdata.obs[['condition']].copy()
            meta['condition'] = meta['condition'].astype(str)

            dds = DeseqDataSet(counts=counts_df, metadata=meta,
                               design="~condition", refit_cooks=True, quiet=True)
            dds.deseq2()
            stat = DeseqStats(dds, contrast=['condition', 'Reduced', 'Preserved'], quiet=True)
            stat.summary()

            de_results = stat.results_df.copy()
            pvals = de_results['pvalue'].dropna().values

            pi1 = estimate_pi1(pvals)
            n_sig = (de_results['padj'] < 0.05).sum()

            print(f'    Genes tested: {len(pvals)}, π₁={pi1:.3f}, sig(padj<0.05)={n_sig}')

            results[ct] = {
                'n_cells': len(sub),
                'n_genes_tested': len(pvals),
                'pi1': pi1,
                'n_sig': n_sig,
                'mean_pval': np.mean(pvals),
                'reason': 'ok'
            }

            # Save full DE results
            de_results.to_csv(os.path.join(OUTDIR, f'human_DE_{ct.replace("/","_").replace(" ","_")}.csv'))

        except Exception as e:
            print(f'    ERROR: {e}')
            results[ct] = {'n_cells': len(sub), 'n_genes_tested': 0,
                           'pi1': np.nan, 'n_sig': 0, 'reason': str(e)}

    return pd.DataFrame(results).T


# ══════════════════════════════════════════════════════════
# Part 2: Mouse Wilcoxon per cell type → π₁
# ══════════════════════════════════════════════════════════
def mouse_wilcoxon_pi1(adata, model_name, disease_label):
    """Run Wilcoxon rank-sum per cell type (Disease vs Sham), return π₁."""
    print(f'\n=== {model_name}: Wilcoxon DE per cell type ===')
    cell_types = adata.obs['cell_type'].unique()
    results = {}

    for ct in sorted(cell_types):
        sub = adata[adata.obs['cell_type'] == ct].copy()
        n_disease = (sub.obs['condition'] == disease_label).sum()
        n_sham = (sub.obs['condition'] == 'Sham').sum()
        print(f'\n  {ct}: {n_disease} disease, {n_sham} sham')

        if n_disease < MIN_CELLS_WILCOXON or n_sham < MIN_CELLS_WILCOXON:
            print(f'    SKIP: too few cells')
            results[ct] = {'n_cells': len(sub), 'n_genes_tested': 0,
                           'pi1': np.nan, 'n_sig': 0, 'reason': 'few_cells'}
            continue

        # Use scanpy rank_genes_groups (Wilcoxon)
        # Work on log-normalized data
        sub_copy = sub.copy()
        if 'counts' in sub_copy.layers:
            sub_copy.X = sub_copy.layers['counts'].copy()
        sc.pp.normalize_total(sub_copy, target_sum=1e4)
        sc.pp.log1p(sub_copy)

        # Filter to expressed genes
        if hasattr(sub_copy.X, 'toarray'):
            expr_frac = (sub_copy.X.toarray() > 0).mean(axis=0)
        else:
            expr_frac = (sub_copy.X > 0).mean(axis=0)
        expressed = np.array(expr_frac >= 0.01).flatten()
        sub_copy = sub_copy[:, expressed].copy()

        try:
            sc.tl.rank_genes_groups(sub_copy, groupby='condition',
                                    groups=[disease_label], reference='Sham',
                                    method='wilcoxon', use_raw=False)

            de_df = sc.get.rank_genes_groups_df(sub_copy, group=disease_label)
            pvals = de_df['pvals'].dropna().values

            pi1 = estimate_pi1(pvals)
            n_sig = (de_df['pvals_adj'] < 0.05).sum()

            print(f'    Genes tested: {len(pvals)}, π₁={pi1:.3f}, sig={n_sig}')

            results[ct] = {
                'n_cells': len(sub),
                'n_genes_tested': len(pvals),
                'pi1': pi1,
                'n_sig': n_sig,
                'reason': 'ok'
            }

            # Save DE results
            de_df.to_csv(os.path.join(
                OUTDIR, f'{model_name}_DE_{ct.replace("/","_").replace(" ","_")}.csv'),
                index=False)

        except Exception as e:
            print(f'    ERROR: {e}')
            results[ct] = {'n_cells': len(sub), 'n_genes_tested': 0,
                           'pi1': np.nan, 'n_sig': 0, 'reason': str(e)}

    return pd.DataFrame(results).T


# ══════════════════════════════════════════════════════════
# Part 3: Module score projection across all cell types
# Not reported in the manuscript (excluded because CausalCore and the other knockdown
# gene sets are derived from the TCF4 knockdown).
# ══════════════════════════════════════════════════════════
def compute_module_scores(adata, modules, model_name):
    """Score each knockdown gene module per cell (sc.tl.score_genes) and summarize by cell type x condition."""
    print(f'\n=== {model_name}: Module score projection ===')

    # Work on normalized data
    adata_norm = adata.copy()
    if 'counts' in adata_norm.layers:
        adata_norm.X = adata_norm.layers['counts'].copy()
    sc.pp.normalize_total(adata_norm, target_sum=1e4)
    sc.pp.log1p(adata_norm)

    # Determine if mouse (capitalize first letter) or human (all caps)
    is_mouse = model_name.startswith('mouse')

    results = []
    for mod_name, genes in modules.items():
        if is_mouse:
            # Convert human gene names to mouse (Title case)
            genes_use = [g.capitalize() for g in genes]
        else:
            genes_use = [g.upper() for g in genes]

        # Filter to genes in dataset
        genes_in = [g for g in genes_use if g in adata_norm.var_names]
        if len(genes_in) < 3:
            print(f'  {mod_name}: only {len(genes_in)} genes found, skip')
            continue

        sc.tl.score_genes(adata_norm, gene_list=genes_in, score_name=f'{mod_name}_score',
                          use_raw=False)

        # Summarize by cell type × condition
        for ct in adata_norm.obs['cell_type'].unique():
            mask = adata_norm.obs['cell_type'] == ct
            scores = adata_norm.obs.loc[mask, f'{mod_name}_score']
            cond = adata_norm.obs.loc[mask, 'condition']

            for c in cond.unique():
                s = scores[cond == c]
                results.append({
                    'model': model_name, 'module': mod_name, 'cell_type': ct,
                    'condition': c, 'mean_score': s.mean(), 'std_score': s.std(),
                    'n_cells': len(s)
                })

    return pd.DataFrame(results)


# ══════════════════════════════════════════════════════════
# Part 4: Figures
# ══════════════════════════════════════════════════════════
def plot_pi1_ranking(pi1_dict, outpath):
    """Bar plot of π₁ per cell type for each model (overview; Figure 1F is drawn from A1's CSV)."""
    n_models = len(pi1_dict)
    fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 6))
    if n_models == 1:
        axes = [axes]

    for ax, (model, df) in zip(axes, pi1_dict.items()):
        df_ok = df[df['reason'] == 'ok'].copy()
        if df_ok.empty:
            ax.set_title(f'{model}\n(no data)')
            continue
        df_ok = df_ok.sort_values('pi1', ascending=True)

        colors = ['#e74c3c' if 'Endothelial' in ct and 'Lymphatic' not in ct
                  else '#3498db' for ct in df_ok.index]

        ax.barh(range(len(df_ok)), df_ok['pi1'], color=colors)
        ax.set_yticks(range(len(df_ok)))
        ax.set_yticklabels(df_ok.index, fontsize=9)
        ax.set_xlabel('Storey\'s π₁ (1 − π₀)')
        ax.set_title(f'{model}')
        ax.axvline(0, color='grey', ls='--', lw=0.5)

        # Annotate π₁ values
        for i, (ct, row) in enumerate(df_ok.iterrows()):
            ax.text(row['pi1'] + 0.005, i, f'{row["pi1"]:.3f}', va='center', fontsize=8)

    fig.suptitle('Cell Type Screening: Storey\'s π₁ (disease response)', fontsize=14, y=1.02)
    plt.tight_layout()
    fig.savefig(outpath, bbox_inches='tight', dpi=150)
    plt.close()
    print(f'  Saved: {outpath}')


def plot_module_heatmap(mod_df, outpath):
    """Bar plots of the module-score difference (disease − control) per cell type (Part 3; not reported)."""
    if mod_df.empty:
        return

    models = mod_df['model'].unique()
    modules = mod_df['module'].unique()
    n_mods = len(modules)

    fig, axes = plt.subplots(len(models), n_mods,
                             figsize=(5 * n_mods, 4 * len(models)),
                             squeeze=False)

    for i, model in enumerate(models):
        mdf = mod_df[mod_df['model'] == model]
        conditions = sorted(mdf['condition'].unique())

        # For each module, compute disease - control mean per cell type
        for j, mod in enumerate(modules):
            ax = axes[i, j]
            mmdf = mdf[mdf['module'] == mod]

            if len(conditions) != 2:
                ax.set_title(f'{model}\n{mod}\n(conditions != 2)')
                continue

            disease_cond = [c for c in conditions if c != 'Sham' and c != 'Preserved'][0]
            control_cond = [c for c in conditions if c == 'Sham' or c == 'Preserved'][0]

            pivot_disease = mmdf[mmdf['condition'] == disease_cond].set_index('cell_type')['mean_score']
            pivot_control = mmdf[mmdf['condition'] == control_cond].set_index('cell_type')['mean_score']

            common_ct = sorted(set(pivot_disease.index) & set(pivot_control.index))
            delta = pivot_disease.loc[common_ct] - pivot_control.loc[common_ct]
            delta = delta.sort_values()

            colors = ['#e74c3c' if 'Endothelial' in ct and 'Lymphatic' not in ct
                      else '#3498db' for ct in delta.index]

            ax.barh(range(len(delta)), delta.values, color=colors)
            ax.set_yticks(range(len(delta)))
            ax.set_yticklabels(delta.index, fontsize=8)
            ax.set_xlabel(f'Δ score ({disease_cond} − {control_cond})')
            ax.set_title(f'{model}: {mod}')
            ax.axvline(0, color='grey', ls='--', lw=0.5)

    plt.tight_layout()
    fig.savefig(outpath, bbox_inches='tight', dpi=150)
    plt.close()
    print(f'  Saved: {outpath}')


# ══════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════
def main():
    print('=' * 60)
    print('Nb12: Cell Type Screening')
    print('=' * 60)

    modules = load_modules()
    print(f'Loaded {len(modules)} gene modules')

    pi1_results = {}
    all_module_scores = []

    # ── Human ──────────────────────────────────────────────
    print('\n>>> Loading Human full annotated...')
    adata_h = sc.read_h5ad(os.path.join(H5AD, 'human_RVF_full_annotated.h5ad'))
    print(f'  {adata_h.shape[0]} cells, {adata_h.obs["cell_type"].nunique()} cell types')

    pi1_h = human_pseudobulk_pi1(adata_h)
    pi1_h.to_csv(os.path.join(OUTDIR, 'human_pi1_by_celltype.csv'))
    pi1_results['Human'] = pi1_h

    mod_h = compute_module_scores(adata_h, modules, 'human_RVF')
    all_module_scores.append(mod_h)
    del adata_h

    # ── Mouse PAB ──────────────────────────────────────────
    print('\n>>> Loading Mouse PAB full annotated...')
    adata_pab = sc.read_h5ad(os.path.join(H5AD, 'mouse_PAB_full_annotated.h5ad'))
    print(f'  {adata_pab.shape[0]} cells, {adata_pab.obs["cell_type"].nunique()} cell types')

    pi1_pab = mouse_wilcoxon_pi1(adata_pab, 'mouse_PAB', 'PAB')
    pi1_pab.to_csv(os.path.join(OUTDIR, 'mouse_PAB_pi1_by_celltype.csv'))
    pi1_results['Mouse PAB'] = pi1_pab

    mod_pab = compute_module_scores(adata_pab, modules, 'mouse_PAB')
    all_module_scores.append(mod_pab)
    del adata_pab

    # ── Mouse TAC ──────────────────────────────────────────
    print('\n>>> Loading Mouse TAC full annotated...')
    adata_tac = sc.read_h5ad(os.path.join(H5AD, 'mouse_TAC_full_annotated.h5ad'))
    print(f'  {adata_tac.shape[0]} cells, {adata_tac.obs["cell_type"].nunique()} cell types')

    pi1_tac = mouse_wilcoxon_pi1(adata_tac, 'mouse_TAC', 'TAC')
    pi1_tac.to_csv(os.path.join(OUTDIR, 'mouse_TAC_pi1_by_celltype.csv'))
    pi1_results['Mouse TAC'] = pi1_tac

    mod_tac = compute_module_scores(adata_tac, modules, 'mouse_TAC')
    all_module_scores.append(mod_tac)
    del adata_tac

    # ── Combine & Save ─────────────────────────────────────
    all_mod = pd.concat(all_module_scores, ignore_index=True)
    all_mod.to_csv(os.path.join(OUTDIR, 'module_scores_all_celltypes.csv'), index=False)

    # ── Summary table ──────────────────────────────────────
    print('\n' + '=' * 60)
    print('π₁ RANKING SUMMARY')
    print('=' * 60)
    for model, df in pi1_results.items():
        print(f'\n--- {model} ---')
        df_ok = df[df['reason'] == 'ok'].sort_values('pi1', ascending=False)
        for ct, row in df_ok.iterrows():
            marker = ' ★' if 'Endothelial' in ct and 'Lymphatic' not in ct else ''
            print(f'  {ct}: π₁={row["pi1"]:.3f}, sig={int(row["n_sig"])}, '
                  f'genes={int(row["n_genes_tested"])}{marker}')

    # ── Figures ────────────────────────────────────────────
    print('\n>>> Generating figures...')
    plot_pi1_ranking(pi1_results,
                     os.path.join(FIGDIR, 'Nb12_pi1_celltype_ranking.pdf'))
    plot_module_heatmap(all_mod,
                        os.path.join(FIGDIR, 'Nb12_module_scores_celltypes.pdf'))

    print('\n✓ Nb12 complete')


if __name__ == '__main__':
    main()
