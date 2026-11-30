#!/usr/bin/env python
"""
Nb12c: Cell type screening — combined plot of π₁ and PAB-versus-TAC DEG counts

Not reported in the manuscript. Redraws in one figure the per-cell-type π₁ written by
Nb12_CellType_Screening.py (human, PAB and TAC; disease vs control) and the PAB-versus-TAC DEG
counts written by Nb12b_PAB_vs_TAC_CellType_DE.py, and saves the per-model ranks. The manuscript
shows these quantities in Figure 1F (π₁ with 95% bootstrap CIs; A1_Pi1_Bootstrap_CI.py) and
Figure 1E (DEG counts; Nb12b); the figure and the CSV written here are not used for them.

Inputs (no h5ad is read):
  results_celltype_screening/{human,mouse_PAB,mouse_TAC}_pi1_by_celltype.csv  (Nb12)
  results_celltype_screening/pab_vs_tac_pi1_by_celltype.csv  (Nb12b)
Outputs:
  figures/Nb12c_CellType_Screening_Fig1CD.pdf  (not the manuscript's Figure 1C-D; the file
      name and the panel letters C and D are kept from the analysis)
  results_celltype_screening/Nb12c_summary.csv  (value and rank per metric, model and cell type)

Run (environment scrna-main-2026Feb; common/ on PYTHONPATH for Nb14_utils, see README):
  python 03_downstream/Nb12c_MultiMetric_CellType_Screening.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from Nb14_utils import setup_publication_style
setup_publication_style()

# ── Paths ──────────────────────────────────────────────────
BASE = '/path/to/RVFailure_scRNA_TCF4/reconstruction'
SCREENING_DIR = os.path.join(BASE, 'results_celltype_screening')
FIGDIR = os.path.join(BASE, 'figures')

# ── Short display names ───────────────────────────────────
SHORT = {
    'Cardiomyocytes': 'CM',
    'Endothelial Cells': 'EC',
    'Fibroblasts': 'Fib',
    'Lymphatic Endothelial Cells': 'LEC',
    'Lymphoid Immune Cells': 'Lymphoid',
    'Myeloid Immune Cells': 'Myeloid',
    'Neuronal Cells': 'Neuron',
    'Pericytes': 'Peri',
    'Smooth Muscle Cells': 'SMC',
    'Adipocytes': 'Adipo',
    'Endocardial/Epicardial Cells': 'EndoEpi',
    'Endocardial Cells': 'Endocard',
    'Epicardial Cells': 'Epicard',
}

EC_COLOR = '#E31A1C'
OTHER_COLORS = {'Human': '#4292C6', 'PAB': '#41AB5D', 'TAC': '#FE9929'}


# ══════════════════════════════════════════════════════════
# Data loading
# ══════════════════════════════════════════════════════════

def load_pi1_all():
    """Load π₁ data for all 3 models (Disease vs Control)."""
    files = {
        'Human': 'human_pi1_by_celltype.csv',
        'PAB': 'mouse_PAB_pi1_by_celltype.csv',
        'TAC': 'mouse_TAC_pi1_by_celltype.csv',
    }
    data = {}
    for model, fname in files.items():
        df = pd.read_csv(os.path.join(SCREENING_DIR, fname), index_col=0)
        df = df[df['pi1'].notna()].copy()
        df = df.sort_values('pi1', ascending=False)
        data[model] = df
    return data


def load_pab_vs_tac():
    """Load PAB vs TAC pseudobulk DE data (Nb12b)."""
    df = pd.read_csv(os.path.join(SCREENING_DIR, 'pab_vs_tac_pi1_by_celltype.csv'), index_col=0)
    df = df.sort_values('n_deg_005', ascending=False)
    return df


# ══════════════════════════════════════════════════════════
# Visualization
# ══════════════════════════════════════════════════════════

def plot_fig1cd(pi1_data, pab_tac, outpath):
    """Draw the combined figure: π₁ per model (panels 0-2, letter C) and PAB-vs-TAC DEG counts (panel 3, letter D)."""

    fig, axes = plt.subplots(1, 4, figsize=(16, 5),
                             gridspec_kw={'width_ratios': [1, 1, 1, 1.2],
                                          'wspace': 0.35})

    # ── Panels 0-2: π₁ per model (panel letter C) ──
    for ax_idx, (model, df) in enumerate(pi1_data.items()):
        ax = axes[ax_idx]
        cts = df.index.tolist()
        vals = df['pi1'].values
        labels = [SHORT.get(ct, ct) for ct in cts]
        colors = [EC_COLOR if ct == 'Endothelial Cells' else OTHER_COLORS[model] for ct in cts]

        bars = ax.barh(range(len(cts)), vals, color=colors, edgecolor='white', linewidth=0.5)

        ax.set_yticks(range(len(cts)))
        ax.set_yticklabels(labels, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel('π₁', fontsize=10)
        ax.set_title(model, fontsize=12, fontweight='bold')
        ax.set_xlim(0, 1.0)
        ax.axvline(x=0, color='black', linewidth=0.5)

        # Bold EC label
        for tick in ax.get_yticklabels():
            if tick.get_text() == 'EC':
                tick.set_fontweight('bold')
                tick.set_color(EC_COLOR)

        # Add value labels for top 3
        for i, (val, ct) in enumerate(zip(vals, cts)):
            if i < 3:
                ax.text(val + 0.02, i, f'{val:.2f}', va='center', fontsize=8,
                        fontweight='bold' if ct == 'Endothelial Cells' else 'normal',
                        color=EC_COLOR if ct == 'Endothelial Cells' else '#333')

        # Rank annotation
        rank = list(cts).index('Endothelial Cells') + 1 if 'Endothelial Cells' in cts else '?'
        ax.text(0.95, 0.95, f'EC: #{rank}', transform=ax.transAxes,
                ha='right', va='top', fontsize=10, fontweight='bold', color=EC_COLOR,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#FFEEEE', edgecolor=EC_COLOR, alpha=0.8))

    # ── Panel 3: PAB-vs-TAC DEG count (panel letter D) ──
    ax = axes[3]
    cts = pab_tac.index.tolist()
    degs = pab_tac['n_deg_005'].values
    labels = [SHORT.get(ct, ct) for ct in cts]
    colors = [EC_COLOR if ct == 'Endothelial Cells' else '#9ECAE1' for ct in cts]

    bars = ax.barh(range(len(cts)), degs, color=colors, edgecolor='white', linewidth=0.5)

    ax.set_yticks(range(len(cts)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel('DEGs (PAB vs TAC, padj < 0.05)', fontsize=9)
    ax.set_title('RV vs LV divergence', fontsize=12, fontweight='bold')

    for tick in ax.get_yticklabels():
        if tick.get_text() == 'EC':
            tick.set_fontweight('bold')
            tick.set_color(EC_COLOR)

    # Value labels
    for i, (val, ct) in enumerate(zip(degs, cts)):
        ax.text(val + 50, i, f'{val:,}', va='center', fontsize=8,
                fontweight='bold' if ct == 'Endothelial Cells' else 'normal',
                color=EC_COLOR if ct == 'Endothelial Cells' else '#333')

    # The "EC: #1" label of this panel is fixed text (the rank is not computed here;
    # main() prints the computed rank).
    ax.text(0.95, 0.95, 'EC: #1', transform=ax.transAxes,
            ha='right', va='top', fontsize=10, fontweight='bold', color=EC_COLOR,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#FFEEEE', edgecolor=EC_COLOR, alpha=0.8))

    # Panel labels
    for i, label in enumerate(['C', 'C', 'C', 'D']):
        if i == 0:
            axes[i].text(-0.15, 1.08, label, transform=axes[i].transAxes,
                         fontsize=16, fontweight='bold', va='top')

    axes[3].text(-0.15, 1.08, 'D', transform=axes[3].transAxes,
                 fontsize=16, fontweight='bold', va='top')

    fig.suptitle('Cell Type Disease Responsiveness', fontsize=14, fontweight='bold', y=1.02)
    plt.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {outpath}")


# ══════════════════════════════════════════════════════════
# Summary CSV
# ══════════════════════════════════════════════════════════

def save_summary(pi1_data, pab_tac):
    """Save consolidated summary CSV."""
    rows = []

    # π₁ per model
    for model, df in pi1_data.items():
        for ct in df.index:
            rows.append({
                'metric': 'pi1',
                'model': model,
                'comparison': 'Disease_vs_Control',
                'cell_type': ct,
                'value': df.loc[ct, 'pi1'],
                'rank': list(df.index).index(ct) + 1,
            })

    # PAB vs TAC DEG count
    for ct in pab_tac.index:
        rows.append({
            'metric': 'DEG_count_PABvsTAC',
            'model': 'PAB_vs_TAC',
            'comparison': 'PAB_vs_TAC',
            'cell_type': ct,
            'value': pab_tac.loc[ct, 'n_deg_005'],
            'rank': list(pab_tac.index).index(ct) + 1,
        })

    out = pd.DataFrame(rows)
    path = os.path.join(SCREENING_DIR, 'Nb12c_summary.csv')
    out.to_csv(path, index=False)
    print(f"  Saved: {path} ({len(out)} rows)")


# ══════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("Nb12c: Cell Type Screening (combined π₁ / DEG-count plot)")
    print("  π₁ + PAB vs TAC DEG count")
    print("=" * 60)

    pi1_data = load_pi1_all()
    pab_tac = load_pab_vs_tac()

    # Print summary
    print("\n── π₁ Ranking (EC position) ──")
    for model, df in pi1_data.items():
        cts = df.index.tolist()
        ec_rank = cts.index('Endothelial Cells') + 1
        ec_val = df.loc['Endothelial Cells', 'pi1']
        print(f"  {model:6s}: EC = #{ec_rank}/{len(cts)}  (π₁ = {ec_val:.3f})")

    print("\n── PAB vs TAC DEG count ──")
    cts = pab_tac.index.tolist()
    ec_rank = cts.index('Endothelial Cells') + 1
    ec_degs = pab_tac.loc['Endothelial Cells', 'n_deg_005']
    print(f"  EC = #{ec_rank}/{len(cts)}  ({int(ec_degs):,} DEGs)")

    # Generate figure
    print("\n── Generating Figure ──")
    outpath = os.path.join(FIGDIR, 'Nb12c_CellType_Screening_Fig1CD.pdf')
    plot_fig1cd(pi1_data, pab_tac, outpath)

    # Save CSV
    print("\n── Saving CSV ──")
    save_summary(pi1_data, pab_tac)

    print("\n" + "=" * 60)
    print("Done.")


if __name__ == '__main__':
    main()
