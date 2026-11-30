#!/usr/bin/env python
"""
Nb14_Fig1D_apply_annotation.py: EC subtype labels
(step 2 of the EC subtype annotation for Figure 1D and Supplemental Figure S3)

Applies the leiden_ec cluster -> EC subtype maps below, which were assigned from the marker
plots of Nb14_Fig1D_EC_matrixplot.py, to the endothelial-lineage cells of each dataset, and
draws UMAPs, dot plots and matrixplots by subtype to check the result. In TAC, endocardial
and epicardial cells form one cluster ('Endocardial/Epicardial'). Figure 1D (PAB) and
Supplemental Figure S3 are drawn from the saved *_EC_annotated.h5ad files (column
ec_subtype) by plotting scripts that are not part of this release. The Vascular EC pool
used in the analyses is written separately, by Nb04_EC_Subclustering.ipynb.

Input:  h5ad/03_annotated/*_EC_all_leiden.h5ad   (from Nb14_Fig1D_EC_matrixplot.py)
Output: figures/Nb14_Fig1D_{model}_UMAP_annotated.pdf
        figures/Nb14_Fig1D_{model}_dotplot_annotated.pdf
        figures/Nb14_Fig1D_{model}_matrixplot_annotated.pdf
        h5ad/04_vascularEC/*_EC_annotated.h5ad   (obs['ec_subtype'])
        results_additional/Nb14_ec_subtype_annotation.json   (the maps below)

Run: python Nb14_Fig1D_apply_annotation.py   (scrna-main-2026Feb environment; imports
     Nb14_utils from common/, so add common/ to PYTHONPATH as described in the README)
"""

import os
import sys
import gc
import json
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

import scanpy as sc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from Nb14_utils import (
    read_h5ad_safe, BASE, H5AD_03, H5AD_04, FIGDIR,
    EC_SUBTYPE_PALETTE, ADDITIONAL,
)

# ══════════════════════════════════════════════════════════
# Marker genes as in Nb04, without the proliferation markers (for the check plots)
# ══════════════════════════════════════════════════════════

EC_MARKERS_MOUSE = {
    'Capillary':     ['Rgcc', 'Aqp1', 'Prdm1', 'Inmt', 'Aplnr', 'Fabp4', 'Cd36'],
    'Arterial':      ['Hey1', 'Sema3g', 'Dkk2'],
    'Venous':        ['Ackr1', 'Plvap'],
    'Lymphatic':     ['Lyve1', 'Prox1', 'Flt4', 'Ccl21a'],
    'Endocardial':   ['Npr3', 'Hapln1', 'Cdh11', 'Inhba', 'Nrg3'],
    'Epicardial':    ['Wt1', 'Tbx18', 'Upk3b', 'Msln'],
    'Pan-EC':        ['Pecam1', 'Cdh5', 'Vwf', 'Flt1'],
}

EC_MARKERS_HUMAN = {
    'Capillary':     ['RGCC', 'AQP1', 'APLNR', 'FABP4', 'CD36', 'CA4'],
    'Arterial':      ['HEY1', 'SEMA3G', 'DKK2'],
    'Venous':        ['ACKR1', 'PLVAP'],
    'Lymphatic':     ['LYVE1', 'PROX1', 'FLT4', 'CCL21', 'MMRN1'],
    'Endocardial':   ['NPR3', 'HAPLN1', 'CDH11', 'INHBA', 'NRG3'],
    'Epicardial':    ['WT1', 'TBX18', 'UPK3B'],
    'Pan-EC':        ['PECAM1', 'CDH5', 'VWF', 'FLT1'],
}

# ══════════════════════════════════════════════════════════
# leiden_ec cluster -> EC subtype (from the marker plots of Nb14_Fig1D_EC_matrixplot.py)
# ══════════════════════════════════════════════════════════

ANNOTATION_PAB = {
    '0': 'Capillary', '1': 'Capillary', '2': 'Capillary', '3': 'Capillary',
    '4': 'Capillary', '5': 'Capillary', '6': 'Capillary', '8': 'Capillary',
    '12': 'Capillary',
    '11': 'Arterial',
    '7':  'Venous',
    '10': 'Lymphatic',
    '9':  'Endocardial',
    '13': 'Epicardial',
}

ANNOTATION_TAC = {
    '0': 'Capillary', '1': 'Capillary', '2': 'Capillary', '3': 'Capillary',
    '4': 'Capillary', '5': 'Capillary', '7': 'Capillary', '9': 'Capillary',
    '10': 'Capillary', '11': 'Capillary', '14': 'Capillary', '15': 'Capillary',
    '13': 'Arterial',
    '6':  'Venous',
    '12': 'Lymphatic',
    '8':  'Endocardial/Epicardial',
}

ANNOTATION_HUMAN = {
    '0': 'Capillary', '1': 'Capillary', '2': 'Capillary',
    '6': 'Capillary', '7': 'Capillary', '8': 'Capillary',
    '4':  'Arterial',
    '5':  'Venous',
    '10': 'Lymphatic',
    '3':  'Endocardial',
    '11': 'Endocardial',
    '9':  'Epicardial',
}

# Subtype display order + colors
SUBTYPE_ORDER = ['Capillary', 'Arterial', 'Venous', 'Lymphatic',
                 'Endocardial', 'Endocardial/Epicardial', 'Epicardial']

SUBTYPE_COLORS = {
    'Capillary':              '#E64B35',
    'Arterial':               '#F39B7F',
    'Venous':                 '#4DBBD5',
    'Lymphatic':              '#00A087',
    'Endocardial':            '#8491B4',
    'Endocardial/Epicardial': '#7E6148',
    'Epicardial':             '#E18727',
    'Other':                  '#CCCCCC',
}

MODELS = [
    {'key': 'PAB',   'h5ad': 'mouse_PAB_EC_all_leiden.h5ad',
     'species': 'mouse', 'label': 'Mouse PAB (RV)', 'annotation': ANNOTATION_PAB},
    {'key': 'TAC',   'h5ad': 'mouse_TAC_EC_all_leiden.h5ad',
     'species': 'mouse', 'label': 'Mouse TAC (LV)', 'annotation': ANNOTATION_TAC},
    {'key': 'Human', 'h5ad': 'human_RVF_EC_all_leiden.h5ad',
     'species': 'human', 'label': 'Human RVF',      'annotation': ANNOTATION_HUMAN},
]


def process_model(model):
    key = model['key']
    markers = EC_MARKERS_HUMAN if model['species'] == 'human' else EC_MARKERS_MOUSE
    annotation = model['annotation']

    print(f"\n{'='*60}")
    print(f"  {model['label']}")
    print(f"{'='*60}")

    # ── Load ──
    path = os.path.join(H5AD_03, model['h5ad'])
    print(f"Loading: {model['h5ad']}")
    adata = read_h5ad_safe(path)
    print(f"  {adata.shape[0]:,} cells, {adata.obs['leiden_ec'].nunique()} clusters")

    # ── Apply annotation ──
    adata.obs['ec_subtype'] = adata.obs['leiden_ec'].astype(str).map(annotation)
    unmapped = adata.obs['ec_subtype'].isna().sum()
    if unmapped > 0:
        print(f"  WARNING: {unmapped} unmapped cells -> Other")
        adata.obs['ec_subtype'] = adata.obs['ec_subtype'].fillna('Other')

    # Set category order
    cats = [s for s in SUBTYPE_ORDER if s in adata.obs['ec_subtype'].unique()]
    if 'Other' in adata.obs['ec_subtype'].values:
        cats.append('Other')
    adata.obs['ec_subtype'] = pd.Categorical(adata.obs['ec_subtype'], categories=cats)

    print(f"\n  EC subtype distribution:")
    for st, n in adata.obs['ec_subtype'].value_counts().items():
        pct = n / adata.shape[0] * 100
        print(f"    {st}: {n:,} ({pct:.1f}%)")

    # ── Prepare for dotplot: log-normalized in .raw ──
    adata_proc = adata.copy()
    if 'counts' in adata_proc.layers:
        adata_proc.X = adata_proc.layers['counts'].copy()
    sc.pp.normalize_total(adata_proc, target_sum=1e4)
    sc.pp.log1p(adata_proc)
    adata.raw = adata_proc
    del adata_proc; gc.collect()

    # ── UMAP: leiden + annotated subtype side by side ──
    print("  Plotting UMAP ...")
    palette = [SUBTYPE_COLORS.get(c, '#CCCCCC') for c in cats]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    sc.pl.umap(adata, color='leiden_ec', ax=axes[0], show=False,
               legend_loc='on data', legend_fontsize=8, size=20,
               title=f'{model["label"]} — leiden_ec')
    sc.pl.umap(adata, color='ec_subtype', palette=palette, ax=axes[1],
               show=False, size=20, title=f'{model["label"]} — EC subtype')
    plt.tight_layout()
    out = os.path.join(FIGDIR, f'Nb14_Fig1D_{key}_UMAP_annotated.pdf')
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"    Saved: {os.path.basename(out)}")

    # ── Filter markers to available genes ──
    avail = set(adata.raw.var_names)
    markers_filtered = {}
    for subtype, genes in markers.items():
        valid = [g for g in genes if g in avail]
        if valid:
            markers_filtered[subtype] = valid

    # ── Dotplot by ec_subtype ──
    print("  Plotting Dotplot (by ec_subtype) ...")
    n_st = len(cats)
    fig_h = max(4, n_st * 0.5)
    dp = sc.pl.dotplot(adata, var_names=markers_filtered, groupby='ec_subtype',
                       dendrogram=False, standard_scale='var',
                       figsize=(14, fig_h), show=False, return_fig=True)
    out = os.path.join(FIGDIR, f'Nb14_Fig1D_{key}_dotplot_annotated.pdf')
    dp.savefig(out, dpi=150, bbox_inches='tight')
    plt.close('all')
    print(f"    Saved: {os.path.basename(out)}")

    # ── Matrixplot by ec_subtype ──
    print("  Plotting Matrixplot (by ec_subtype) ...")
    mp = sc.pl.matrixplot(adata, var_names=markers_filtered, groupby='ec_subtype',
                          dendrogram=False, standard_scale='var', cmap='Blues',
                          figsize=(14, fig_h), show=False, return_fig=True)
    out = os.path.join(FIGDIR, f'Nb14_Fig1D_{key}_matrixplot_annotated.pdf')
    mp.savefig(out, dpi=150, bbox_inches='tight')
    plt.close('all')
    print(f"    Saved: {os.path.basename(out)}")

    # ── Save annotated h5ad ──
    out_h5ad = os.path.join(H5AD_04, f'{model["h5ad"].replace("_EC_all_leiden", "_EC_annotated")}')
    adata_save = adata.copy()
    adata_save.raw = None
    adata_save.write_h5ad(out_h5ad)
    size_mb = os.path.getsize(out_h5ad) / 1e6
    print(f"    Saved h5ad: {os.path.basename(out_h5ad)} ({size_mb:.1f} MB)")

    del adata, adata_save
    gc.collect()


def main():
    print("=" * 60)
    print("Nb14_Fig1D: EC Subtype Annotation — Apply & Verify")
    print("=" * 60)

    for m in MODELS:
        process_model(m)

    # ── Save annotation mapping as JSON ──
    os.makedirs(ADDITIONAL, exist_ok=True)
    mappings = {
        'PAB': ANNOTATION_PAB,
        'TAC': ANNOTATION_TAC,
        'Human': ANNOTATION_HUMAN,
    }
    json_path = os.path.join(ADDITIONAL, 'Nb14_ec_subtype_annotation.json')
    with open(json_path, 'w') as f:
        json.dump(mappings, f, indent=2, ensure_ascii=False)
    print(f"\nAnnotation JSON: {json_path}")

    print("\n" + "=" * 60)
    print("Check plots:")
    print("=" * 60)
    for m in MODELS:
        k = m['key']
        print(f"  {k}:")
        print(f"    UMAP:       Nb14_Fig1D_{k}_UMAP_annotated.pdf")
        print(f"    Dotplot:    Nb14_Fig1D_{k}_dotplot_annotated.pdf")
        print(f"    Matrixplot: Nb14_Fig1D_{k}_matrixplot_annotated.pdf")


if __name__ == '__main__':
    main()
