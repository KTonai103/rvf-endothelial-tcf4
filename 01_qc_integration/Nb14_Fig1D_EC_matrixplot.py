#!/usr/bin/env python
"""
Nb14_Fig1D_EC_matrixplot.py: EC subclustering and marker plots
(step 1 of the EC subtype annotation for Figure 1D and Supplemental Figure S3)

For each dataset (PAB, TAC, Human), reads the annotated object, keeps every
endothelial-lineage cell (cell types whose name contains "endothelial", "endocardial" or
"epicardial"), reclusters these cells (log-normalization, 3,000 highly variable genes
[seurat_v3], PCA with 30 components, 15 neighbors, Leiden resolution 0.8; Expanded Methods
S2.3) and draws dot plots and matrixplots of EC subtype markers per cluster. The cluster ->
EC subtype labels are assigned from these plots and applied by
Nb14_Fig1D_apply_annotation.py (step 2).

The cells are selected by keyword because the cell-type labels differ between datasets:
  PAB:   Endothelial Cells, Lymphatic Endothelial Cells, Epicardial Cells
  TAC:   Endothelial Cells, Endocardial Cells, Lymphatic Endothelial Cells, Epicardial Cells
  Human: Endothelial Cells, Endocardial/Epicardial Cells, Lymphatic Endothelial Cells

Input:
  h5ad/03_annotated/*_full_annotated.h5ad   (from Nb03)

Output:
  figures/Nb14_Fig1D_{model}_UMAP_leiden.pdf   (leiden_ec clusters and Nb03 cell types)
  figures/Nb14_Fig1D_{model}_dotplot.pdf
  figures/Nb14_Fig1D_{model}_matrixplot.pdf
  figures/Nb14_Fig1D_cluster_summary.csv        (cells per cluster)
  h5ad/03_annotated/*_EC_all_leiden.h5ad        (input of Nb14_Fig1D_apply_annotation.py)

Run: python Nb14_Fig1D_EC_matrixplot.py   (scrna-main-2026Feb environment; imports
     Nb14_utils from common/, so add common/ to PYTHONPATH as described in the README)
"""

import os
import sys
import gc
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

import scanpy as sc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from Nb14_utils import read_h5ad_safe, BASE, H5AD_03, FIGDIR

# ══════════════════════════════════════════════════════════
# EC subtype marker genes (Nb04; Litviňuková et al. 2020)
# ══════════════════════════════════════════════════════════

# Same marker genes as Nb04_EC_Subclustering.ipynb
EC_MARKERS_MOUSE = {
    'Capillary':     ['Rgcc', 'Aqp1', 'Prdm1', 'Inmt', 'Aplnr', 'Fabp4', 'Cd36'],
    'Arterial':      ['Hey1', 'Sema3g', 'Dkk2'],
    'Venous':        ['Ackr1', 'Plvap'],
    'Lymphatic':     ['Lyve1', 'Prox1', 'Flt4', 'Ccl21a'],
    'Endocardial':   ['Npr3', 'Hapln1', 'Cdh11', 'Inhba', 'Nrg3'],
    'Epicardial':    ['Wt1', 'Tbx18', 'Upk3b', 'Msln'],
    'Proliferating': ['Top2a', 'Mki67'],
    'Pan-EC':        ['Pecam1', 'Cdh5', 'Vwf', 'Flt1'],
}

EC_MARKERS_HUMAN = {
    'Capillary':     ['RGCC', 'AQP1', 'APLNR', 'FABP4', 'CD36', 'CA4'],
    'Arterial':      ['HEY1', 'SEMA3G', 'DKK2'],
    'Venous':        ['ACKR1', 'PLVAP'],
    'Lymphatic':     ['LYVE1', 'PROX1', 'FLT4', 'CCL21', 'MMRN1'],
    'Endocardial':   ['NPR3', 'HAPLN1', 'CDH11', 'INHBA', 'NRG3'],
    'Epicardial':    ['WT1', 'TBX18', 'UPK3B'],
    'Proliferating': ['TOP2A', 'MKI67'],
    'Pan-EC':        ['PECAM1', 'CDH5', 'VWF', 'FLT1'],
}

# cell_type keywords of the endothelial-lineage cells
ENDOTHELIAL_KEYWORDS = ['endothelial', 'endocardial', 'epicardial']

MODELS = [
    {'key': 'PAB',   'file': 'mouse_PAB_full_annotated.h5ad', 'species': 'mouse', 'label': 'Mouse PAB (RV)'},
    {'key': 'TAC',   'file': 'mouse_TAC_full_annotated.h5ad', 'species': 'mouse', 'label': 'Mouse TAC (LV)'},
    {'key': 'Human', 'file': 'human_RVF_full_annotated.h5ad', 'species': 'human', 'label': 'Human RVF'},
]


def process_model(model):
    """One dataset: select the endothelial-lineage cells, recluster, plot the markers and
    save *_EC_all_leiden.h5ad. Returns the number of cells per cluster.
    """
    key = model['key']
    path = os.path.join(H5AD_03, model['file'])
    markers = EC_MARKERS_HUMAN if model['species'] == 'human' else EC_MARKERS_MOUSE

    print(f"\n{'='*60}")
    print(f"  {model['label']}")
    print(f"{'='*60}")

    # ── Load full annotated ──
    print(f"Loading: {model['file']}")
    adata_full = read_h5ad_safe(path)
    print(f"  Total: {adata_full.shape[0]:,} cells")

    # ── Extract all endothelial-lineage cells ──
    mask = adata_full.obs['cell_type'].str.lower().apply(
        lambda x: any(kw in x for kw in ENDOTHELIAL_KEYWORDS))
    adata = adata_full[mask].copy()
    del adata_full; gc.collect()

    print(f"  Endothelial-lineage: {adata.shape[0]:,} cells")
    print(f"  Included cell types:")
    for ct, n in adata.obs['cell_type'].value_counts().items():
        print(f"    {ct}: {n:,}")
    print(f"  Genes: {adata.shape[1]:,}")

    # ── Normalize + HVG + PCA + UMAP + Leiden ──
    print("Processing: normalize → HVG → PCA → UMAP → leiden ...")
    adata_proc = adata.copy()
    if 'counts' in adata_proc.layers:
        adata_proc.X = adata_proc.layers['counts'].copy()
    sc.pp.normalize_total(adata_proc, target_sum=1e4)
    sc.pp.log1p(adata_proc)
    sc.pp.filter_genes(adata_proc, min_cells=10)
    sc.pp.highly_variable_genes(adata_proc, n_top_genes=3000,
                                 flavor='seurat_v3', layer='counts')
    sc.pp.pca(adata_proc, n_comps=30, random_state=42)
    sc.pp.neighbors(adata_proc, n_neighbors=15, random_state=42)
    sc.tl.umap(adata_proc, random_state=42)
    sc.tl.leiden(adata_proc, resolution=0.8, key_added='leiden_ec', random_state=42)

    # Transfer results
    adata.obsm['X_umap'] = adata_proc.obsm['X_umap'].copy()
    adata.obsm['X_pca'] = adata_proc.obsm['X_pca'].copy()
    adata.obs['leiden_ec'] = adata_proc.obs['leiden_ec'].copy()
    adata.raw = adata_proc  # for dotplot

    n_clust = adata.obs['leiden_ec'].nunique()
    print(f"  Leiden clusters: {n_clust}")

    # ── Cluster sizes ──
    vc = adata.obs['leiden_ec'].value_counts().sort_index()
    cluster_info = []
    for cl, cnt in vc.items():
        cluster_info.append({'model': key, 'cluster': cl, 'n_cells': cnt})
    print(f"  Cluster sizes: {dict(vc)}")

    # ── UMAP: leiden clusters + original cell_type ──
    print("Plotting UMAPs ...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    sc.pl.umap(adata, color='leiden_ec', ax=axes[0], show=False,
               legend_loc='on data', legend_fontsize=9, size=8,
               title=f'{model["label"]} — leiden_ec (res=0.8)')

    sc.pl.umap(adata, color='cell_type', ax=axes[1], show=False,
               legend_fontsize=9, size=8,
               title=f'{model["label"]} — Nb03 cell_type')
    plt.tight_layout()

    out_umap = os.path.join(FIGDIR, f'Nb14_Fig1D_{key}_UMAP_leiden.pdf')
    fig.savefig(out_umap, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {os.path.basename(out_umap)}")

    # ── Filter markers to available genes ──
    avail = set(adata.raw.var_names)
    markers_filtered = {}
    for subtype, genes in markers.items():
        valid = [g for g in genes if g in avail]
        if valid:
            markers_filtered[subtype] = valid
            print(f"  {subtype}: {len(valid)}/{len(genes)} markers found")

    # ── Dotplot ──
    print("Plotting Dotplot ...")
    n_cl = adata.obs['leiden_ec'].nunique()
    fig_h = max(5, n_cl * 0.4)
    dp = sc.pl.dotplot(adata, var_names=markers_filtered, groupby='leiden_ec',
                       dendrogram=True, standard_scale='var',
                       figsize=(14, fig_h), show=False, return_fig=True)
    out_dot = os.path.join(FIGDIR, f'Nb14_Fig1D_{key}_dotplot.pdf')
    dp.savefig(out_dot, dpi=150, bbox_inches='tight')
    plt.close('all')
    print(f"  Saved: {os.path.basename(out_dot)}")

    # ── Matrixplot ──
    print("Plotting Matrixplot ...")
    mp = sc.pl.matrixplot(adata, var_names=markers_filtered, groupby='leiden_ec',
                          dendrogram=True, standard_scale='var', cmap='Blues',
                          figsize=(14, fig_h), show=False, return_fig=True)
    out_mat = os.path.join(FIGDIR, f'Nb14_Fig1D_{key}_matrixplot.pdf')
    mp.savefig(out_mat, dpi=150, bbox_inches='tight')
    plt.close('all')
    print(f"  Saved: {os.path.basename(out_mat)}")

    # ── Save processed h5ad (with leiden_ec + X_umap) ──
    base_name = model['file'].replace('_full_annotated.h5ad', '_EC_all_leiden.h5ad')
    h5ad_out = os.path.join(H5AD_03, base_name)
    adata_save = adata.copy()
    adata_save.raw = None
    adata_save.write_h5ad(h5ad_out)
    size_mb = os.path.getsize(h5ad_out) / 1e6
    print(f"  Saved h5ad: {os.path.basename(h5ad_out)} ({size_mb:.1f} MB)")

    del adata, adata_proc, adata_save
    gc.collect()

    return cluster_info


def main():
    print("=" * 60)
    print("Nb14_Fig1D: EC subtype matrixplot and dot plot")
    print("=" * 60)

    all_clusters = []
    for m in MODELS:
        info = process_model(m)
        all_clusters.extend(info)

    # ── Cluster summary CSV ──
    summary = pd.DataFrame(all_clusters)
    csv_path = os.path.join(FIGDIR, 'Nb14_Fig1D_cluster_summary.csv')
    summary.to_csv(csv_path, index=False)
    print(f"\nCluster summary: {csv_path}")

    # ── Next step ──
    print("\n" + "=" * 60)
    print("Next step:")
    print("=" * 60)
    print("Assign an EC subtype to each cluster from the dot plots and matrixplots.")
    print("Output files:")
    for m in MODELS:
        k = m['key']
        print(f"  figures/Nb14_Fig1D_{k}_UMAP_leiden.pdf")
        print(f"  figures/Nb14_Fig1D_{k}_dotplot.pdf")
        print(f"  figures/Nb14_Fig1D_{k}_matrixplot.pdf")

    print("\nExample: clusters 0, 1, 3, 5 = Capillary; 2 = Arterial; 7 = LEC.")
    print("Then apply the labels with Nb14_Fig1D_apply_annotation.py.")


if __name__ == '__main__':
    main()
