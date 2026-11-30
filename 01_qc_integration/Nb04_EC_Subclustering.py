#!/usr/bin/env python3
"""
Nb04_EC_Subclustering.py: automatic EC subclustering, an alternative to
Nb04_EC_Subclustering.ipynb. Not used in the manuscript.

The Vascular EC pool analysed in the manuscript is written by Nb04_EC_Subclustering.ipynb
(reconstruction/h5ad/04_vascularEC/{model}_EC_for_scenic.h5ad), which labels EC subclusters
at Leiden resolution 0.8 by hand (Expanded Methods S2.3). This script labels the EC
subclusters automatically instead: Leiden resolution 0.5; Scanpy score_genes for each
subtype marker set with at least 2 genes present; each cluster takes the subtype with the
highest mean score if that score is > 0.1, and 'Vascular' otherwise. Its output h5ad files
are not read by any other script in this release, and its figure file names are the same
as those of the notebook (running both replaces the figures).

Input : reconstruction/h5ad/03_annotated/{model}_EC.h5ad   (from Nb03)
Output: reconstruction/h5ad/04_vascularEC/{model}_vascularEC.h5ad    (clusters labelled 'Vascular')
        reconstruction/h5ad/04_vascularEC/{model}_capillaryEC.h5ad   (clusters labelled 'Capillary';
            mouse models whose name contains 'PAB', if more than 100 cells)
        reconstruction/figures/Nb04_dotplot_EC_{model}.pdf, Nb04_UMAP_EC_{model}.pdf
        a Markdown run log in reconstruction/
Run   : python Nb04_EC_Subclustering.py   (scrna-main-2026Feb environment)
"""

import scanpy as sc
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import gc
import warnings
warnings.filterwarnings('ignore')

sc.settings.verbosity = 2
sc.settings.set_figure_params(dpi=120, facecolor='white', frameon=False)

# === Paths (set BASE_DIR to the project root) ===
BASE_DIR = Path('/path/to/RVFailure_scRNA_TCF4')
EC_DIR = BASE_DIR / 'reconstruction' / 'h5ad' / '03_annotated'
OUT_DIR = BASE_DIR / 'reconstruction' / 'h5ad' / '04_vascularEC'
FIG_DIR = BASE_DIR / 'reconstruction' / 'figures'
OUT_DIR.mkdir(parents=True, exist_ok=True)

# === EC subtype markers ===
EC_SUBTYPE_MARKERS_MOUSE = {
    'Capillary':     ['Rgcc', 'Aqp1', 'Prdm1', 'Inmt', 'Aplnr', 'Fabp4', 'Cd36'],
    'Lymphatic':     ['Lyve1', 'Prox1', 'Flt4'],
    'Endocardial':   ['Npr3', 'Hapln1', 'Cdh11'],
    'Epicardial':    ['Wt1', 'Tbx18', 'Upk3b', 'Msln'],
    'Proliferating': ['Top2a', 'Mki67'],
}

EC_SUBTYPE_MARKERS_HUMAN = {
    'Capillary':     ['RGCC', 'AQP1', 'APLNR', 'FABP4', 'CD36', 'CA4'],
    'Lymphatic':     ['LYVE1', 'PROX1', 'FLT4'],
    'Endocardial':   ['NPR3', 'HAPLN1', 'CDH11'],
    'Proliferating': ['TOP2A', 'MKI67'],
}


def subcluster_ec(model_name, species, subtype_markers):
    """Subcluster the ECs of one dataset, label the clusters by marker scores and save the
    'Vascular' clusters. Returns the number of cells saved.
    """

    out_vasc = OUT_DIR / f"{model_name}_vascularEC.h5ad"
    out_cap = OUT_DIR / f"{model_name}_capillaryEC.h5ad"

    if out_vasc.exists():
        adata_v = sc.read_h5ad(out_vasc)
        print(f"[SKIP] {model_name}: already subclustered ({adata_v.n_obs:,} vascular ECs)")
        n = adata_v.n_obs
        del adata_v
        return n

    print(f"\n{'='*60}")
    print(f"  EC Subclustering: {model_name}")
    print(f"{'='*60}")

    # --- 1. Read the EC subset ---
    adata = sc.read_h5ad(EC_DIR / f"{model_name}_EC.h5ad")
    print(f"  EC cells: {adata.n_obs:,}")

    # --- 2. Normalize, PCA and recluster (Leiden resolution 0.5) ---
    adata_proc = adata.copy()
    if 'counts' in adata_proc.layers:
        adata_proc.X = adata_proc.layers['counts'].copy()

    sc.pp.normalize_total(adata_proc, target_sum=1e4)
    sc.pp.log1p(adata_proc)
    sc.pp.filter_genes(adata_proc, min_cells=10)

    # HVGs: seurat_v3 needs the counts layer; if it fails, the default flavor ('seurat') is used
    try:
        sc.pp.highly_variable_genes(
            adata_proc, n_top_genes=3000, flavor='seurat_v3',
            layer='counts',
        )
    except Exception:
        sc.pp.highly_variable_genes(adata_proc, n_top_genes=3000)

    sc.pp.pca(adata_proc, n_comps=30, random_state=42)
    sc.pp.neighbors(adata_proc, n_neighbors=15, random_state=42)
    sc.tl.umap(adata_proc, random_state=42)
    sc.tl.leiden(adata_proc, resolution=0.5, key_added='leiden_ec', random_state=42)

    # Copy the results back
    adata.obsm['X_pca'] = adata_proc.obsm['X_pca']
    adata.obsm['X_umap'] = adata_proc.obsm['X_umap']
    adata.obs['leiden_ec'] = adata_proc.obs['leiden_ec']

    # --- 3. Subtype marker scores (marker sets with at least 2 genes present) ---
    for st_name, st_markers in subtype_markers.items():
        valid = [g for g in st_markers if g in adata_proc.var_names]
        if len(valid) >= 2:
            sc.tl.score_genes(adata_proc, gene_list=valid,
                              score_name=f'score_{st_name}', random_state=42)
            adata.obs[f'score_{st_name}'] = adata_proc.obs[f'score_{st_name}']
        else:
            print(f"  Warning: {st_name} — only {len(valid)} valid markers, skipping")

    del adata_proc

    # --- 4. Cluster labels: subtype with the highest mean score if > 0.1, otherwise 'Vascular' ---
    score_names = [n for n in subtype_markers if f'score_{n}' in adata.obs.columns]

    cluster_subtype = {}
    for cluster in adata.obs['leiden_ec'].unique():
        mask = adata.obs['leiden_ec'] == cluster
        mean_scores = {
            name: adata.obs.loc[mask, f'score_{name}'].mean()
            for name in score_names
        }
        if mean_scores:
            best = max(mean_scores, key=mean_scores.get)
            cluster_subtype[cluster] = best if mean_scores[best] > 0.1 else 'Vascular'
        else:
            cluster_subtype[cluster] = 'Vascular'

    adata.obs['ec_subtype'] = adata.obs['leiden_ec'].map(cluster_subtype)

    print(f"\n  EC subtype distribution:")
    print(adata.obs['ec_subtype'].value_counts().to_string())

    # --- 5. Dotplot ---
    all_markers = []
    for ms in subtype_markers.values():
        for g in ms:
            if g in adata.var_names and g not in all_markers:
                all_markers.append(g)

    if all_markers:
        sc.pl.dotplot(adata, var_names=all_markers, groupby='leiden_ec',
                      standard_scale='var', show=False)
        plt.savefig(FIG_DIR / f'Nb04_dotplot_EC_{model_name}.pdf', bbox_inches='tight', dpi=150)
        plt.close()

    # --- 6. UMAP ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    sc.pl.umap(adata, color='ec_subtype', ax=axes[0], show=False, title='EC Subtype')
    sc.pl.umap(adata, color='leiden_ec', ax=axes[1], show=False, title='Leiden EC')
    color_key = 'condition' if 'condition' in adata.obs.columns else 'sample'
    sc.pl.umap(adata, color=color_key, ax=axes[2], show=False, title=color_key.capitalize())
    plt.tight_layout()
    plt.savefig(FIG_DIR / f'Nb04_UMAP_EC_{model_name}.pdf', bbox_inches='tight', dpi=150)
    plt.close()

    # --- 7. 'Vascular' clusters: recompute PCA, UMAP and Leiden (resolution 0.5) ---
    adata_vasc = adata[adata.obs['ec_subtype'] == 'Vascular'].copy()
    print(f"\n  Vascular EC: {adata_vasc.n_obs:,} cells")

    adata_v = adata_vasc.copy()
    if 'counts' in adata_v.layers:
        adata_v.X = adata_v.layers['counts'].copy()
    sc.pp.normalize_total(adata_v, target_sum=1e4)
    sc.pp.log1p(adata_v)
    sc.pp.filter_genes(adata_v, min_cells=10)
    sc.pp.pca(adata_v, n_comps=30, random_state=42)
    sc.pp.neighbors(adata_v, n_neighbors=15, random_state=42)
    sc.tl.umap(adata_v, random_state=42)
    sc.tl.leiden(adata_v, resolution=0.5, key_added='leiden_vasc', random_state=42)

    adata_vasc.obsm['X_pca'] = adata_v.obsm['X_pca']
    adata_vasc.obsm['X_umap'] = adata_v.obsm['X_umap']
    adata_vasc.obs['leiden_vasc'] = adata_v.obs['leiden_vasc']
    del adata_v

    # is_sham column
    if 'is_sham' not in adata_vasc.obs.columns and 'condition' in adata_vasc.obs.columns:
        adata_vasc.obs['is_sham'] = adata_vasc.obs['condition'] == 'Sham'

    adata_vasc.write_h5ad(out_vasc)
    print(f"  Saved: {out_vasc.name}")

    # --- 8. 'Capillary' clusters (mouse models whose name contains 'PAB') ---
    if species == 'mouse' and 'PAB' in model_name:
        adata_cap = adata[adata.obs['ec_subtype'] == 'Capillary'].copy()
        if adata_cap.n_obs > 100:
            adata_cap.write_h5ad(out_cap)
            print(f"  Capillary EC: {adata_cap.n_obs:,} cells → {out_cap.name}")
        del adata_cap

    n_vasc = adata_vasc.n_obs
    del adata, adata_vasc
    gc.collect()
    return n_vasc


# ============================================================
#  Main
# ============================================================
if __name__ == '__main__':
    results = {}

    # Mouse PAB
    results['mouse_PAB'] = subcluster_ec('mouse_PAB', 'mouse', EC_SUBTYPE_MARKERS_MOUSE)

    # Mouse TAC
    results['mouse_TAC'] = subcluster_ec('mouse_TAC', 'mouse', EC_SUBTYPE_MARKERS_MOUSE)

    # Mouse PAB + TAC (joint integration)
    # skipped if Nb03 has not written mouse_PAB_TAC_EC.h5ad
    pab_tac_ec = EC_DIR / 'mouse_PAB_TAC_EC.h5ad'
    if pab_tac_ec.exists():
        results['mouse_PAB_TAC'] = subcluster_ec('mouse_PAB_TAC', 'mouse', EC_SUBTYPE_MARKERS_MOUSE)
    else:
        print(f"\n[INFO] mouse_PAB_TAC_EC.h5ad not found — skipping PAB+TAC EC subclustering")
        print(f"  (annotate mouse_PAB_TAC in Nb03 first)")

    # Human
    results['human_RVF'] = subcluster_ec('human_RVF', 'human', EC_SUBTYPE_MARKERS_HUMAN)

    # --- Summary ---
    print(f"\n{'='*60}")
    print(f"  Nb04 Summary: Vascular EC counts")
    print(f"{'='*60}")
    for name, n in results.items():
        print(f"  {name}: {n:,} cells")

    # --- Markdown run log ---
    md_path = BASE_DIR / 'reconstruction' / 'Nb04_PROGRESS.md'
    with open(md_path, 'w') as f:
        f.write("# Nb04: EC Subclustering — run log\n\n")
        f.write(f"**Run date**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}\n\n")
        f.write("## Results\n\n")
        f.write("| Model | Vascular EC |\n")
        f.write("|-------|-------------|\n")
        for name, n in results.items():
            f.write(f"| {name} | {n:,} |\n")
        f.write("\n## Output files\n\n```\nreconstruction/h5ad/04_vascularEC/\n")
        for name in results:
            f.write(f"  {name}_vascularEC.h5ad\n")
        f.write("```\n\n## Status: ✅ complete\n")

    print(f"\nProgress saved to {md_path}")
    print("Done.")
