"""
Shared pySCENIC functions (Expanded Methods S2.4).

  run_grnboost2           GRNBoost2-equivalent GRN inference with scikit-learn, without Dask:
                          one GradientBoostingRegressor per gene on the TF expression matrix
                          (n_estimators 500, max_features 'sqrt', learning_rate 0.01,
                          subsample 0.9, early stopping with validation_fraction 0.1 and
                          n_iter_no_change 25); edges with feature importance > 0.001 are kept.
  build_regulons_from_df  builds the regulons ("<TF>(+)") directly from the cisTarget
                          (prune2df) motif table, in place of pySCENIC's df2regulons.
  run_scenic_pipeline     full pipeline, used by definitive_human/Nb05_pySCENIC_human.py:
                          GRNBoost2 (seed 42) -> cisTarget pruning -> AUCell (seed 42) ->
                          regulon comparisons, plots and h5ad.

pyscenic_common_multiseed.py imports run_grnboost2 and build_regulons_from_df for the
five-seed runs. tf_list_path, ranking_dbs and motif_annot are the cisTarget inputs described
in README (External inputs).
"""

import os
import ast
import pickle
import logging
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.sparse import issparse
from scipy import stats

import warnings
warnings.filterwarnings('ignore')


# ================================================================
# GRNBoost2-equivalent implementation (scikit-learn; no Dask)
# ================================================================
def _infer_one_gene(args):
    """Fit one GradientBoostingRegressor for one target gene (the gene itself is removed
    from the predictors if it is a TF); return its (TF, target, importance) edges with
    importance > 0.001."""
    target_idx, target_name, tf_names_list, tf_expr, all_expr, seed = args
    from sklearn.ensemble import GradientBoostingRegressor
    y = all_expr[:, target_idx]
    if np.std(y) < 1e-10:
        return []
    if target_name in tf_names_list:
        mask = [i for i, t in enumerate(tf_names_list) if t != target_name]
        X = tf_expr[:, mask]
        predictors = [tf_names_list[i] for i in mask]
    else:
        X = tf_expr
        predictors = tf_names_list
    model = GradientBoostingRegressor(
        n_estimators=500, max_features='sqrt', learning_rate=0.01,
        subsample=0.9, random_state=seed,
        validation_fraction=0.1, n_iter_no_change=25,
    )
    model.fit(X, y)
    edges = []
    for j, imp in enumerate(model.feature_importances_):
        if imp > 0.001:
            edges.append((predictors[j], target_name, imp))
    return edges


def run_grnboost2(expr_mat, tf_names, n_jobs=16, seed=42, logger=None):
    """GRN inference for every gene of expr_mat (cells x genes) with the TFs in tf_names as
    predictors, run in parallel with joblib. Returns a DataFrame (TF, target, importance)
    sorted by importance."""
    from joblib import Parallel, delayed
    gene_names = expr_mat.columns.tolist()
    tf_expr = expr_mat[tf_names].values
    all_expr = expr_mat.values
    gene_to_idx = {g: i for i, g in enumerate(gene_names)}
    if logger:
        logger.info(f"  GRN inference: {len(gene_names)} genes, {len(tf_names)} TFs, {n_jobs} jobs")
    args_list = [
        (gene_to_idx[gene], gene, tf_names, tf_expr, all_expr, seed)
        for gene in gene_names
    ]
    results = Parallel(n_jobs=n_jobs, verbose=10, prefer='processes')(
        delayed(_infer_one_gene)(args) for args in args_list
    )
    all_edges = []
    for gene_edges in results:
        all_edges.extend(gene_edges)
    df = pd.DataFrame(all_edges, columns=['TF', 'target', 'importance'])
    df = df.sort_values('importance', ascending=False).reset_index(drop=True)
    if logger:
        logger.info(f"  Total edges: {len(df)}")
    return df


# ================================================================
# Regulon construction from the cisTarget motif table (in place of pySCENIC's df2regulons)
# ================================================================
def build_regulons_from_df(df_motifs, logger=None):
    """Build one regulon "<TF>(+)" per TF from the prune2df motif table. Target genes are read
    from the TargetGenes column; a gene found in several motif rows of the same TF keeps its
    highest weight. Returns (list of ctxcore GeneSignature, {regulon: [target genes]})."""
    from ctxcore.genesig import GeneSignature

    regulon_dict = {}
    target_col = None
    for col in df_motifs.columns:
        col_name = col[1] if isinstance(col, tuple) else col
        if 'TargetGene' in str(col_name):
            target_col = col
            break
    if target_col is None:
        for col in df_motifs.columns:
            if 'TargetGene' in str(col):
                target_col = col
                break
    if target_col is None:
        raise ValueError(f"TargetGenes column not found. Columns: {list(df_motifs.columns)}")

    for idx, row in df_motifs.iterrows():
        if isinstance(idx, tuple):
            tf_name = str(idx[0])
        else:
            tf_name = str(idx)
        reg_name = f"{tf_name}(+)"
        target_genes_raw = row[target_col]

        gene_weight_dict = {}
        if isinstance(target_genes_raw, str):
            try:
                parsed = ast.literal_eval(target_genes_raw)
                if isinstance(parsed, list):
                    for item in parsed:
                        if isinstance(item, tuple) and len(item) == 2:
                            gene_weight_dict[str(item[0])] = float(item[1])
            except (ValueError, SyntaxError):
                pass
        elif isinstance(target_genes_raw, list):
            for item in target_genes_raw:
                if isinstance(item, tuple) and len(item) == 2:
                    gene_weight_dict[str(item[0])] = float(item[1])
        elif isinstance(target_genes_raw, frozenset):
            for gene in target_genes_raw:
                gene_weight_dict[str(gene)] = 1.0

        if not gene_weight_dict:
            continue

        if reg_name not in regulon_dict:
            regulon_dict[reg_name] = {}
        for gene, weight in gene_weight_dict.items():
            if gene not in regulon_dict[reg_name]:
                regulon_dict[reg_name][gene] = weight
            else:
                regulon_dict[reg_name][gene] = max(regulon_dict[reg_name][gene], weight)

    signatures = []
    for reg_name, gene_weights in regulon_dict.items():
        if len(gene_weights) > 0:
            sig = GeneSignature(name=reg_name, gene2weight=gene_weights)
            signatures.append(sig)

    simple_dict = {name: list(gw.keys()) for name, gw in regulon_dict.items() if len(gw) > 0}

    if logger:
        logger.info(f"  Built {len(signatures)} regulons from {len(df_motifs)} motif rows")

    return signatures, simple_dict


# ================================================================
# Main pipeline
# ================================================================
def run_scenic_pipeline(
    h5ad_path,
    tf_list_path,
    ranking_dbs,
    motif_annot,
    out_dir,
    fig_dir,
    tcf4_name,           # 'Tcf4' (mouse) or 'TCF4' (human)
    condition_col,        # obs column name: 'condition'
    disease_label,        # 'PAB' or 'Reduced'
    control_label,        # 'Sham' or 'Preserved'
    timepoint_col=None,   # 'timepoint' or None
    n_workers=16,
    use_raw=True,         # True: adata.raw (log-normalized), False: layers['counts']
    exclude_celltypes=None,  # e.g. ['Lymphatic Endothelial Cells', 'Endocardial Cells']
    logger=None,
):
    """pySCENIC full pipeline: GRNBoost2 → cisTarget → AUCell → comparison

    GRNBoost2 and AUCell use seed 42. Genes detected in fewer than max(10, 1% of cells)
    cells are removed first. Writes to out_dir: cell_metadata.csv, adjacencies.csv
    (reused if present), df_motifs.pkl, regulons.pkl ({'signatures', 'regulon_dict'}),
    regulon_summary.csv, auc_matrix.csv, auc_matrix_with_metadata.csv,
    regulon_condition_comparison.csv (every regulon: two-sided Mann-Whitney U, Cohen's d,
    Benjamini-Hochberg adjusted P) and EC_with_scenic.h5ad; to fig_dir: a violin plot of the
    TCF4 regulon and heatmap_top_regulons.pdf. Cohen's d here is the difference in means
    divided by sqrt((SD_disease^2 + SD_control^2) / 2).
    """

    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    if logger is None:
        logger = logging.getLogger(__name__)

    # --- Remove regulons.pkl and motifs.csv left by an earlier run; STEP 3 (cisTarget)
    #     is therefore always rerun, while STEP 2 reuses adjacencies.csv if present ---
    for bad in ['regulons.pkl', 'motifs.csv']:
        p = os.path.join(out_dir, bad)
        if os.path.exists(p):
            os.remove(p)

    # --- Check the reference files ---
    logger.info("--- Checking reference files ---")
    assert os.path.exists(tf_list_path), f"TF list not found: {tf_list_path}"
    assert len(ranking_dbs) >= 1, f"No ranking DBs found"
    assert os.path.exists(motif_annot), f"Motif annot not found: {motif_annot}"
    for db in ranking_dbs:
        logger.info(f"  DB: {os.path.basename(db)}")

    # ============================================================
    # STEP 1: Load data
    # ============================================================
    logger.info("\n--- STEP 1: Loading data ---")
    adata = sc.read_h5ad(h5ad_path)
    logger.info(f"  Shape (loaded): {adata.shape[0]} cells x {adata.shape[1]} genes")

    # Remove the cell types listed in exclude_celltypes (obs "cell_type")
    if exclude_celltypes and 'cell_type' in adata.obs.columns:
        mask = ~adata.obs['cell_type'].isin(exclude_celltypes)
        n_excl = (~mask).sum()
        if n_excl > 0:
            logger.info(f"  Excluding {n_excl} cells: {adata.obs.loc[~mask, 'cell_type'].value_counts().to_dict()}")
            adata = adata[mask].copy()
    logger.info(f"  Shape (final): {adata.shape[0]} cells x {adata.shape[1]} genes")

    # Check the condition column
    assert condition_col in adata.obs.columns, f"{condition_col} not in obs"
    logger.info(f"  Conditions: {adata.obs[condition_col].value_counts().to_dict()}")

    # Expression matrix
    if use_raw and adata.raw is not None:
        logger.info("  Using adata.raw (log-normalized)")
        X_raw = adata.raw.X
        gene_names = adata.raw.var_names.tolist()
    elif 'counts' in adata.layers:
        logger.info("  Using layers['counts'] (raw counts)")
        X_raw = adata.layers['counts']
        gene_names = adata.var_names.tolist()
    else:
        logger.info("  Using adata.X")
        X_raw = adata.X
        gene_names = adata.var_names.tolist()

    if issparse(X_raw):
        X_raw = X_raw.toarray()

    # Gene filter: keep genes detected in >= max(10, 1% of cells) cells
    n_thresh = max(10, int(X_raw.shape[0] * 0.01))
    gene_counts = (X_raw > 0).sum(axis=0)
    gene_mask = gene_counts >= n_thresh
    X_filtered = X_raw[:, gene_mask]
    gene_names_filtered = [g for g, m in zip(gene_names, gene_mask) if m]
    logger.info(f"  Gene filter (min_cells={n_thresh}): {len(gene_names_filtered)} genes")

    # TF list
    with open(tf_list_path, 'r') as f:
        tf_names = [line.strip() for line in f if line.strip()]
    tf_in_data = [tf for tf in tf_names if tf in gene_names_filtered]
    logger.info(f"  TFs in data: {len(tf_in_data)} / {len(tf_names)}")

    if tcf4_name in gene_names_filtered:
        logger.info(f"  ✅ {tcf4_name} present")
    else:
        logger.warning(f"  ⚠️ {tcf4_name} NOT found in filtered genes!")

    # metadata
    meta = adata.obs[[condition_col]].copy()
    if timepoint_col and timepoint_col in adata.obs.columns:
        meta[timepoint_col] = adata.obs[timepoint_col]
    meta.to_csv(os.path.join(out_dir, "cell_metadata.csv"))

    expr_mat = pd.DataFrame(X_filtered, index=adata.obs_names, columns=gene_names_filtered)
    logger.info(f"  Expression matrix: {expr_mat.shape}")

    # ============================================================
    # STEP 2: GRNBoost2
    # ============================================================
    adj_path = os.path.join(out_dir, "adjacencies.csv")
    if os.path.exists(adj_path):
        logger.info("\n--- STEP 2: GRNBoost2 (cached) ---")
        adjacencies = pd.read_csv(adj_path)
        logger.info(f"  ✅ Cached: {adjacencies.shape[0]} edges")
    else:
        logger.info("\n--- STEP 2: GRNBoost2 (new run) ---")
        adjacencies = run_grnboost2(expr_mat, tf_in_data, n_jobs=n_workers, seed=42, logger=logger)
        adjacencies.to_csv(adj_path, index=False)
        logger.info(f"  ✅ Saved: {adjacencies.shape[0]} edges")

    tcf4_edges = adjacencies[adjacencies['TF'] == tcf4_name]
    logger.info(f"  ★ {tcf4_name} edges (pre-pruning): {len(tcf4_edges)}")

    # ============================================================
    # STEP 3: cisTarget + regulon construction
    # ============================================================
    motif_pkl = os.path.join(out_dir, "df_motifs.pkl")
    regulon_pkl = os.path.join(out_dir, "regulons.pkl")

    if os.path.exists(motif_pkl) and os.path.exists(regulon_pkl):
        logger.info("\n--- STEP 3: cisTarget (cached) ---")
        with open(motif_pkl, 'rb') as f:
            df_motifs = pickle.load(f)
        with open(regulon_pkl, 'rb') as f:
            saved = pickle.load(f)
            regulons = saved['signatures']
            regulon_dict = saved['regulon_dict']
        logger.info(f"  ✅ Cached: {len(regulons)} regulons")
    else:
        logger.info("\n--- STEP 3: cisTarget (new run) ---")
        from pyscenic.utils import modules_from_adjacencies
        from pyscenic.prune import prune2df
        from ctxcore.rnkdb import FeatherRankingDatabase

        dbs = [FeatherRankingDatabase(db, name=os.path.basename(db)) for db in ranking_dbs]
        logger.info(f"  Loaded {len(dbs)} ranking databases")

        modules = list(modules_from_adjacencies(adjacencies, expr_mat))
        logger.info(f"  Modules: {len(modules)}")

        df_motifs = prune2df(dbs, modules, motif_annot, num_workers=1)
        logger.info(f"  prune2df done: {df_motifs.shape}")

        with open(motif_pkl, 'wb') as f:
            pickle.dump(df_motifs, f)

        regulons, regulon_dict = build_regulons_from_df(df_motifs, logger=logger)
        with open(regulon_pkl, 'wb') as f:
            pickle.dump({'signatures': regulons, 'regulon_dict': regulon_dict}, f)

    logger.info(f"  ✅ Total regulons: {len(regulons)}")

    # Summary CSV
    reg_summary = []
    for name, targets in regulon_dict.items():
        reg_summary.append({'regulon': name, 'n_targets': len(targets), 'targets': ';'.join(targets)})
    reg_df = pd.DataFrame(reg_summary).sort_values('n_targets', ascending=False)
    reg_df.to_csv(os.path.join(out_dir, "regulon_summary.csv"), index=False)

    tcf4_regs = [r for r in regulon_dict if tcf4_name in r]
    if tcf4_regs:
        for rn in tcf4_regs:
            logger.info(f"  ★★ {rn}: {len(regulon_dict[rn])} targets")
            logger.info(f"     {', '.join(sorted(regulon_dict[rn])[:30])}")
    else:
        logger.warning(f"  ⚠️ {tcf4_name} regulon NOT FOUND (cisTarget pruning)")

    # ============================================================
    # STEP 4: AUCell
    # ============================================================
    logger.info("\n--- STEP 4: AUCell ---")
    from pyscenic.aucell import aucell
    auc_mtx = aucell(expr_mat, regulons, seed=42, num_workers=n_workers)
    logger.info(f"  ✅ AUCell: {auc_mtx.shape}")

    auc_mtx.to_csv(os.path.join(out_dir, "auc_matrix.csv"))
    auc_meta = auc_mtx.copy()
    auc_meta[condition_col] = meta.loc[auc_meta.index, condition_col].values
    if timepoint_col and timepoint_col in meta.columns:
        auc_meta[timepoint_col] = meta.loc[auc_meta.index, timepoint_col].values
    auc_meta.to_csv(os.path.join(out_dir, "auc_matrix_with_metadata.csv"))

    # ============================================================
    # STEP 5: TCF4 regulon comparison
    # ============================================================
    logger.info(f"\n--- STEP 5: {tcf4_name} Regulon Activity ---")
    tcf4_cols = [c for c in auc_mtx.columns if tcf4_name in c]
    for tcf4_col in tcf4_cols:
        dis = auc_mtx.loc[meta[condition_col] == disease_label, tcf4_col]
        ctl = auc_mtx.loc[meta[condition_col] == control_label, tcf4_col]
        _, pval = stats.mannwhitneyu(dis, ctl, alternative='two-sided')
        ps = np.sqrt((dis.std()**2 + ctl.std()**2) / 2)
        d = (dis.mean() - ctl.mean()) / ps if ps > 0 else 0
        logger.info(f"  {tcf4_col}: {disease_label} vs {control_label}")
        logger.info(f"    {disease_label}: mean={dis.mean():.6f}, n={len(dis)}")
        logger.info(f"    {control_label}: mean={ctl.mean():.6f}, n={len(ctl)}")
        logger.info(f"    p={pval:.2e}, Cohen's d={d:.3f}")

        # Violin
        fig, ax = plt.subplots(figsize=(6, 5))
        pd_plot = pd.DataFrame({
            'AUCell': pd.concat([dis, ctl]),
            'Condition': [disease_label]*len(dis) + [control_label]*len(ctl)
        })
        sns.violinplot(data=pd_plot, x='Condition', y='AUCell', inner='box', ax=ax)
        ax.set_title(f'{tcf4_col} (p={pval:.2e}, d={d:.3f})')
        plt.tight_layout()
        safe = tcf4_col.replace('(','_').replace(')','').replace('+','p')
        plt.savefig(os.path.join(fig_dir, f"violin_{safe}.pdf"), dpi=150)
        plt.close()

    # ============================================================
    # STEP 6: All-regulon screening
    # ============================================================
    logger.info("\n--- STEP 6: All-regulon screening ---")
    results = []
    for col in auc_mtx.columns:
        dis_v = auc_mtx.loc[meta[condition_col] == disease_label, col]
        ctl_v = auc_mtx.loc[meta[condition_col] == control_label, col]
        try:
            _, pval = stats.mannwhitneyu(dis_v, ctl_v, alternative='two-sided')
            diff = dis_v.mean() - ctl_v.mean()
            ps = np.sqrt((dis_v.std()**2 + ctl_v.std()**2) / 2)
            cd = diff / ps if ps > 0 else 0
        except Exception:
            pval, diff, cd = np.nan, np.nan, np.nan
        results.append({
            'regulon': col, 'n_targets': len(regulon_dict.get(col, [])),
            'disease_mean': dis_v.mean(), 'control_mean': ctl_v.mean(),
            'diff': diff, 'cohens_d': cd, 'pvalue': pval
        })
    res_df = pd.DataFrame(results)
    valid = res_df['pvalue'].dropna().index
    if len(valid) > 0:
        res_df.loc[valid, 'padj'] = stats.false_discovery_control(res_df.loc[valid, 'pvalue'])
    res_df = res_df.sort_values('pvalue')
    res_df.to_csv(os.path.join(out_dir, "regulon_condition_comparison.csv"), index=False)

    sig_up = res_df[(res_df.get('padj', pd.Series(dtype=float)) < 0.05) & (res_df['diff'] > 0)]
    logger.info(f"  {disease_label}-upregulated (padj<0.05): {len(sig_up)}")

    # ============================================================
    # STEP 7: Heatmap
    # ============================================================
    logger.info("\n--- STEP 7: Heatmap ---")
    reg_var = auc_mtx.var()
    nonzero_var = reg_var[reg_var > 1e-10].sort_values(ascending=False)
    if len(nonzero_var) >= 2:
        top_regs = nonzero_var.head(30).index.tolist()
        for tc in tcf4_cols:
            if tc not in top_regs and tc in nonzero_var.index:
                top_regs.append(tc)
        auc_sub = auc_mtx[top_regs]
        auc_z = ((auc_sub - auc_sub.mean()) / auc_sub.std()).fillna(0)
        sort_idx = meta.loc[auc_z.index, condition_col].sort_values().index
        col_colors = meta.loc[sort_idx, condition_col].map(
            {disease_label: '#E41A1C', control_label: '#377EB8'})
        g = sns.clustermap(auc_z.loc[sort_idx].T, col_cluster=False, row_cluster=True,
                           col_colors=col_colors.values, cmap='RdBu_r', vmin=-2, vmax=2,
                           figsize=(16, 10), xticklabels=False, yticklabels=True)
        g.savefig(os.path.join(fig_dir, "heatmap_top_regulons.pdf"), dpi=150)
        plt.close()
        logger.info("  ✅ heatmap saved")

    # ============================================================
    # STEP 8: Save h5ad
    # ============================================================
    logger.info("\n--- STEP 8: Saving h5ad ---")
    for col in auc_mtx.columns:
        safe = col.replace('(','_').replace(')','').replace('+','p').replace('-','m')
        adata.obs[f'AUC_{safe}'] = auc_mtx.loc[adata.obs_names, col].values
    adata.obsm['X_aucell'] = auc_mtx.loc[adata.obs_names].values
    adata.uns['regulon_names'] = list(auc_mtx.columns)
    out_h5ad = os.path.join(out_dir, f"EC_with_scenic.h5ad")
    adata.write_h5ad(out_h5ad)
    logger.info(f"  ✅ {out_h5ad}")

    logger.info("\n" + "=" * 60)
    logger.info("  pySCENIC pipeline complete!")
    logger.info("=" * 60)
