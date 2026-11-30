"""
Seeded pySCENIC pipeline for the five-seed Vascular EC runs
(multiseed_vascular/Nb05c_*.py; Supplemental Table S3; Expanded Methods S2.4).

Reuses run_grnboost2 and build_regulons_from_df from pyscenic_common.py unchanged and adds
run_scenic_pipeline_seeded(...), in which GRNBoost2 and AUCell use the given seed.
pyscenic_common.py itself was left unchanged, so that the definitive human run
(definitive_human/Nb05_pySCENIC_human.py) can be reproduced with it.

Files written to out_dir for each seed: _seed_{seed}.txt, cell_metadata.csv,
adjacencies.csv, df_motifs.pkl, regulons.pkl, regulon_summary.csv, auc_matrix.csv,
auc_matrix_with_metadata.csv and seed_summary.csv (one row: seed, tcf4_found, n_regulons,
tcf4_targets, pre_pruning_tcf4_edges and, when the TCF4/Tcf4 regulon was reconstructed,
its disease and control mean AUCell, Cohen's d and two-sided Mann-Whitney P; Cohen's d is
the difference in means divided by sqrt((SD_disease^2 + SD_control^2) / 2)). fig_dir is
created but nothing is written to it.

Regulons are stored with pickle, as in pyscenic_common.py; only files written by this
pipeline are loaded.
"""
import os
import pickle  # noqa: S403  (same storage format as pyscenic_common.py)
import logging
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.sparse import issparse
from scipy import stats

from pyscenic_common import run_grnboost2, build_regulons_from_df


def run_scenic_pipeline_seeded(
    h5ad_path,
    tf_list_path,
    ranking_dbs,
    motif_annot,
    out_dir,
    fig_dir,
    tcf4_name,
    condition_col,
    disease_label,
    control_label,
    seed,
    timepoint_col=None,
    n_workers=16,
    use_raw=True,
    exclude_celltypes=None,
    logger=None,
):
    """Seed-parametrized version of `pyscenic_common.run_scenic_pipeline`.

    Pass a separate `out_dir` for each seed (e.g. results_scenic_PAB_vascular_seed0).
    adjacencies.csv, df_motifs.pkl and regulons.pkl found in out_dir are reused, so
    several seeds written to the same out_dir would share cached results.
    """
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    if logger is None:
        logger = logging.getLogger(__name__)

    logger.info(f"--- multi-seed pipeline: seed={seed} out_dir={out_dir} ---")
    with open(os.path.join(out_dir, f"_seed_{seed}.txt"), "w") as f:
        f.write(f"seed={seed}\nh5ad={h5ad_path}\n")

    assert os.path.exists(tf_list_path), f"TF list not found: {tf_list_path}"
    assert len(ranking_dbs) >= 1, "No ranking DBs"
    assert os.path.exists(motif_annot), f"Motif annot not found: {motif_annot}"

    adata = sc.read_h5ad(h5ad_path)
    logger.info(f"  loaded {adata.shape[0]} cells x {adata.shape[1]} genes")
    if exclude_celltypes and 'cell_type' in adata.obs.columns:
        mask = ~adata.obs['cell_type'].isin(exclude_celltypes)
        adata = adata[mask].copy()
    assert condition_col in adata.obs.columns

    if use_raw and adata.raw is not None:
        X_raw = adata.raw.X
        gene_names = adata.raw.var_names.tolist()
    elif 'counts' in adata.layers:
        X_raw = adata.layers['counts']
        gene_names = adata.var_names.tolist()
    else:
        X_raw = adata.X
        gene_names = adata.var_names.tolist()
    if issparse(X_raw):
        X_raw = X_raw.toarray()

    n_thresh = max(10, int(X_raw.shape[0] * 0.01))
    gene_counts = (X_raw > 0).sum(axis=0)
    gene_mask = gene_counts >= n_thresh
    X_filtered = X_raw[:, gene_mask]
    gene_names_filtered = [g for g, m in zip(gene_names, gene_mask) if m]
    logger.info(f"  gene filter (min_cells={n_thresh}): {len(gene_names_filtered)} genes")

    with open(tf_list_path) as f:
        tf_names = [line.strip() for line in f if line.strip()]
    tf_in_data = [tf for tf in tf_names if tf in gene_names_filtered]
    logger.info(f"  TFs in data: {len(tf_in_data)} / {len(tf_names)}")

    meta = adata.obs[[condition_col]].copy()
    if timepoint_col and timepoint_col in adata.obs.columns:
        meta[timepoint_col] = adata.obs[timepoint_col]
    meta.to_csv(os.path.join(out_dir, "cell_metadata.csv"))

    expr_mat = pd.DataFrame(X_filtered, index=adata.obs_names, columns=gene_names_filtered)

    adj_path = os.path.join(out_dir, "adjacencies.csv")
    if os.path.exists(adj_path):
        logger.info("  STEP 2: cached adjacencies (skip GRNBoost2)")
        adjacencies = pd.read_csv(adj_path)
    else:
        logger.info(f"  STEP 2: GRNBoost2 (seed={seed})")
        adjacencies = run_grnboost2(expr_mat, tf_in_data, n_jobs=n_workers, seed=seed, logger=logger)
        adjacencies.to_csv(adj_path, index=False)

    tcf4_edges = adjacencies[adjacencies['TF'] == tcf4_name]
    logger.info(f"  ★ {tcf4_name} edges (pre-pruning): {len(tcf4_edges)}")

    motif_pkl = os.path.join(out_dir, "df_motifs.pkl")
    regulon_pkl = os.path.join(out_dir, "regulons.pkl")
    if os.path.exists(motif_pkl) and os.path.exists(regulon_pkl):
        logger.info("  STEP 3: cached cisTarget result")
        with open(motif_pkl, 'rb') as f:
            df_motifs = pickle.load(f)
        with open(regulon_pkl, 'rb') as f:
            saved = pickle.load(f)
            regulons = saved['signatures']
            regulon_dict = saved['regulon_dict']
    else:
        logger.info("  STEP 3: cisTarget pruning (new)")
        from pyscenic.utils import modules_from_adjacencies
        from pyscenic.prune import prune2df
        from ctxcore.rnkdb import FeatherRankingDatabase

        import dask
        dbs = [FeatherRankingDatabase(db, name=os.path.basename(db)) for db in ranking_dbs]
        modules = list(modules_from_adjacencies(adjacencies, expr_mat))
        logger.info(f"  modules built: {len(modules)} (target: prune2df in-process)")
        # Avoids BrokenProcessPool: the default client_or_address='custom_multiprocessing'
        # uses a ProcessPoolExecutor, which the dask.config synchronous setting does not
        # control when a worker process runs out of memory. 'dask_multiprocessing' with
        # scheduler='synchronous' runs the pruning sequentially in the main process.
        with dask.config.set(scheduler='synchronous'):
            df_motifs = prune2df(
                dbs, modules, motif_annot,
                client_or_address='dask_multiprocessing',
                num_workers=1,
            )
        with open(motif_pkl, 'wb') as f:
            pickle.dump(df_motifs, f)
        regulons, regulon_dict = build_regulons_from_df(df_motifs, logger=logger)
        with open(regulon_pkl, 'wb') as f:
            pickle.dump({'signatures': regulons, 'regulon_dict': regulon_dict}, f)
    logger.info(f"  ✅ regulons: {len(regulons)}")

    reg_summary = [{'regulon': name, 'n_targets': len(t), 'targets': ';'.join(t)}
                   for name, t in regulon_dict.items()]
    pd.DataFrame(reg_summary).sort_values('n_targets', ascending=False) \
        .to_csv(os.path.join(out_dir, "regulon_summary.csv"), index=False)

    tcf4_regs = [r for r in regulon_dict if tcf4_name in r]
    tcf4_found = len(tcf4_regs) > 0
    if tcf4_found:
        for rn in tcf4_regs:
            logger.info(f"  ★★ {rn}: {len(regulon_dict[rn])} targets")
    else:
        logger.warning(f"  ⚠️ {tcf4_name} regulon NOT FOUND")

    from pyscenic.aucell import aucell
    auc_mtx = aucell(expr_mat, regulons, seed=seed, num_workers=n_workers)
    auc_mtx.to_csv(os.path.join(out_dir, "auc_matrix.csv"))
    auc_meta = auc_mtx.copy()
    auc_meta[condition_col] = meta.loc[auc_meta.index, condition_col].values
    if timepoint_col and timepoint_col in meta.columns:
        auc_meta[timepoint_col] = meta.loc[auc_meta.index, timepoint_col].values
    auc_meta.to_csv(os.path.join(out_dir, "auc_matrix_with_metadata.csv"))

    summary = dict(seed=seed, tcf4_found=tcf4_found, n_regulons=len(regulons),
                   tcf4_targets=int(np.sum([len(regulon_dict[r]) for r in tcf4_regs])) if tcf4_found else 0,
                   pre_pruning_tcf4_edges=int(len(tcf4_edges)))
    for tcf4_col in [c for c in auc_mtx.columns if tcf4_name in c]:
        dis = auc_mtx.loc[meta[condition_col] == disease_label, tcf4_col]
        ctl = auc_mtx.loc[meta[condition_col] == control_label, tcf4_col]
        _, pval = stats.mannwhitneyu(dis, ctl, alternative='two-sided')
        ps = np.sqrt((dis.std()**2 + ctl.std()**2) / 2)
        d = (dis.mean() - ctl.mean()) / ps if ps > 0 else 0
        summary[f"{tcf4_col}_disease_mean"] = float(dis.mean())
        summary[f"{tcf4_col}_control_mean"] = float(ctl.mean())
        summary[f"{tcf4_col}_cohen_d"] = float(d)
        summary[f"{tcf4_col}_mannwhitney_P"] = float(pval)
    pd.DataFrame([summary]).to_csv(os.path.join(out_dir, "seed_summary.csv"), index=False)
    logger.info(f"  seed={seed} done. tcf4_found={tcf4_found}")
    return summary
