#!/usr/bin/env python3
"""
Nb05: pySCENIC — Human RVF Endothelial Cells (definitive reconstruction; Expanded Methods S2.4)

Runs pyscenic_common.run_scenic_pipeline once (GRNBoost2 random_state 42, AUCell seed 42;
Reduced vs Preserved) on human_RVF_EC_for_scenic.h5ad after removing the cells whose
cell_type is 'Lymphatic Endothelial Cells' or 'Endocardial/Epicardial Cells'.
In the manuscript this is the definitive reconstruction of 7,190 human ECs with 315 regulons
(Expanded Methods S2.4). Its TCF4(+) regulon has 43 genes; the 42 targets without TCF4 are
the target list of the target-level analyses (Figure 3B-3C; Supplemental Figure S1D).
Regulon activity is compared between groups with the five-seed runs instead
(multiseed_vascular/). Not reported in the manuscript: the disease-versus-control
comparisons and plots that the pipeline also writes for this run
(regulon_condition_comparison.csv, the violin and heatmap PDFs).

Requires the cisTarget ranking databases and motif annotation described in README
(External inputs). Reads hs_tfs.txt, every hg38_*.feather file and
motifs-v10nr_clust-nr.hgnc-m0.001-o0.0.tbl from ~/pyscenic_ref/human.

Input:   H5AD_PATH, human_RVF_EC_for_scenic.h5ad (obs "condition" and "cell_type"; adata.raw
         holds the log-normalized matrix that is used)
Outputs: OUT_DIR (results_scenic_human/): adjacencies.csv, df_motifs.pkl, regulons.pkl,
         regulon_summary.csv, cell_metadata.csv, auc_matrix.csv, auc_matrix_with_metadata.csv,
         regulon_condition_comparison.csv, EC_with_scenic.h5ad; FIG_DIR: violin and heatmap
         PDFs; log scenic_human.log in BASE.
         Downstream scripts read this folder as reconstruction/pySCENIC_3rd/results_scenic_human/
         under the project root (regulons.pkl in 03_downstream/make_Fig3B_GSEA_KD1_KD2.py and
         bulk_RNAseq/xian_concordance_v6.py).

Run (scenic environment, Linux server; pyscenic_common.py from 02_pyscenic/ must be on
PYTHONPATH, see README):
    python Nb05_pySCENIC_human.py
"""
import os
import sys
import glob
import logging
import multiprocessing

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pyscenic_common import run_scenic_pipeline

# ================================================================
# Paths
# ================================================================
BASE      = "/path/to/server_home/Documents/pyscenic/2026Mar3rd"
H5AD_PATH = "/path/to/server_home/Documents/pyscenic/2026Mar2nd/h5ad/human_RVF_EC_for_scenic.h5ad"
REFDIR    = os.path.expanduser("~/pyscenic_ref/human")
OUT_DIR   = os.path.join(BASE, "results_scenic_human")
FIG_DIR   = os.path.join(BASE, "figures_scenic_human")

TF_LIST     = os.path.join(REFDIR, "hs_tfs.txt")
RANKING_DBS = sorted(glob.glob(os.path.join(REFDIR, "hg38_*.feather")))
MOTIF_ANNOT = os.path.join(REFDIR, "motifs-v10nr_clust-nr.hgnc-m0.001-o0.0.tbl")

# ================================================================
# Logging
# ================================================================
os.makedirs(BASE, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(BASE, "scenic_human.log"), mode='w'),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)

# ================================================================
# Main
# ================================================================
if __name__ == '__main__':
    multiprocessing.set_start_method('fork', force=True)

    log.info("=" * 60)
    log.info("  Nb05: pySCENIC — Human RVF EC")
    log.info("  Definitive human reconstruction (seed 42)")
    log.info("=" * 60)

    run_scenic_pipeline(
        h5ad_path=H5AD_PATH,
        tf_list_path=TF_LIST,
        ranking_dbs=RANKING_DBS,
        motif_annot=MOTIF_ANNOT,
        out_dir=OUT_DIR,
        fig_dir=FIG_DIR,
        tcf4_name='TCF4',
        condition_col='condition',
        disease_label='Reduced',
        control_label='Preserved',
        timepoint_col=None,
        n_workers=16,
        use_raw=True,
        exclude_celltypes=['Lymphatic Endothelial Cells', 'Endocardial/Epicardial Cells'],
        logger=log,
    )
