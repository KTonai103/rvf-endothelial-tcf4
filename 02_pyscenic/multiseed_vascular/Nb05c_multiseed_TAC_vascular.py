#!/usr/bin/env python3
"""Nb05c: multi-seed pySCENIC — **Mouse TAC Vascular EC** (Capillary + Arterial + Venous).

Five-seed pySCENIC run on the mouse TAC Vascular EC pool (10,776 cells; Supplemental
Table S3; Expanded Methods S2.4). For each seed given with --seeds, runs
pyscenic_common_multiseed.run_scenic_pipeline_seeded (GRNBoost2 and AUCell with that seed;
TAC vs Sham). The per-seed results give the per-seed statistics (Supplemental Table S3B),
the consensus Tcf4(+) AUCell (Figure 2B, 2F; Supplemental Table S3A) and the TAC values of
the candidate filter (Figure 2A; Supplemental Table S3C).

Requires the cisTarget ranking databases and motif annotation described in README
(External inputs). Reads mm_tfs.txt, every mm10__refseq-r80__*.feather file and
motifs-v10nr_clust-nr.mgi-m0.001-o0.0.tbl from ~/pyscenic_ref/mouse.

Input:   --h5ad, mouse_TAC_EC_for_scenic.h5ad (Vascular EC pool written to
         reconstruction/h5ad/04_vascularEC/ by 01_qc_integration/Nb04_EC_Subclustering.ipynb)
Outputs: in --base, results_scenic_TAC_vascular_seed{seed}/ for each seed (files listed in
         pyscenic_common_multiseed.py) and the log scenic_TAC_vascular_multiseed.log.
         The analysis scripts read these folders from
         reconstruction/pySCENIC_2026May2nd20260514/ under the project root.

Usage (scenic environment, Linux server; pyscenic_common.py and pyscenic_common_multiseed.py
from 02_pyscenic/ must be on PYTHONPATH, see README):
    python Nb05c_multiseed_TAC_vascular.py --seeds 0 1 2 3 4 --n_workers 16 \
        --base <output folder> --h5ad <folder>/mouse_TAC_EC_for_scenic.h5ad
or run all three cohorts with submit_all.sh.

Run time: about 6-8 h per seed; the seeds run one after another (30-40 h for 5 seeds).
"""
import os
import sys
import glob
import argparse
import logging
import multiprocessing

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pyscenic_common_multiseed import run_scenic_pipeline_seeded

BASE_DEFAULT = "/path/to/server_home/Documents/pyscenic/2026May2nd"
H5AD_DEFAULT = "/path/to/server_home/Documents/pyscenic/2026May2nd/h5ad/mouse_TAC_EC_for_scenic.h5ad"
REFDIR = os.path.expanduser("~/pyscenic_ref/mouse")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", required=True,
                   help="e.g. --seeds 0 1 2 3 4 (N=5)")
    p.add_argument("--n_workers", type=int, default=16)
    p.add_argument("--base", default=BASE_DEFAULT)
    p.add_argument("--h5ad", default=H5AD_DEFAULT)
    args = p.parse_args()

    multiprocessing.set_start_method('fork', force=True)
    os.makedirs(args.base, exist_ok=True)

    log_path = os.path.join(args.base, "scenic_TAC_vascular_multiseed.log")
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s [%(levelname)s] %(message)s',
                        handlers=[logging.FileHandler(log_path, mode='a'),
                                  logging.StreamHandler()])
    log = logging.getLogger("Nb05c_TAC_vascular")

    tf_list = os.path.join(REFDIR, "mm_tfs.txt")
    ranking_dbs = sorted(glob.glob(os.path.join(REFDIR, "mm10__refseq-r80__*.feather")))
    motif_annot = os.path.join(REFDIR, "motifs-v10nr_clust-nr.mgi-m0.001-o0.0.tbl")

    log.info(f"H5AD: {args.h5ad}")
    log.info(f"Output base: {args.base}")
    log.info(f"Seeds: {args.seeds}, n_workers: {args.n_workers}")

    for seed in args.seeds:
        out_dir = os.path.join(args.base, f"results_scenic_TAC_vascular_seed{seed}")
        fig_dir = os.path.join(args.base, f"figures_scenic_TAC_vascular_seed{seed}")
        log.info("=" * 60)
        log.info(f"  TAC Vascular EC seed={seed}  out={out_dir}")
        log.info("=" * 60)
        run_scenic_pipeline_seeded(
            h5ad_path=args.h5ad,
            tf_list_path=tf_list,
            ranking_dbs=ranking_dbs,
            motif_annot=motif_annot,
            out_dir=out_dir, fig_dir=fig_dir,
            tcf4_name='Tcf4',
            condition_col='condition',
            disease_label='TAC', control_label='Sham',
            seed=seed,
            timepoint_col='timepoint',
            n_workers=args.n_workers,
            use_raw=True,
            logger=log,
        )
    log.info(f"all TAC Vascular EC seeds {args.seeds} complete")


if __name__ == '__main__':
    main()
