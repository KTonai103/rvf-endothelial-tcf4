#!/usr/bin/env python3
"""
P1e — Supplemental Table S5A: endothelial TCF4 readouts versus on-LVAD PAPI
(human Vascular EC pool, n = 8 patients, per-patient means, two-sided Spearman).

Pre-specified family (Benjamini–Hochberg over the 3 tests, and again over the 2 tests
that remain after excluding the partly circular AUCell readout):
  1. consensus TCF4(+) AUCell: per-cell mean over the four seeds that retained the regulon
     (seeds 1-4 of the five-seed Vascular-EC run), averaged over each patient's cells (as in P1d)
  2. TCF4 mRNA: mean log-normalized expression (normalize_total 1e4, log1p)
  3. CausalCore module score: the 142 knockdown-anchored genes (TCF4 not included),
     scanpy score_genes (ctrl_size 50, n_bins 25, random_state 42)
Separate readout, outside the family (no FDR): the two EC-quiescence GO:BP gene scores
(negative regulation of EC proliferation / of EC migration), per-patient means of the
cell-level scores cached by 03_downstream/make_Supp_S6_quiescence_panels.py.

Inputs
------
  reconstruction/h5ad/04_vascularEC/human_RVF_EC_for_scenic.h5ad           (human Vascular EC, 7,220 cells)
  reconstruction/pySCENIC_2026May2nd20260514/results_scenic_human_vascular_seed{1..4}/auc_matrix.csv
  bulk_RNAseq/results_bulk_RNAseq/gene_modules/CausalCore_KD142_positive.txt
  reconstruction/figures/Supp_S6/_data_R1/quiescence_scores_human_VascularEC.npz
  de-identified clinical table (PAPI) via clinical_loader.py (not distributed)

Outputs (--outdir, default reconstruction/results_phase1_papi/)
-------
  SuppTable_S5A_patient_readouts.csv
  SuppTable_S5A_correlations.csv

--check compares the rounded results with the values printed in Supplemental Table S5A
and exits with status 1 if any differs.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests

ROOT = Path("/path/to/RVFailure_scRNA_TCF4")
BASE = ROOT / "reconstruction"
sys.path.insert(0, str(Path(__file__).resolve().parent))   # release layout: clinical_loader.py sits next to this file
sys.path.insert(1, str(BASE / "scripts"))                   # analysis layout
import clinical_loader as cl  # noqa: E402

H5 = BASE / "h5ad" / "04_vascularEC" / "human_RVF_EC_for_scenic.h5ad"
SCENIC_ROOT = BASE / "pySCENIC_2026May2nd20260514"
TCF4_SEEDS = [1, 2, 3, 4]
CC142 = ROOT / "bulk_RNAseq" / "results_bulk_RNAseq" / "gene_modules" / "CausalCore_KD142_positive.txt"
QCACHE = BASE / "figures" / "Supp_S6" / "_data_R1" / "quiescence_scores_human_VascularEC.npz"
SEED = 42

FAMILY = ["aucell", "tcf4_mrna", "causalcore142"]
LABELS = {
    "aucell": "Consensus TCF4(+) AUCell (regulon)",
    "tcf4_mrna": "TCF4 mRNA (single gene)",
    "causalcore142": "CausalCore module score (142)",
    "q_prolif": "EC-quiescence: neg.reg. EC proliferation",
    "q_migr": "EC-quiescence: neg.reg. EC migration",
}
# Values printed in Supplemental Table S5A (strings, so that the comparison uses the article's rounding)
ARTICLE = {
    "aucell": dict(rho="-0.922", p="0.0011", q3="0.003"),
    "tcf4_mrna": dict(rho="-0.874", p="0.0045", q3="0.007", q2="0.009"),
    "causalcore142": dict(rho="-0.551", p="0.157", q3="0.157"),
    "q_prolif": dict(rho="-0.731", p="0.040"),
    "q_migr": dict(rho="-0.563", p="0.146"),
}


def patient_of(names) -> np.ndarray:
    return pd.Series(np.asarray(names).astype(str)).str.extract(r"hRVF_(P\d|R\d)")[0].values


def consensus_aucell() -> pd.Series:
    """Per-cell mean of TCF4(+) AUCell over the four seeds that retained the regulon."""
    cols = {}
    for s in TCF4_SEEDS:
        df = pd.read_csv(SCENIC_ROOT / f"results_scenic_human_vascular_seed{s}" / "auc_matrix.csv", index_col=0)
        if "TCF4(+)" not in df.columns:
            raise RuntimeError(f"seed {s}: TCF4(+) regulon missing")
        cols[s] = df["TCF4(+)"]
    cells = sorted(set.intersection(*[set(v.index) for v in cols.values()]))
    return pd.DataFrame({s: v.reindex(cells).values for s, v in cols.items()}, index=cells).mean(axis=1)


def rounded(v: float, ref: str) -> str:
    """Format v with as many decimals as the article's value ref."""
    return f"{v:.{len(ref.split('.')[1])}f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=str(BASE / "results_phase1_papi"))
    ap.add_argument("--check", action="store_true", help="compare with the values printed in Supplemental Table S5A")
    args = ap.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    a = sc.read_h5ad(H5)
    print(f"Vascular EC: {a.n_obs} cells x {a.n_vars} genes")
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    pid = np.asarray(a.obs["patient_id"].astype(str).values)

    # 2. TCF4 mRNA (log-normalized)
    x = a[:, "TCF4"].X
    tcf4 = np.asarray(x.todense()).ravel() if sp.issparse(x) else np.asarray(x).ravel()

    # 3. CausalCore (142, TCF4 not included)
    genes = [g.strip() for g in CC142.read_text().splitlines() if g.strip() and g.strip() != "TCF4"]
    used = [g for g in genes if g in set(a.var_names)]
    print(f"CausalCore: {len(used)} of {len(genes)} genes detected")
    sc.tl.score_genes(a, used, score_name="CC142", ctrl_size=50, n_bins=25, random_state=SEED, use_raw=False)

    cell = pd.DataFrame({"patient_id": pid, "tcf4_mrna": tcf4, "causalcore142": a.obs["CC142"].values},
                        index=a.obs_names.astype(str))

    # 1. consensus AUCell
    auc = consensus_aucell()
    auc_df = pd.DataFrame({"aucell": auc.values, "patient_id": patient_of(auc.index)}, index=auc.index)

    # quiescence scores (cell level, cached by make_Supp_S6_quiescence_panels.py)
    z = np.load(QCACHE, allow_pickle=False)
    q = pd.DataFrame({"q_prolif": z["score0"], "q_migr": z["score1"], "patient_id": patient_of(z["obs_names"])},
                     index=z["obs_names"].astype(str))
    if set(q.index) != set(cell.index):
        raise RuntimeError("quiescence cache cells differ from the Vascular EC h5ad")

    papi = cl.get_papi_dict()
    rows = []
    for p in cl.PATIENT_ORDER:
        rows.append({
            "patient_id": p, "condition": cl.CONDITION[p], "papi": papi[p],
            "n_cells": int((cell["patient_id"] == p).sum()),
            "aucell": auc_df.loc[auc_df["patient_id"] == p, "aucell"].mean(),
            "tcf4_mrna": cell.loc[cell["patient_id"] == p, "tcf4_mrna"].mean(),
            "causalcore142": cell.loc[cell["patient_id"] == p, "causalcore142"].mean(),
            "q_prolif": q.loc[q["patient_id"] == p, "q_prolif"].mean(),
            "q_migr": q.loc[q["patient_id"] == p, "q_migr"].mean(),
        })
    per = pd.DataFrame(rows).set_index("patient_id")
    per.to_csv(outdir / "SuppTable_S5A_patient_readouts.csv")

    res = []
    for k in FAMILY + ["q_prolif", "q_migr"]:
        rho, p = spearmanr(per["papi"], per[k])
        res.append({"readout": k, "label": LABELS[k], "n": len(per), "spearman_rho": rho, "p": p})
    res = pd.DataFrame(res).set_index("readout")
    res["bh_fdr_3tests"] = np.nan
    res.loc[FAMILY, "bh_fdr_3tests"] = multipletests(res.loc[FAMILY, "p"], method="fdr_bh")[1]
    two = ["tcf4_mrna", "causalcore142"]
    res["bh_fdr_2tests_excl_aucell"] = np.nan
    res.loc[two, "bh_fdr_2tests_excl_aucell"] = multipletests(res.loc[two, "p"], method="fdr_bh")[1]
    res.to_csv(outdir / "SuppTable_S5A_correlations.csv")
    print(res.to_string(float_format=lambda v: f"{v:.4g}"))

    if args.check:
        bad = []
        for k, ref in ARTICLE.items():
            got = {"rho": res.at[k, "spearman_rho"], "p": res.at[k, "p"],
                   "q3": res.at[k, "bh_fdr_3tests"], "q2": res.at[k, "bh_fdr_2tests_excl_aucell"]}
            for f, r in ref.items():
                g = rounded(got[f], r)
                if g != r:
                    bad.append(k)
                print(f"  check {k:14s} {f:3s} article {r:>7s}  computed {g:>7s}  ({got[f]:.6g})  "
                      f"{'OK' if g == r else 'DIFFERS'}")
        if bad:
            sys.exit(f"values differ from Supplemental Table S5A: {sorted(set(bad))}")
        print("all values match Supplemental Table S5A")


if __name__ == "__main__":
    main()
