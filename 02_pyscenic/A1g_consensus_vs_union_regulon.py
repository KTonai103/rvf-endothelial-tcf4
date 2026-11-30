#!/usr/bin/env python3
"""A1g — Consensus, union and intersection versions of the TCF4(+)/Tcf4(+) regulon
across the five pySCENIC seeds (Supplemental Table S3A; Expanded Methods S2.4).

The regulon is reconstructed in only some of the five seeds of each cohort
(Supplemental Table S3B). For each cohort (PAB vs Sham, TAC vs Sham, human Reduced
vs Preserved) this script computes one cell-level disease-versus-control Cohen's d
(n-weighted pooled SD) under three ways of combining the seeds:

  CONSENSUS    : per-cell mean of the regulon's AUCell over the seeds in which it
                 was reconstructed (each seed's AUCell is computed on that seed's
                 own target set), as defined in Methods 2.7.

  UNION        : union of the target genes over the detecting seeds, scored once
                 per cohort with Scanpy score_genes.

  INTERSECTION : intersection of the target genes over the detecting seeds, scored
                 the same way.

Inputs (under the project root):
  reconstruction/pySCENIC_2026May2nd20260514/results_scenic_{PAB,TAC,human}_vascular_seed{0..4}/
      regulons.pkl and auc_matrix.csv (written by multiseed_vascular/Nb05c_*.py)
  reconstruction/h5ad/04_vascularEC/{mouse_PAB,mouse_TAC,human_RVF}_EC_for_scenic.h5ad
      (Vascular EC pools; obs "condition")

Outputs (under reconstruction/):
  results_phase5_filter/A1g_consensus_vs_union_regulon.csv
      one row per cohort; d_consensus_aucell, d_union_score_genes and
      d_intersection_score_genes are the Consensus, Union and Intersection d of
      Supplemental Table S3A, and n_det is the number of detecting seeds (of 5)
  results_phase5_filter/A1g_union_gene_sets.txt
      the union and intersection gene lists

Not reported in the manuscript: the union gene set scored with pySCENIC AUCell
(d_union_aucell; computed only when pySCENIC can be imported, which it cannot in
scrna-main-2026Feb) and the pairwise Jaccard index of the per-seed target sets
(mean_pairwise_jaccard).

Run (scrna-main-2026Feb): python A1g_consensus_vs_union_regulon.py
"""
from __future__ import annotations
import pickle, warnings
from pathlib import Path
import numpy as np, pandas as pd, scanpy as sc

warnings.filterwarnings("ignore")

BASE = Path("/path/to/RVFailure_scRNA_TCF4/reconstruction")
SCENIC = BASE / "pySCENIC_2026May2nd20260514"
H5 = BASE / "h5ad" / "04_vascularEC"
OUT = BASE / "results_phase5_filter"
OUT.mkdir(exist_ok=True)

COHORTS = [
    dict(key="PAB",   src="PAB",   reg="Tcf4(+)", h5="mouse_PAB_EC_for_scenic.h5ad", ctrl="Sham",      dis="PAB"),
    dict(key="TAC",   src="TAC",   reg="Tcf4(+)", h5="mouse_TAC_EC_for_scenic.h5ad", ctrl="Sham",      dis="TAC"),
    dict(key="Human", src="human", reg="TCF4(+)", h5="human_RVF_EC_for_scenic.h5ad", ctrl="Preserved", dis="Reduced"),
]

try:
    from ctxcore.genesig import GeneSignature
    from pyscenic.aucell import aucell as pyscenic_aucell
    HAVE_AUCELL = True
except Exception as e:  # pragma: no cover
    HAVE_AUCELL = False
    print(f"[warn] pyscenic AUCell unavailable ({e}); will report score_genes only for union.")


def cohen_d(a, b):
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return np.nan
    sp = np.sqrt(((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1)) / (na + nb - 2))
    return (np.mean(a) - np.mean(b)) / sp if sp > 0 else np.nan


def per_seed_targets(src, reg):
    """Return {seed: [targets]} for seeds where the regulon was reconstructed."""
    out = {}
    for s in range(5):
        p = SCENIC / f"results_scenic_{src}_vascular_seed{s}" / "regulons.pkl"
        if not p.exists():
            continue
        with open(p, "rb") as f:
            rd = pickle.load(f)["regulon_dict"]
        if reg in rd:
            out[s] = sorted(set(rd[reg]))
    return out


def per_seed_aucell(src, reg):
    """Return DataFrame cells x detecting-seeds of the TCF4 AUCell."""
    cols = {}
    for s in range(5):
        p = SCENIC / f"results_scenic_{src}_vascular_seed{s}" / "auc_matrix.csv"
        if not p.exists():
            continue
        auc = pd.read_csv(p, index_col=0)
        if reg in auc.columns:
            cols[f"seed{s}"] = auc[reg]
    return pd.DataFrame(cols)


rows = []
gene_set_log = []
for c in COHORTS:
    key, src, reg = c["key"], c["src"], c["reg"]
    print(f"\n===== {key} =====")
    tgt = per_seed_targets(src, reg)
    det = sorted(tgt.keys())
    sizes = {s: len(tgt[s]) for s in det}
    union = sorted(set().union(*tgt.values())) if tgt else []
    inter = sorted(set.intersection(*[set(tgt[s]) for s in det])) if tgt else []
    print(f"  detecting seeds: {det}  per-seed target sizes: {sizes}")
    print(f"  UNION targets: {len(union)}   INTERSECTION targets: {len(inter)}")
    # pairwise Jaccard among detecting seeds (not reported in the manuscript)
    jac = []
    for i in range(len(det)):
        for j in range(i + 1, len(det)):
            a, b = set(tgt[det[i]]), set(tgt[det[j]])
            jac.append(len(a & b) / len(a | b) if (a | b) else np.nan)
    print(f"  pairwise target Jaccard (detecting seeds): {[round(x,3) for x in jac]}")

    gene_set_log.append(f">{key}_UNION ({len(union)} genes)\n" + ", ".join(union))
    gene_set_log.append(f">{key}_INTERSECTION ({len(inter)} genes)\n" + ", ".join(inter))

    # condition labels
    ad = sc.read_h5ad(H5 / c["h5"])
    cond = ad.obs["condition"].astype(str)

    # ---- CONSENSUS AUCell ----
    auc_df = per_seed_aucell(src, reg)
    consensus = auc_df.mean(axis=1)
    j = pd.DataFrame({"auc": consensus}).join(cond.rename("cond"), how="inner")
    d_cons = cohen_d(j.loc[j["cond"] == c["dis"], "auc"].values,
                     j.loc[j["cond"] == c["ctrl"], "auc"].values)
    print(f"  CONSENSUS AUCell  d = {d_cons:+.3f}")

    # restrict expression to the Vascular pool cells used by pySCENIC (auc index)
    pool_cells = auc_df.index
    adv = ad[ad.obs_names.isin(pool_cells)].copy()
    # Log-normalise .X from raw counts (layers["counts"] if present): normalize_total(1e4)
    # -> log1p, the normalisation used for the CausalCore module scores
    # (03_downstream/make_Fig3D_module_142.py; Figure 3F). sc.tl.score_genes below is called
    # with Scanpy's default use_raw, so it scores adata.raw when the h5ad has one; the union
    # AUCell variant uses this .X.
    if "counts" in adv.layers:
        adv.X = adv.layers["counts"].copy()
    sc.pp.normalize_total(adv, target_sum=1e4)
    sc.pp.log1p(adv)
    condv = adv.obs["condition"].astype(str)

    # ---- UNION via score_genes ----
    present_union = [g for g in union if g in adv.var_names]
    sc.tl.score_genes(adv, present_union, score_name="union_sg", random_state=42)
    sg = adv.obs["union_sg"]
    d_union_sg = cohen_d(sg[condv == c["dis"]].values, sg[condv == c["ctrl"]].values)
    print(f"  UNION score_genes d = {d_union_sg:+.3f}  ({len(present_union)}/{len(union)} genes present)")

    # ---- INTERSECTION via score_genes ----
    present_inter = [g for g in inter if g in adv.var_names]
    d_inter_sg = np.nan
    if present_inter:
        sc.tl.score_genes(adv, present_inter, score_name="inter_sg", random_state=42)
        si = adv.obs["inter_sg"]
        d_inter_sg = cohen_d(si[condv == c["dis"]].values, si[condv == c["ctrl"]].values)
    print(f"  INTERSECTION score_genes d = {d_inter_sg:+.3f}  ({len(present_inter)}/{len(inter)} genes present)")

    # ---- UNION via pySCENIC AUCell (not reported in the manuscript) ----
    d_union_auc = np.nan
    if HAVE_AUCELL and present_union:
        expr = pd.DataFrame(adv.X.toarray() if hasattr(adv.X, "toarray") else np.asarray(adv.X),
                            index=adv.obs_names, columns=adv.var_names)
        gs = GeneSignature(name=f"{reg}_union", gene2weight={g: 1.0 for g in present_union})
        auc_union = pyscenic_aucell(expr, [gs], num_workers=1)
        col = auc_union.columns[0]
        au = auc_union[col]
        aud = au.reindex(adv.obs_names)
        d_union_auc = cohen_d(aud[condv == c["dis"]].values, aud[condv == c["ctrl"]].values)
        print(f"  UNION AUCell      d = {d_union_auc:+.3f}")

    rows.append(dict(
        cohort=key, detecting_seeds=",".join(map(str, det)), n_det=len(det),
        per_seed_target_sizes=";".join(f"{s}:{sizes[s]}" for s in det),
        union_n=len(union), intersection_n=len(inter),
        mean_pairwise_jaccard=round(float(np.nanmean(jac)), 3) if jac else np.nan,
        d_consensus_aucell=round(float(d_cons), 3),
        d_union_aucell=round(float(d_union_auc), 3) if not np.isnan(d_union_auc) else np.nan,
        d_union_score_genes=round(float(d_union_sg), 3),
        d_intersection_score_genes=round(float(d_inter_sg), 3) if not np.isnan(d_inter_sg) else np.nan,
    ))

df = pd.DataFrame(rows)
df.to_csv(OUT / "A1g_consensus_vs_union_regulon.csv", index=False)
(OUT / "A1g_union_gene_sets.txt").write_text("\n\n".join(gene_set_log))
print("\n================ SUMMARY ================")
print(df.to_string(index=False))
print(f"\nWrote: {OUT/'A1g_consensus_vs_union_regulon.csv'}")
print(f"Wrote: {OUT/'A1g_union_gene_sets.txt'}")
