#!/usr/bin/env python3
"""
A6 — Candidate filter on the five-seed Vascular EC pySCENIC results
(Figure 2A; Supplemental Table S3C; Methods 2.7; Expanded Methods S2.4).

Starts from the union of the human regulons over the five seeds and uses the cell-level
disease-versus-control Cohen's d of each regulon's AUCell in each seed.

  Stage (i)   Human Reduced vs Preserved: Cohen's d > 0.2 in >= 3 of the 5 seeds
              (a seed in which the regulon was not reconstructed does not count).

  Stage (ii)  RSS: for each regulon, the median over seeds of its maximum regulon
              specificity score (RSS) across the leiden_vasc EC subclusters must be
              above the 10th percentile of all union regulons.
              Not reported in the manuscript: stage (ii) did not remove any of the 11
              regulons that passed stage (i), so the manuscript reports the filter as
              two stages (Figure 2A, Supplemental Table S3C).

  Stage (iii) Mouse RV specificity (stage (ii) of the manuscript), with TF names
              matched case-insensitively (human TCF4 vs mouse Tcf4):
              PAB: Cohen's d > 0.2 in >= 2 of the 5 PAB seeds;
              TAC: |Cohen's d| < 0.2 in every TAC seed in which the regulon was
                   reconstructed (a regulon never reconstructed in TAC passes).

In the manuscript the filter goes from 535 union regulons to 11 after stage (i) and to 3,
TCF4(+), ELK3(+) and ERF(+), after the mouse criterion (Results 3.2; Supplemental Table S3C).

Inputs (under reconstruction/):
  pySCENIC_2026May2nd20260514/results_scenic_{human,PAB,TAC}_vascular_seed{0..4}/auc_matrix.csv
      (written by multiseed_vascular/Nb05c_*.py)
  h5ad/04_vascularEC/{human_RVF,mouse_PAB,mouse_TAC}_EC_for_scenic.h5ad
      (obs "condition", and "leiden_vasc" or "leiden_ec")

Outputs (under reconstruction/):
  results_phase5_filter/A6_filter_stage_i_human_disease_d.csv       stage (i)
  results_phase5_filter/A6_filter_stage_ii_EC_subtype_RSS.csv       stage (ii), RSS (not reported)
  results_phase5_filter/A6_filter_stage_iii_mouse_RV_specific.csv   mouse criterion
  results_phase5_filter/A6_filter_funnel_summary.csv                regulons left after each stage
  figures/Fig2A_v3_filter_funnel.pdf
      funnel plot of all three stages, including the RSS stage; Figure 2A of the
      manuscript shows the two reported stages

Run (scrna-main-2026Feb): python A6_Filter_Stages_v3.py
"""
from __future__ import annotations
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from scipy.spatial.distance import jensenshannon

warnings.filterwarnings("ignore")
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["pdf.fonttype"] = 42

BASE = Path("/path/to/RVFailure_scRNA_TCF4/reconstruction")
SCENIC = BASE / "pySCENIC_2026May2nd20260514"
H5AD_DIR = BASE / "h5ad" / "04_vascularEC"
RES = BASE / "results_phase5_filter"
RES.mkdir(parents=True, exist_ok=True)
FIG_DIR = BASE / "figures"

COHORT_TO_DISEASE_LABEL = {"human": "Reduced", "PAB": "PAB", "TAC": "TAC"}
COHORT_TO_CONTROL_LABEL = {"human": "Preserved", "PAB": "Sham", "TAC": "Sham"}


def cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    """Cohen's d with the n-weighted pooled SD (no Hedges correction) for two 1-D arrays."""
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return np.nan
    mx, my = float(x.mean()), float(y.mean())
    vx, vy = float(x.var(ddof=1)), float(y.var(ddof=1))
    pooled = np.sqrt(((nx - 1) * vx + (ny - 1) * vy) / (nx + ny - 2))
    if pooled == 0 or not np.isfinite(pooled):
        return np.nan
    return (mx - my) / pooled


def load_cohort_seeds(cohort: str) -> dict[int, pd.DataFrame]:
    """Return {seed: AUC matrix DataFrame (cells x regulons)} for the cohort's 5 seeds."""
    out = {}
    for s in range(5):
        p = SCENIC / f"results_scenic_{cohort}_vascular_seed{s}" / "auc_matrix.csv"
        if p.exists():
            out[s] = pd.read_csv(p, index_col=0)
    return out


def load_cell_metadata(cohort: str) -> pd.DataFrame:
    """Return per-cell metadata: index = obs_names, columns include 'condition' and 'leiden_vasc'."""
    import scanpy as sc
    h5 = {"human": "human_RVF_EC_for_scenic.h5ad",
          "PAB":   "mouse_PAB_EC_for_scenic.h5ad",
          "TAC":   "mouse_TAC_EC_for_scenic.h5ad"}[cohort]
    ad = sc.read_h5ad(H5AD_DIR / h5)
    cols = ["condition"]
    if "leiden_vasc" in ad.obs.columns:
        cols.append("leiden_vasc")
    elif "leiden_ec" in ad.obs.columns:
        cols.append("leiden_ec")
    meta = ad.obs[cols].copy()
    meta = meta.rename(columns={"leiden_ec": "leiden_vasc"})
    return meta


def per_regulon_d(auc: pd.DataFrame, meta: pd.DataFrame, disease: str, control: str) -> pd.Series:
    """Return Series indexed by regulon -> Cohen's d (disease minus control)."""
    common = auc.index.intersection(meta.index)
    auc2 = auc.loc[common]
    cond = meta.loc[common, "condition"].astype(str).values
    is_d = (cond == disease)
    is_c = (cond == control)
    if is_d.sum() < 2 or is_c.sum() < 2:
        raise RuntimeError(f"Insufficient cells: disease={is_d.sum()}, control={is_c.sum()}")
    ds = {}
    Xd = auc2.values[is_d]
    Xc = auc2.values[is_c]
    nx, ny = Xd.shape[0], Xc.shape[0]
    mx = Xd.mean(axis=0); my = Xc.mean(axis=0)
    vx = Xd.var(axis=0, ddof=1); vy = Xc.var(axis=0, ddof=1)
    pooled = np.sqrt(((nx - 1) * vx + (ny - 1) * vy) / (nx + ny - 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.where(pooled > 0, (mx - my) / pooled, np.nan)
    return pd.Series(d, index=auc2.columns, name="cohen_d")


def per_regulon_rss(auc: pd.DataFrame, meta: pd.DataFrame, subtype_col: str = "leiden_vasc") -> pd.Series:
    """
    RSS_max across EC subtypes for each regulon in this seed's AUC matrix.

    RSS = 1 - Jensen-Shannon distance (scipy.spatial.distance.jensenshannon, natural log)
    between the regulon's AUCell distribution over cells and the indicator distribution of
    one EC subtype. For each regulon, compute RSS to each EC subtype, then take the max.
    """
    common = auc.index.intersection(meta.index)
    if subtype_col not in meta.columns:
        return pd.Series(np.nan, index=auc.columns, name="rss_max")
    sub = meta.loc[common, subtype_col].astype(str).values
    auc2 = auc.loc[common]
    cats = sorted(set(sub))
    if len(cats) < 2:
        return pd.Series(np.nan, index=auc.columns, name="rss_max")

    # Normalize regulon AUC across cells to a probability vector (sum-to-1)
    a = auc2.values
    a_sum = a.sum(axis=0)
    a_sum[a_sum == 0] = np.nan
    P_reg = a / a_sum  # cells x regulons

    rss_max = np.full(auc2.shape[1], -np.inf)
    for c in cats:
        ind = (sub == c).astype(float)
        if ind.sum() == 0:
            continue
        P_ct = ind / ind.sum()  # cells, sum=1
        # JSD per regulon column vs P_ct
        # scipy jensenshannon returns distance (sqrt(JSD)); we use 1 - JSD-distance as RSS
        for j in range(P_reg.shape[1]):
            pj = P_reg[:, j]
            if not np.isfinite(pj).all():
                continue
            jsd = jensenshannon(pj, P_ct)
            rss = 1.0 - float(jsd) if np.isfinite(jsd) else np.nan
            if rss > rss_max[j]:
                rss_max[j] = rss
    rss_max[~np.isfinite(rss_max)] = np.nan
    return pd.Series(rss_max, index=auc2.columns, name="rss_max")


def _norm_tf_name(name: str) -> str:
    """Strip '(+)' and uppercase the TF symbol for cross-species matching."""
    return name.replace("(+)", "").upper()


def main() -> None:
    # ---- Stage (i): Human per-regulon d per seed ----
    print("=" * 60)
    print("Stage (i) — Human Vascular disease-vs-control d per seed")
    print("=" * 60)
    human_aucs = load_cohort_seeds("human")
    human_meta = load_cell_metadata("human")
    print(f"  Loaded {len(human_aucs)} human seeds; meta cells = {len(human_meta)}")

    human_d = {}
    for s, auc in human_aucs.items():
        d = per_regulon_d(auc, human_meta, disease="Reduced", control="Preserved")
        human_d[s] = d
        print(f"  human seed{s}: n_regulons={len(d)}, d>0.2: {int((d > 0.2).sum())}")

    # All regulons ever seen in any human seed
    all_human_regulons = sorted(set().union(*[set(d.index) for d in human_d.values()]))
    print(f"  Union of regulons across 5 seeds: {len(all_human_regulons)}")

    # Build per-regulon × per-seed d matrix
    stage_i = pd.DataFrame(index=all_human_regulons, columns=[f"d_seed{s}" for s in human_d])
    for s, d in human_d.items():
        stage_i.loc[d.index, f"d_seed{s}"] = d.values
    stage_i = stage_i.astype(float)

    # detection counts and effect-size counts
    stage_i["n_seeds_detected"] = stage_i.notna().sum(axis=1)
    stage_i["n_seeds_d_gt_0_2"] = (stage_i.filter(like="d_seed") > 0.2).sum(axis=1)
    stage_i["d_median"] = stage_i.filter(like="d_seed").median(axis=1)
    stage_i["d_min"] = stage_i.filter(like="d_seed").min(axis=1)
    stage_i["d_max"] = stage_i.filter(like="d_seed").max(axis=1)
    stage_i["passed_stage_i"] = stage_i["n_seeds_d_gt_0_2"] >= 3
    stage_i = stage_i.sort_values(["passed_stage_i", "n_seeds_d_gt_0_2", "d_median"],
                                  ascending=[False, False, False])
    stage_i.to_csv(RES / "A6_filter_stage_i_human_disease_d.csv")
    n_stage_i = int(stage_i["passed_stage_i"].sum())
    print(f"  >= 3/5 seeds with d > 0.2 (Stage i passers): {n_stage_i}")

    # ---- Stage (ii): EC subtype RSS_max across leiden_vasc (not reported in the manuscript) ----
    print()
    print("=" * 60)
    print("Stage (ii) — RSS_max across EC subtypes (Vascular pool)")
    print("=" * 60)

    rss_per_seed = {}
    for s, auc in human_aucs.items():
        rss = per_regulon_rss(auc, human_meta)
        rss_per_seed[s] = rss
        print(f"  human seed{s}: RSS computed (median={rss.median():.4f}, max={rss.max():.4f})")

    stage_ii_full = pd.DataFrame(index=all_human_regulons,
                                 columns=[f"rss_seed{s}" for s in rss_per_seed])
    for s, rss in rss_per_seed.items():
        stage_ii_full.loc[rss.index, f"rss_seed{s}"] = rss.values
    stage_ii_full = stage_ii_full.astype(float)
    stage_ii_full["rss_median"] = stage_ii_full.filter(like="rss_seed").median(axis=1)
    # Bottom-10% cutoff of the median RSS, computed over all union regulons (stage_i.index)
    passers = stage_i[stage_i["passed_stage_i"]].index
    rss_pool = stage_ii_full.loc[stage_i.index, "rss_median"].dropna()
    cutoff = float(rss_pool.quantile(0.10))
    print(f"  RSS bottom-10% cutoff (across all union regulons): {cutoff:.4f}")
    stage_ii_full["passed_stage_ii"] = stage_ii_full["rss_median"] > cutoff
    stage_ii_full.to_csv(RES / "A6_filter_stage_ii_EC_subtype_RSS.csv")
    stage_ii_passers = stage_i.index[
        (stage_i["passed_stage_i"]) &
        (stage_ii_full.loc[stage_i.index, "passed_stage_ii"])
    ]
    n_stage_ii = len(stage_ii_passers)
    print(f"  Stage (ii) passers (also passed Stage i): {n_stage_ii}")

    # ---- Stage (iii): mouse RV-specificity by effect size (stage (ii) of the manuscript) ----
    print()
    print("=" * 60)
    print("Stage (iii) — PAB enriched AND TAC trivial (effect-size criterion)")
    print("=" * 60)

    mouse_d = {}
    for cohort in ("PAB", "TAC"):
        aucs = load_cohort_seeds(cohort)
        meta = load_cell_metadata(cohort)
        per_seed = {}
        for s, auc in aucs.items():
            d = per_regulon_d(auc, meta,
                              disease=COHORT_TO_DISEASE_LABEL[cohort],
                              control=COHORT_TO_CONTROL_LABEL[cohort])
            per_seed[s] = d
            print(f"  {cohort} seed{s}: n_regulons={len(d)}, d>0.2: {int((d > 0.2).sum())}")
        mouse_d[cohort] = per_seed

    # Stage (iii) evaluation: per human regulon, find its mouse-name (case-insensitive)
    rows = []
    for hreg in stage_ii_passers:
        norm = _norm_tf_name(hreg)
        # Build PAB/TAC per-seed d series matched by normalized name
        pab_ds = {}
        tac_ds = {}
        for s, d in mouse_d["PAB"].items():
            for mreg in d.index:
                if _norm_tf_name(mreg) == norm:
                    pab_ds[s] = float(d.loc[mreg])
                    break
        for s, d in mouse_d["TAC"].items():
            for mreg in d.index:
                if _norm_tf_name(mreg) == norm:
                    tac_ds[s] = float(d.loc[mreg])
                    break

        pab_det = len(pab_ds)
        pab_pass = sum(v > 0.2 for v in pab_ds.values())
        pab_pass_ok = pab_pass >= 2

        tac_det = len(tac_ds)
        if tac_det == 0:
            tac_pass_ok = True  # never reconstructed in TAC -> treated as trivial in TAC (S2.4)
        else:
            tac_pass_ok = all(abs(v) < 0.2 for v in tac_ds.values())

        passed_iii = pab_pass_ok and tac_pass_ok
        rows.append({
            "regulon": hreg,
            "norm_tf": norm,
            "pab_detection_seeds": pab_det,
            "pab_n_seeds_d_gt_0_2": pab_pass,
            "pab_d_values": ",".join(f"{v:+.3f}" for v in pab_ds.values()) if pab_ds else "-",
            "tac_detection_seeds": tac_det,
            "tac_n_seeds_abs_d_lt_0_2": sum(abs(v) < 0.2 for v in tac_ds.values()),
            "tac_d_values": ",".join(f"{v:+.3f}" for v in tac_ds.values()) if tac_ds else "-",
            "passed_stage_iii_pab": pab_pass_ok,
            "passed_stage_iii_tac": tac_pass_ok,
            "passed_stage_iii": passed_iii,
        })
    stage_iii = pd.DataFrame(rows).set_index("regulon")
    stage_iii = stage_iii.sort_values(["passed_stage_iii", "pab_n_seeds_d_gt_0_2"], ascending=[False, False])
    stage_iii.to_csv(RES / "A6_filter_stage_iii_mouse_RV_specific.csv")

    final_passers = stage_iii.index[stage_iii["passed_stage_iii"]].tolist()
    n_final = len(final_passers)
    print(f"  Stage (iii) final passers: {n_final}")
    print(f"  Final candidate TFs: {final_passers}")

    # ---- Funnel summary ----
    funnel = pd.DataFrame([
        {"stage": "0_all_regulons_union",     "label": "All human Vascular regulons (union across 5 seeds)", "n": len(all_human_regulons)},
        {"stage": "1_disease_up",             "label": "Stage (i): d > 0.2 in >= 3/5 human seeds",          "n": n_stage_i},
        {"stage": "2_EC_subtype_active",      "label": "Stage (ii): EC-subtype RSS > bottom-10% cutoff",    "n": n_stage_ii},
        {"stage": "3_RV_specific_effectsize", "label": "Stage (iii): PAB d>0.2 in >=2/5 AND |TAC d|<0.2 all",
         "n": n_final},
    ])
    funnel["final_candidates"] = ["-", "-", "-", ",".join(final_passers) if final_passers else "(none)"]
    funnel.to_csv(RES / "A6_filter_funnel_summary.csv", index=False)
    print()
    print("--- Funnel summary ---")
    print(funnel.to_string(index=False))

    # ---- Funnel diagram (all three stages, including the RSS stage) ----
    print()
    print("Generating funnel PDF...")
    fig, ax = plt.subplots(figsize=(8, 6))
    stages = funnel["stage"].tolist()
    labels = funnel["label"].tolist()
    ns = funnel["n"].tolist()
    y_positions = np.arange(len(stages))[::-1]
    max_n = max(ns)
    bar_widths = [n / max_n * 6 for n in ns]
    colors = ["#999999", "#4C72B0", "#55A868", "#C44E52"]
    for y, w, n, lbl, c in zip(y_positions, bar_widths, ns, labels, colors):
        ax.barh(y, w, height=0.6, color=c, edgecolor="black", linewidth=0.6)
        ax.text(w + 0.1, y, f"n = {n}", va="center", fontsize=11, fontweight="bold")
        ax.text(0, y - 0.42, lbl, va="top", fontsize=8.5, color="#333")
    final_label = ",".join(final_passers) if final_passers else "(none)"
    ax.text(0, -1.2, f"Final: {final_label}", fontsize=11, fontweight="bold",
            color="#C44E52", va="top")
    ax.set_yticks(y_positions)
    ax.set_yticklabels(["All regulons", "Stage (i)", "Stage (ii)", "Stage (iii)"], fontsize=10)
    ax.set_xticks([])
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.set_xlim(0, 8)
    ax.set_ylim(-1.5, 3.5)
    ax.set_title("Fig 2A — TCF4 selection filter (Vascular EC)",
                 fontsize=12, fontweight="bold")
    out = FIG_DIR / "Fig2A_v3_filter_funnel.pdf"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {out}")
    print()
    print("[OK] A6 complete.")


if __name__ == "__main__":
    main()
