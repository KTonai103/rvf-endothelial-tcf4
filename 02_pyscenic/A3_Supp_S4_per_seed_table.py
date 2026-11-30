#!/usr/bin/env python3
"""
A3 — Per-seed table of the five-seed Vascular EC pySCENIC runs
(Supplemental Table S3B; Expanded Methods S2.4).

Collects the 15 seed_summary.csv files (3 cohorts x 5 seeds) written by
pyscenic_common_multiseed.py into one table.

Inputs:
  reconstruction/pySCENIC_2026May2nd20260514/results_scenic_{cohort}_vascular_seed{0..4}/seed_summary.csv

Outputs (the file names and the Markdown title keep the table number used during the
analysis, S4; the table is Supplemental Table S3B of the manuscript):
  manuscript/supplementary/Supp_Table_S4_per_seed_v2.csv
  manuscript/supplementary/Supp_Table_S4_per_seed_v2.md   (the same table in Markdown)

The seed_summary.csv columns differ between cohorts depending on whether the
TCF4/Tcf4 regulon was retained:
  Always: seed, tcf4_found, n_regulons, tcf4_targets, pre_pruning_tcf4_edges
  When tcf4_found=True: <TF>(+)_disease_mean, <TF>(+)_control_mean, <TF>(+)_cohen_d, <TF>(+)_mannwhitney_P
The TF capitalization differs by cohort (TCF4 vs Tcf4).

tcf4_targets is the size of the regulon as built, which counts the TF itself when it is
one of its own targets; Supplemental Table S3B gives the target counts with the TF
excluded. Not reported in the manuscript: the pre_pruning_tcf4_edges and mannwhitney_P
columns and the per-cohort median target count in the Markdown summary.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np

BASE = Path("/path/to/RVFailure_scRNA_TCF4")
SCENIC = BASE / "reconstruction" / "pySCENIC_2026May2nd20260514"
SUPP = BASE / "manuscript" / "supplementary"
SUPP.mkdir(parents=True, exist_ok=True)

COHORTS = [
    ("human", "TCF4"),
    ("PAB",   "Tcf4"),
    ("TAC",   "Tcf4"),
]

# Vascular EC pool sizes (cells in the pySCENIC input h5ad; Supplemental Table S3A)
N_CELLS = {"human": 7220, "PAB": 11446, "TAC": 10776}


def load_one(cohort: str, tf: str, seed: int) -> dict:
    """Load one seed's summary; normalize the TF-specific column names."""
    p = SCENIC / f"results_scenic_{cohort}_vascular_seed{seed}" / "seed_summary.csv"
    df = pd.read_csv(p)
    if len(df) != 1:
        raise RuntimeError(f"unexpected n_rows in {p}: {len(df)}")
    rec = df.iloc[0].to_dict()
    rec["cohort"] = cohort
    rec["seed"] = int(rec["seed"])
    rec["n_cells"] = N_CELLS[cohort]

    # Normalize disease/control means and d under TF-agnostic names
    for stat in ("disease_mean", "control_mean", "cohen_d", "mannwhitney_P"):
        src = f"{tf}(+)_{stat}"
        rec[stat] = float(rec[src]) if src in rec and pd.notna(rec.get(src, np.nan)) else np.nan
        if src in rec:
            del rec[src]
    rec["tcf4_found"] = bool(rec["tcf4_found"])
    rec["n_regulons"] = int(rec["n_regulons"])
    rec["tcf4_targets"] = int(rec["tcf4_targets"])
    rec["pre_pruning_tcf4_edges"] = int(rec["pre_pruning_tcf4_edges"])
    return rec


def main() -> None:
    rows = []
    for cohort, tf in COHORTS:
        for seed in range(5):
            rows.append(load_one(cohort, tf, seed))
    df = pd.DataFrame(rows)

    # Compute median targets across detection seeds, per cohort (for QC summary at bottom)
    qc = (df.assign(_t=lambda d: np.where(d.tcf4_found, d.tcf4_targets, np.nan))
            .groupby("cohort")["_t"]
            .agg(detected_seeds=lambda s: int(s.notna().sum()),
                 median_tgt=lambda s: float(s.median()) if s.notna().any() else np.nan,
                 min_tgt=lambda s: float(s.min()) if s.notna().any() else np.nan,
                 max_tgt=lambda s: float(s.max()) if s.notna().any() else np.nan)
            .reindex([c for c, _ in COHORTS]))

    # Reorder columns and rename for output
    out_cols = ["cohort", "seed", "n_cells", "tcf4_found", "n_regulons",
                "tcf4_targets", "pre_pruning_tcf4_edges",
                "disease_mean", "control_mean", "cohen_d", "mannwhitney_P"]
    out = df[out_cols].copy()
    # Sort by cohort (in COHORT order), then by seed
    cohort_order = {c: i for i, (c, _) in enumerate(COHORTS)}
    out["_o"] = out["cohort"].map(cohort_order)
    out = out.sort_values(["_o", "seed"]).drop(columns="_o").reset_index(drop=True)

    out.to_csv(SUPP / "Supp_Table_S4_per_seed_v2.csv", index=False)

    # Build Markdown
    def fmt_d(v):
        return "-" if pd.isna(v) else f"{v:+.3f}"
    def fmt_p(v):
        if pd.isna(v):
            return "-"
        if v < 1e-3:
            return f"{v:.1e}"
        return f"{v:.4f}"
    def fmt_mean(v):
        return "-" if pd.isna(v) else f"{v:.4f}"
    def fmt_b(v):
        return "True" if v else "False"

    md_lines = []
    md_lines.append("# Supplementary Table S4 v2 — Per-seed Vascular EC pySCENIC Summary")
    md_lines.append("")
    md_lines.append("All 15 GRNBoost2 inference seeds (3 cohorts × 5 seeds; Vascular EC pool, May2nd run).")
    md_lines.append("Cohen's d is computed as (disease mean AUCell − control mean AUCell) / pooled SD,")
    md_lines.append("where disease = Reduced-EF (human) / PAB (mouse PAB) / TAC (mouse TAC) and")
    md_lines.append("control = Preserved-EF / Sham respectively.")
    md_lines.append("Mann–Whitney P is two-sided, computed cell-wise on the AUCell distribution.")
    md_lines.append("A '-' entry means the regulon was not retained in that seed and therefore no AUCell exists.")
    md_lines.append("")
    md_lines.append("| Cohort | Seed | n cells | TCF4 found | n regulons | TCF4 targets | Pre-pruning edges | Disease mean | Control mean | Cohen's d | MWU P |")
    md_lines.append("|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in out.iterrows():
        md_lines.append(
            f"| {r['cohort']} | {int(r['seed'])} | {int(r['n_cells']):,} | {fmt_b(r['tcf4_found'])} | "
            f"{int(r['n_regulons'])} | {int(r['tcf4_targets'])} | {int(r['pre_pruning_tcf4_edges']):,} | "
            f"{fmt_mean(r['disease_mean'])} | {fmt_mean(r['control_mean'])} | {fmt_d(r['cohen_d'])} | {fmt_p(r['mannwhitney_P'])} |"
        )
    md_lines.append("")
    md_lines.append("## Per-cohort reproducibility")
    md_lines.append("")
    md_lines.append("| Cohort | Detection seeds | TCF4 targets median (min–max) |")
    md_lines.append("|---|---:|---:|")
    for cohort, qcr in qc.iterrows():
        det = int(qcr["detected_seeds"])
        if det == 0:
            md_lines.append(f"| {cohort} | 0/5 | — |")
        else:
            md_lines.append(f"| {cohort} | {det}/5 | {qcr['median_tgt']:.0f} ({int(qcr['min_tgt'])}–{int(qcr['max_tgt'])}) |")
    md_lines.append("")
    md_lines.append("## Notes")
    md_lines.append("")
    md_lines.append("- **Pre-pruning edges** is the number of GRNBoost2 candidate TF→target edges before RcisTarget motif pruning.")
    md_lines.append("- A seed with **TCF4 found = False** failed motif pruning (no cisTarget-supported targets ≥ min_genes_per_module) and therefore has no AUCell column for that TF.")
    md_lines.append("- The Human cohort uses gene symbol **TCF4**; the mouse cohorts (PAB/TAC) use **Tcf4**.")
    md_lines.append("- All disease/control means are AUCell values (range 0–1); negative Cohen's d indicates disease<control.")
    (SUPP / "Supp_Table_S4_per_seed_v2.md").write_text("\n".join(md_lines))

    print("Wrote:")
    print(f"  {SUPP / 'Supp_Table_S4_per_seed_v2.csv'}")
    print(f"  {SUPP / 'Supp_Table_S4_per_seed_v2.md'}")
    print()
    print("--- Aggregated 15-row table ---")
    print(out.to_string(index=False))
    print()
    print("--- Per-cohort detection summary ---")
    print(qc.to_string())


if __name__ == "__main__":
    main()
