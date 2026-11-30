"""
clinical_loader.py — helper module for the PAPI analyses

Imported by P1d_MultiSeed_Vascular_PAPI.py and P1e_SuppTable_S5A_PAPI_readouts.py, which use
get_papi_dict(), PATIENT_ORDER, CONDITION and COLOR. PAPI is the clinical measure of Figure 4D,
Supplemental Table S5A-B and Expanded Methods S2.8.

Provides:
  - load_clinical_table(): reads the de-identified clinical table (not distributed; see the Data
    Availability statement of the article) and maps the Excel patient IDs rRVF1-4 / pRVF1-4 to
    the scRNA-seq IDs R1-R4 / P1-P4.
  - get_metric_dicts() / get_papi_dict(): per-patient values of the metrics in METRIC_SPEC.
    Only PAPI is used in the manuscript; TPG, DPG, PAC, RC time, RVSWI/mPAP and Ea are not
    reported in the manuscript.
  - PATIENT_ORDER, CONDITION (Reduced / Preserved) and COLOR.
  - compute_tcf4_scores_per_patient(): per-patient TCF4 readouts in the Capillary EC subset
    (AUCell from pySCENIC_3rd, CausalCore module score, TCF4 expression). Not used in the
    manuscript; the manuscript's per-patient readouts use the Vascular EC pool (P1d, P1e).

Required input: data/patient_integrated_table_FINAL.xlsx under the project root.
  Sheet "患者情報統合テーブル" ("integrated patient information table"), two header rows
  (group, column). Columns read, as (group, column):
    ("Basic", "Patient ID")  values rRVF1-rRVF4 and pRVF1-pRVF4; rows with "excluded" are dropped
    ("Effective Pre-HTx RHC + Derived Coupling Metrics (auto)", <column>), <column> one of:
      "Eff. PAPI"
      "TPG (mPAP-PCWP)"
      "DPG (dPAP-PCWP)"
      "PAC (mL/mmHg)"
      "RC time (PVR×PAC, s)"
      "RVSWI / mPAP (coupling)"
      "Eff. sPAP" and "SV (mL) = CO×1000/HR"  (Ea = sPAP / SV is computed from these two)
  get_papi_dict() goes through get_metric_dicts(), which reads every metric above, so all of
  these columns must be present even when only PAPI is used.

Run: imported as a module; `python 03_downstream/clinical_loader.py` prints the parsed metrics.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

# ── Paths ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path("/path/to/RVFailure_scRNA_TCF4")
EXCEL_PATH = PROJECT_ROOT / "data" / "patient_integrated_table_FINAL.xlsx"
# The next three paths are used only by compute_tcf4_scores_per_patient() (Capillary EC subset;
# not used in the manuscript).
AUC_PATH = PROJECT_ROOT / "reconstruction" / "pySCENIC_3rd" / "results_scenic_human" / "auc_matrix.csv"
H5AD_CAP_PATH = PROJECT_ROOT / "reconstruction" / "h5ad" / "04_vascularEC" / "human_RVF_CapillaryEC_for_scenic.h5ad"
CAUSALCORE_GENE_LIST = PROJECT_ROOT / "bulk_RNAseq" / "results_bulk_RNAseq" / "gene_modules" / "CausalCore_KD142_positive.txt"

# ── Palettes / constants ───────────────────────────────────────────────
PATIENT_ORDER = ["R1", "R2", "R3", "R4", "P1", "P2", "P3", "P4"]
CONDITION: Dict[str, str] = {pid: ("Reduced" if pid.startswith("R") else "Preserved") for pid in PATIENT_ORDER}
COLOR: Dict[str, str] = {"Reduced": "#D62728", "Preserved": "#1F77B4"}

# Metric registry: key -> (display label, unit, Excel column under EFF_GROUP).
# Only "papi" is used in the manuscript. "_computed_ea" is not an Excel column: Ea is computed
# in load_clinical_table() from sPAP and SV.
EFF_GROUP = "Effective Pre-HTx RHC + Derived Coupling Metrics (auto)"
METRIC_SPEC: Dict[str, Tuple[str, str, str]] = {
    # key:           (display_label,                     unit,            excel_column_name)
    "papi":          ("PAPI",                            "-",             "Eff. PAPI"),
    "tpg":           ("TPG (mPAP-PCWP)",                 "mmHg",          "TPG (mPAP-PCWP)"),
    "dpg":           ("DPG (dPAP-PCWP)",                 "mmHg",          "DPG (dPAP-PCWP)"),
    "pac":           ("PAC",                             "mL/mmHg",       "PAC (mL/mmHg)"),
    "rc_time":       ("RC time (PVR×PAC)",               "s",             "RC time (PVR×PAC, s)"),
    "rvswi_over_mpap": ("RVSWI/mPAP (RV-PA coupling)",   "-",             "RVSWI / mPAP (coupling)"),
    "ea":            ("Ea (sPAP/SV)",                    "mmHg/mL",       "_computed_ea"),
}
# Order of the seven metrics (PAPI first)
METRIC_ORDER = ["papi", "tpg", "dpg", "pac", "rc_time", "rvswi_over_mpap", "ea"]


def _excel_id_to_short(excel_id: str) -> str:
    """rRVF3 -> R3, pRVF2 -> P2. Pass through anything else (e.g., 'excluded')."""
    if excel_id.startswith("rRVF"):
        return "R" + excel_id[4:]
    if excel_id.startswith("pRVF"):
        return "P" + excel_id[4:]
    return excel_id


def load_clinical_table() -> pd.DataFrame:
    """
    Load the patient_integrated_table_FINAL.xlsx main sheet and flatten the MultiIndex header.

    Returns
    -------
    pd.DataFrame indexed by short patient_id (R1..R4, P1..P4), 8 rows, with all clinical columns
    flattened as 'Group | Subcol' strings except the six hemodynamic metrics, which are renamed
    to the short keys defined in METRIC_SPEC. Ea (sPAP / SV) is added as the column 'ea'.
    """
    df_raw = pd.read_excel(EXCEL_PATH, sheet_name="患者情報統合テーブル", header=[0, 1])

    # Drop 'excluded' row(s)
    pid_col = ("Basic", "Patient ID")
    keep_mask = df_raw[pid_col].astype(str) != "excluded"
    df_raw = df_raw.loc[keep_mask].copy()

    # Short patient id as index
    df_raw["__short_id"] = df_raw[pid_col].apply(_excel_id_to_short)
    df_raw = df_raw.set_index("__short_id")
    df_raw.index.name = "patient_id"

    # Reorder rows
    df_raw = df_raw.reindex(PATIENT_ORDER)

    # Flatten MultiIndex columns to "Group | Subcol" strings, with renames for the six metrics
    rename_eff: Dict[str, str] = {spec[2]: key for key, spec in METRIC_SPEC.items()}
    flat_cols = []
    for top, sub in df_raw.columns:
        if top == EFF_GROUP and sub in rename_eff:
            flat_cols.append(rename_eff[sub])
        else:
            flat_cols.append(f"{top} | {sub}")
    df = df_raw.copy()
    df.columns = flat_cols

    # Coerce metric columns to float (they may carry object dtype from Excel)
    for key in METRIC_SPEC:
        if key in df.columns:
            df[key] = pd.to_numeric(df[key], errors="coerce")

    # Compute Ea = sPAP / SV (pulmonary arterial elastance, Muslem 2019 Circ HF)
    # Not pre-computed in Excel; derived from Effective Pre-HTx sPAP and SV (auto).
    spap_col = f"{EFF_GROUP} | Eff. sPAP"
    sv_col = f"{EFF_GROUP} | SV (mL) = CO×1000/HR"
    if spap_col in df.columns and sv_col in df.columns:
        df["ea"] = (
            pd.to_numeric(df[spap_col], errors="coerce")
            / pd.to_numeric(df[sv_col], errors="coerce")
        )

    return df


def get_metric_dicts() -> Dict[str, Dict[str, float]]:
    """
    Return {metric_key: {patient_id: value}} for the seven metrics in METRIC_ORDER
    (six read from the table, plus Ea).

    Example
    -------
    >>> d = get_metric_dicts()
    >>> d['papi']['R1']
    2.0
    """
    df = load_clinical_table()
    out: Dict[str, Dict[str, float]] = {}
    for key in METRIC_ORDER:
        col = df[key]
        out[key] = {pid: float(col.loc[pid]) for pid in PATIENT_ORDER if pid in col.index}
    return out


def get_papi_dict() -> Dict[str, float]:
    """PAPI per patient ({patient_id: PAPI}), the clinical measure used in the manuscript."""
    return get_metric_dicts()["papi"]


def get_metric_label(key: str, with_unit: bool = True) -> str:
    """e.g. get_metric_label('tpg') -> 'TPG (mPAP-PCWP) [mmHg]'."""
    label, unit, _ = METRIC_SPEC[key]
    if with_unit and unit and unit != "-":
        return f"{label} [{unit}]"
    return label


# ── TCF4 per-patient aggregation, Capillary EC subset (not used in the manuscript) ──
def _load_aucell_capillary(adata) -> pd.DataFrame:
    """Load AUCell matrix, filter to cells in adata.obs_names, attach patient_id."""
    auc = pd.read_csv(AUC_PATH, index_col=0)
    cap_cells = set(adata.obs_names)
    auc = auc.loc[auc.index.isin(cap_cells)].copy()
    auc["patient_id"] = auc.index.str.extract(r"hRVF_(P\d|R\d)")[0].values
    return auc


def compute_tcf4_scores_per_patient(adata) -> pd.DataFrame:
    """
    Not used in the manuscript (the manuscript's per-patient readouts use the Vascular EC pool;
    P1d_MultiSeed_Vascular_PAPI.py, P1e_SuppTable_S5A_PAPI_readouts.py).

    Compute three TCF4-axis summary statistics per patient (Capillary EC subset):
      - tcf4_aucell_median / tcf4_aucell_mean / tcf4_pct_activated (AUCell, Q75 threshold)
      - causalcore_score_mean / causalcore_score_median (sc.tl.score_genes, TCF4 self-excluded)
      - tcf4_expr_mean / tcf4_expr_median (single-gene log-normalized X)

    Parameters
    ----------
    adata : AnnData
        Already loaded human_RVF_CapillaryEC_for_scenic.h5ad. Modified in place
        (adata.obs['score_CausalCore'] is added).

    Returns
    -------
    pd.DataFrame indexed by patient_id (R1..P4) with one row per patient and the columns above.
    """
    import scanpy as sc

    # 1) AUCell (TCF4(+))
    auc_cap = _load_aucell_capillary(adata)
    tcf4_col = "TCF4(+)"
    if tcf4_col not in auc_cap.columns:
        raise KeyError(f"{tcf4_col} not in AUCell matrix columns")
    q75 = auc_cap[tcf4_col].quantile(0.75)

    # 2) CausalCore module score
    causal_all = [g.strip() for g in CAUSALCORE_GENE_LIST.read_text().strip().splitlines()]
    causal = [g for g in causal_all if g and g != "TCF4"]
    found = [g for g in causal if g in adata.var_names]
    if "score_CausalCore" not in adata.obs.columns:
        sc.tl.score_genes(adata, found, score_name="score_CausalCore", random_state=42)

    # 3) TCF4 single-gene expression (log-normalized X)
    if "TCF4" in adata.var_names:
        tcf4_idx = list(adata.var_names).index("TCF4")
        X = adata.X
        # Convert to dense 1-D vector
        tcf4_vec = np.asarray(X[:, tcf4_idx].todense()).flatten() if hasattr(X, "todense") else np.asarray(X[:, tcf4_idx]).flatten()
    else:
        tcf4_vec = np.full(adata.n_obs, np.nan)

    adata.obs["_tcf4_expr"] = tcf4_vec

    rows = []
    for pid in PATIENT_ORDER:
        mask_auc = auc_cap["patient_id"] == pid
        auc_scores = auc_cap.loc[mask_auc, tcf4_col]
        mask_ad = adata.obs["patient_id"] == pid
        causal_scores = adata.obs.loc[mask_ad, "score_CausalCore"]
        tcf4_scores = adata.obs.loc[mask_ad, "_tcf4_expr"]
        rows.append({
            "patient_id": pid,
            "condition": CONDITION[pid],
            "n_cells_aucell": int(mask_auc.sum()),
            "n_cells_h5ad": int(mask_ad.sum()),
            "tcf4_aucell_median": float(auc_scores.median()) if len(auc_scores) else np.nan,
            "tcf4_aucell_mean": float(auc_scores.mean()) if len(auc_scores) else np.nan,
            "tcf4_pct_activated": float((auc_scores > q75).mean() * 100.0) if len(auc_scores) else np.nan,
            "causalcore_score_mean": float(causal_scores.mean()) if len(causal_scores) else np.nan,
            "causalcore_score_median": float(causal_scores.median()) if len(causal_scores) else np.nan,
            "tcf4_expr_mean": float(tcf4_scores.mean()) if len(tcf4_scores) else np.nan,
            "tcf4_expr_median": float(tcf4_scores.median()) if len(tcf4_scores) else np.nan,
        })
    return pd.DataFrame(rows).set_index("patient_id")


if __name__ == "__main__":
    df = load_clinical_table()
    print("Clinical table shape:", df.shape)
    print()
    print("Metrics (per patient):")
    print(df[METRIC_ORDER].to_string())
    print()
    dicts = get_metric_dicts()
    for k, d in dicts.items():
        print(f"  {k}: {d}")
