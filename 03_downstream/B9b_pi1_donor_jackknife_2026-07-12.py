#!/usr/bin/env python
"""
B9b_pi1_donor_jackknife_2026-07-12.py  (STAT-07)

Additional check, not reported in the manuscript.

Leave-one-donor-out (jackknife) of the human per-cell-type Storey's π₁. The 95% CI in
Figure 1F resamples genes with the patients fixed; here one patient at a time is removed.

Input : h5ad/03_annotated/human_RVF_full_annotated.h5ad (layers['counts']; obs cell_type,
        patient_id, condition)
Method: For each cell type, sum counts per patient (patients with fewer than 10 cells of the
        type are dropped; at least 5 patients needed). PyDESeq2 (design ~ condition, Reduced vs
        Preserved; genes with a total count >= 10; at least 2 patients per group), then π₁ of
        the unadjusted p-values (1 − min over λ of π̂₀(λ), as in Nb12_CellType_Screening.py; the
        gene filter differs from Nb12). Run with all 8 patients and with each patient left out
        (8 runs of 7 patients); π₁ is ranked across cell types and the rank of Endothelial
        Cells is recorded.
Output: results_K6_rvspecificity_2026-07-12/B9b_pi1_jackknife.csv / .json

Run (environment scrna-main-2026Feb):
  python 03_downstream/B9b_pi1_donor_jackknife_2026-07-12.py
"""
import os, json, warnings
import numpy as np, pandas as pd, scanpy as sc
warnings.filterwarnings('ignore')

BASE = '/path/to/RVFailure_scRNA_TCF4/reconstruction'
OUT = os.path.join(BASE, 'results_K6_rvspecificity_2026-07-12')
os.makedirs(OUT, exist_ok=True)
EC = 'Endothelial Cells'


def estimate_pi1(pvals, lam=np.arange(0.05, 0.96, 0.05)):
    p = np.asarray(pvals, float); p = p[~np.isnan(p)]
    if len(p) < 20:
        return np.nan
    m = len(p)
    pi0 = np.clip(np.min([np.sum(p > l) / (m * (1 - l)) for l in lam]), 0, 1)
    return 1.0 - pi0


def pseudobulk(adata, cell_type):
    """Per-patient summed counts (patients x genes) and the patient -> condition map."""
    sub = adata[adata.obs['cell_type'] == cell_type]
    counts = sub.layers['counts']
    counts = counts.toarray() if hasattr(counts, 'toarray') else np.asarray(counts)
    pid = sub.obs['patient_id'].values
    cond = sub.obs['condition'].values
    pats = sorted(pd.unique(pid))
    rows, meta = {}, {}
    for p in pats:
        m = pid == p
        if m.sum() < 10:            # drop patients with fewer than 10 cells of this type
            continue
        rows[p] = counts[m].sum(axis=0)
        meta[p] = cond[m][0]
    if len(rows) < 5:
        return None, None
    mat = pd.DataFrame(rows, index=adata.var_names).T
    return mat, pd.Series(meta)


def de_pi1(mat, meta, keep_patients):
    """PyDESeq2 (Reduced vs Preserved) on keep_patients only, then π1 of the unadjusted p-values."""
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats
    pats = [p for p in keep_patients if p in mat.index]
    m = meta.loc[pats]
    if (m == 'Reduced').sum() < 2 or (m == 'Preserved').sum() < 2:
        return np.nan
    cnt = mat.loc[pats]
    cnt = cnt.loc[:, cnt.sum(axis=0) >= 10]           # drop genes with a total count < 10
    if cnt.shape[1] < 100:
        return np.nan
    md = pd.DataFrame({'condition': m.values}, index=pats)
    try:
        dds = DeseqDataSet(counts=cnt.astype(int), metadata=md, design_factors='condition', quiet=True)
        dds.deseq2()
        st = DeseqStats(dds, contrast=['condition', 'Reduced', 'Preserved'], quiet=True)
        st.summary()
        return estimate_pi1(st.results_df['pvalue'].dropna().values)
    except Exception as e:
        return np.nan


print('Loading full annotated human data (3.4GB)...')
adata = sc.read_h5ad(os.path.join(BASE, 'h5ad/03_annotated/human_RVF_full_annotated.h5ad'))
cell_types = [c for c in adata.obs['cell_type'].cat.categories]
patients = sorted(adata.obs['patient_id'].unique())
print(f'{len(cell_types)} cell types, {len(patients)} patients')

# compute the pseudobulk once per cell type
pb = {}
for ct in cell_types:
    mat, meta = pseudobulk(adata, ct)
    if mat is not None:
        pb[ct] = (mat, meta)
print('cell types with usable pseudobulk:', list(pb.keys()))

# all 8 patients ('baseline'), then 8 leave-one-donor-out runs
iterations = [('baseline', patients)] + [(f'drop_{p}', [q for q in patients if q != p]) for p in patients]
records = []
for label, keep in iterations:
    pi1 = {}
    for ct, (mat, meta) in pb.items():
        pi1[ct] = de_pi1(mat, meta, keep)
    ser = pd.Series(pi1).dropna().sort_values(ascending=False)
    ec_rank = int(list(ser.index).index(EC) + 1) if EC in ser.index else None
    ec_pi1 = float(ser.get(EC, np.nan))
    top = ser.index[0] if len(ser) else None
    records.append({'iteration': label, 'ec_rank': ec_rank, 'ec_pi1': ec_pi1,
                    'top_cell_type': top, 'n_celltypes_ranked': int(len(ser)),
                    'ranking': {k: round(float(v), 4) for k, v in ser.items()}})
    print(f"{label:12s}  EC rank={ec_rank}  EC π1={ec_pi1:.3f}  top={top}")

# summary
lodo = [r for r in records if r['iteration'] != 'baseline']
ec_ranks = [r['ec_rank'] for r in lodo if r['ec_rank']]
ec_pi1s = [r['ec_pi1'] for r in lodo if not np.isnan(r['ec_pi1'])]
summary = {
    'baseline_ec_rank': records[0]['ec_rank'], 'baseline_ec_pi1': records[0]['ec_pi1'],
    'lodo_ec_rank_min': int(min(ec_ranks)), 'lodo_ec_rank_max': int(max(ec_ranks)),
    'lodo_ec_rank_all': ec_ranks,
    'lodo_ec_first_fraction': float(np.mean([r == 1 for r in ec_ranks])),
    'lodo_ec_pi1_min': float(min(ec_pi1s)), 'lodo_ec_pi1_max': float(max(ec_pi1s)),
    'interpretation': 'EC-first rank stability across leave-one-donor-out; donor-aware alternative '
                      'to the gene-bootstrap π1 CI (which ignores donor sampling).'}
print('\n=== STAT-07 summary ===')
print(json.dumps(summary, indent=2, ensure_ascii=False))

pd.DataFrame([{k: v for k, v in r.items() if k != 'ranking'} for r in records]).to_csv(
    os.path.join(OUT, 'B9b_pi1_jackknife.csv'), index=False)
with open(os.path.join(OUT, 'B9b_pi1_jackknife.json'), 'w') as f:
    json.dump({'summary': summary, 'iterations': records}, f, indent=2, ensure_ascii=False)
print('\nSaved →', os.path.join(OUT, 'B9b_pi1_jackknife.json'))
