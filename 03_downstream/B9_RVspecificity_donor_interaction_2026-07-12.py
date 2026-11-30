#!/usr/bin/env python
"""
B9_RVspecificity_donor_interaction_2026-07-12.py

Post hoc RV-specificity analyses of the consensus TCF4(+) / Tcf4(+) regulon activity (AUCell)
in Vascular ECs (Expanded Methods S2.4). The sections are labelled STAT-03 and STAT-04; the
labels appear in the output keys and the output file name.

STAT-03  Disease x chamber interaction (Figure 2F; Results 3.2; S2.4).
         Linear mixed model auc ~ disease * chamber + (1 | sample), REML (statsmodels MixedLM),
         on the per-cell consensus AUCell of the PAB (RV) and TAC (LV) Vascular ECs. The
         interaction and its 95% CI are also divided by the SD of AUCell over all PAB and TAC
         cells. Also writes the cell-level Cohen's d (disease vs Sham) of each model, drawn as
         circles in Figure 2F.
         TAC equivalence test (SESOI |d| = 0.2): additional check, not reported in the manuscript.
STAT-04  Donor- or sample-level effect size.
         Human: Hedges' g and two-sided Mann-Whitney U on the per-patient mean consensus AUCell
         (4 Reduced vs 4 Preserved). The donor-level Hedges' g with its BCa CI reported in
         Expanded Methods S2.11 is computed in make_Fig2CE_consensus_Human.py.
         Mouse: per-sample means of each disease sample and of the single Sham sample per model
         (descriptive; Hedges' g is undefined with one control sample; not reported in the
         manuscript).
The leave-one-donor-out π₁ (STAT-07) is in B9b_pi1_donor_jackknife_2026-07-12.py.

Inputs:
  human: results_phase1_papi/P1d_MultiSeed_Vascular_patient_summary.csv
         (per-patient consensus AUCell, written by P1d_MultiSeed_Vascular_PAPI.py)
  mouse: pySCENIC_2026May2nd20260514/results_scenic_{PAB,TAC}_vascular_seed*/auc_matrix.csv
         (five-seed run; consensus = per-cell mean over the seeds that recovered the Tcf4(+)
         regulon: PAB seeds 2 and 3, TAC seeds 0-3; Supplemental Table S3B)

Outputs (results_K6_rvspecificity_2026-07-12/):
  B9_STAT03_04_results.json  (Figure 2F is drawn from STAT03_interaction by a plotting script
                              that is not included)
  mouse_consensus_percell.csv  (per-cell consensus AUCell with sample, chamber and disease)

Run (environment scrna-main-2026Feb):
  python 03_downstream/B9_RVspecificity_donor_interaction_2026-07-12.py
"""
import os, json, warnings
import numpy as np, pandas as pd
from scipy import stats
warnings.filterwarnings('ignore')

BASE = '/path/to/RVFailure_scRNA_TCF4/reconstruction'
OUT = os.path.join(BASE, 'results_K6_rvspecificity_2026-07-12')
os.makedirs(OUT, exist_ok=True)
SCENIC = os.path.join(BASE, 'pySCENIC_2026May2nd20260514')
MOUSE_SEEDS = {'PAB': [2, 3], 'TAC': [0, 1, 2, 3]}   # Tcf4(+)-retaining seeds
results = {}


def hedges_g(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    d = (a.mean() - b.mean()) / sp
    J = 1 - 3 / (4 * (na + nb) - 9)
    return d * J, d, sp


def cohens_d_pooled(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return (a.mean() - b.mean()) / sp, sp


# ════════════════════════════════════════════════════════════════════════════
# 0. Per-cell consensus AUCell of mouse Vascular ECs (mean over the seeds in MOUSE_SEEDS)
# ════════════════════════════════════════════════════════════════════════════
def load_mouse_consensus():
    frames = []
    for model, seeds in MOUSE_SEEDS.items():
        cols = {}
        for s in seeds:
            p = os.path.join(SCENIC, f'results_scenic_{model}_vascular_seed{s}', 'auc_matrix.csv')
            df = pd.read_csv(p, index_col=0)
            tcol = 'Tcf4(+)' if 'Tcf4(+)' in df.columns else 'TCF4(+)'
            cols[f'seed{s}'] = df[tcol]
        cc = pd.DataFrame(cols)
        cc['auc'] = cc.mean(axis=1)
        cc['sample'] = pd.Series(cc.index).str.extract(r'^([A-Z]+_[A-Za-z0-9]+)_')[0].values
        cc['chamber'] = 'RV' if model == 'PAB' else 'LV'
        cc['disease'] = (~cc['sample'].str.contains('Sham')).astype(int)
        frames.append(cc[['auc', 'sample', 'chamber', 'disease']])
    d = pd.concat(frames, ignore_index=True)
    return d


mdf = load_mouse_consensus()
print('mouse consensus cells:', mdf.shape[0])
print(mdf.groupby(['chamber', 'sample'])['auc'].agg(['count', 'mean']).round(4))

# ════════════════════════════════════════════════════════════════════════════
# STAT-04  donor- / sample-level effect size
# ════════════════════════════════════════════════════════════════════════════
print('\n' + '=' * 70 + '\nSTAT-04  donor/sample-level effect size\n' + '=' * 70)
stat04 = {}

# Human (4 Reduced vs 4 Preserved): per-patient mean consensus AUCell
hp = pd.read_csv(os.path.join(BASE, 'results_phase1_papi', 'P1d_MultiSeed_Vascular_patient_summary.csv'))
R = hp[hp.condition == 'Reduced']['tcf4_consensus_mean'].values
P = hp[hp.condition == 'Preserved']['tcf4_consensus_mean'].values
g, d, sp = hedges_g(R, P)
u, pu = stats.mannwhitneyu(R, P, alternative='two-sided')
stat04['human'] = {'n_disease': len(R), 'n_control': len(P), 'mean_disease': float(R.mean()),
                   'mean_control': float(P.mean()), 'hedges_g': float(g), 'cohens_d': float(d),
                   'mannwhitney_p': float(pu), 'note': 'donor-level; cell-pool d was ~+0.46'}
print(f"Human  Reduced vs Preserved (4v4): g={g:+.3f} d={d:+.3f} MWU p={pu:.3f} "
      f"(means {R.mean():.4f} vs {P.mean():.4f})")

# Mouse: per-sample means (control = single Sham sample, so g is undefined; descriptive;
# not reported in the manuscript)
for chamber in ['RV', 'LV']:
    sub = mdf[mdf.chamber == chamber]
    persamp = sub.groupby('sample')['auc'].mean()
    dis = persamp[[s for s in persamp.index if 'Sham' not in s]].values
    sham = persamp[[s for s in persamp.index if 'Sham' in s]].values
    model = 'PAB' if chamber == 'RV' else 'TAC'
    stat04[model.lower()] = {
        'n_disease_samples': int(len(dis)), 'n_control_samples': int(len(sham)),
        'disease_sample_means': [round(float(x), 4) for x in dis],
        'sham_sample_mean': round(float(sham[0]), 4) if len(sham) else None,
        'mean_disease': float(dis.mean()), 'mean_sham': float(sham.mean()) if len(sham) else None,
        'delta_mean': float(dis.mean() - sham.mean()) if len(sham) else None,
        'degenerate': True,
        'note': 'control = single Sham sample (n=1); donor-level Hedges g undefined. '
                'Report per-sample means + direction only.'}
    print(f"{model:4s} disease samples {np.round(dis,4)} vs Sham {np.round(sham,4)} "
          f"→ Δmean={dis.mean()-sham.mean():+.4f} (n_sham=1, g undefined)")
results['STAT04_donor_level'] = stat04

# ════════════════════════════════════════════════════════════════════════════
# STAT-03  disease × chamber interaction (mixed model + 95% CI; Figure 2F) + TAC equivalence
# ════════════════════════════════════════════════════════════════════════════
print('\n' + '=' * 70 + '\nSTAT-03  disease × chamber interaction + TAC equivalence\n' + '=' * 70)
import statsmodels.formula.api as smf

# Cell-level Cohen's d per chamber (disease vs Sham; descriptive; circles in Figure 2F)
d_by = {}
for chamber, model in [('RV', 'PAB'), ('LV', 'TAC')]:
    sub = mdf[mdf.chamber == chamber]
    dd, sp2 = cohens_d_pooled(sub[sub.disease == 1]['auc'], sub[sub.disease == 0]['auc'])
    d_by[model] = float(dd)
    print(f"cell-level Cohen's d {model} (disease vs sham) = {dd:+.3f}")
pooled_sd = mdf['auc'].std(ddof=1)   # SD of AUCell over all PAB and TAC cells

# Mixed model: auc ~ disease * chamber + (1 | sample), REML
mdf['chamber_c'] = (mdf.chamber == 'RV').astype(int)   # RV=1, LV=0
mm = smf.mixedlm('auc ~ disease * chamber_c', mdf, groups=mdf['sample']).fit(reml=True)
inter = 'disease:chamber_c'
coef = mm.params[inter]
ci = mm.conf_int().loc[inter].values
se = mm.bse[inter]
p_int = mm.pvalues[inter]
stat03 = {
    'cell_level_cohens_d': d_by,
    'pooled_sd_auc': float(pooled_sd),
    'interaction_coef_aucell_units': float(coef),
    'interaction_95CI': [float(ci[0]), float(ci[1])],
    'interaction_se': float(se), 'interaction_p': float(p_int),
    'interaction_standardized_d': float(coef / pooled_sd),
    'interaction_standardized_95CI': [float(ci[0] / pooled_sd), float(ci[1] / pooled_sd)],
    'model': 'auc ~ disease * chamber + (1|sample), REML; RV=PAB, LV=TAC',
    'interpretation': 'interaction = how much larger the disease effect is in RV(PAB) than LV(TAC). '
                      'Positive = RV-specific upregulation. Wide CI expected (few samples, 1 sham/chamber).'}
print(f"\nInteraction (disease×chamber) = {coef:+.4f} AUCell units, 95%CI [{ci[0]:+.4f}, {ci[1]:+.4f}], "
      f"p={p_int:.3f}")
print(f"  standardized ≈ d {coef/pooled_sd:+.3f}, 95%CI [{ci[0]/pooled_sd:+.3f}, {ci[1]/pooled_sd:+.3f}]")

# TAC equivalence test (additional check, not reported in the manuscript): mixed model within LV;
# is the 95% CI of the TAC disease effect (statsmodels default) inside ±0.2 SD (SESOI |d| = 0.2)?
tac = mdf[mdf.chamber == 'LV']
mm_tac = smf.mixedlm('auc ~ disease', tac, groups=tac['sample']).fit(reml=True)
te = mm_tac.params['disease']; tci = mm_tac.conf_int().loc['disease'].values
sesoi = 0.2 * pooled_sd
equiv = (tci[0] > -sesoi) and (tci[1] < sesoi)
stat03['TAC_equivalence'] = {
    'tac_disease_effect_aucell': float(te), 'tac_95CI': [float(tci[0]), float(tci[1])],
    'sesoi_aucell_pm': float(sesoi), 'sesoi_d': 0.2,
    'tac_effect_standardized_d': float(te / pooled_sd),
    'tac_95CI_standardized': [float(tci[0] / pooled_sd), float(tci[1] / pooled_sd)],
    'equivalent_within_0.2SD': bool(equiv),
    'note': 'equivalence by 90%-style CI inclusion in ±0.2 SD SESOI (mixed model, sample RE). '
            'n_sham=1 → CI wide; equivalence may be inconclusive.'}
print(f"TAC disease effect = {te:+.4f} [{tci[0]:+.4f},{tci[1]:+.4f}] AUCell; "
      f"standardized d={te/pooled_sd:+.3f} [{tci[0]/pooled_sd:+.3f},{tci[1]/pooled_sd:+.3f}]; "
      f"equivalent within ±0.2SD: {equiv}")
results['STAT03_interaction'] = stat03

# ════════════════════════════════════════════════════════════════════════════
# Save (STAT-07, the leave-one-donor-out π₁, is run separately in
# B9b_pi1_donor_jackknife_2026-07-12.py)
# ════════════════════════════════════════════════════════════════════════════
with open(os.path.join(OUT, 'B9_STAT03_04_results.json'), 'w') as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
mdf.to_csv(os.path.join(OUT, 'mouse_consensus_percell.csv'), index=False)
print('\nSaved →', os.path.join(OUT, 'B9_STAT03_04_results.json'))
