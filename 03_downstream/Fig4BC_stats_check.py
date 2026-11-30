#!/usr/bin/env python
"""
Fig4BC_stats_check.py — computes, in Python (SciPy), the immunofluorescence statistics reported
for Figure 4B (mouse) and Figure 4C (human), and compares them with the reported values at the
reported precision (Results 3.4; Expanded Methods S2.11, Test assignments); an AssertionError is
raised if any differs. Does not draw figures.

  Figure 4B (mouse; per-mouse means; Sham, PAB 1W, 2W, 4W):
    one-way ANOVA (F, P), eta squared (SS_between / SS_total), Brown–Forsythe test of equal
    variances (scipy.stats.levene, center='median'), Welch's ANOVA (sensitivity check, S2.11),
    Dunnett's test versus Sham (scipy.stats.dunnett) and the group means.
  Figure 4C (human; per-patient means; Reduced vs Preserved):
    ratio of the group means, two-sided Mann–Whitney U test, and Welch's t-test (the parametric
    sensitivity check of S2.11; its value is not reported in the manuscript).

  SciPy has no Welch's ANOVA, so F and its degrees of freedom are computed with Welch's (1951)
  formula (the same as R's oneway.test(var.equal = FALSE)) and P with scipy.stats.f.

  Input : IF/20260106_human_TCF4_ERG/mouse_data.csv (Group 'PAB' is read as 'PAB4W')
          IF/20260106_human_TCF4_ERG/Human_5views.csv (5 fields per patient)
  Output: reconstruction/results_env_check/Fig4BC_stats_check_scipy.txt

Run: /path/to/home/miniforge3/envs/scrna-main-2026Feb/bin/python Fig4BC_stats_check.py
"""
import os

import numpy as np
import pandas as pd
import scipy
from scipy import stats

ROOT = '/path/to/RVFailure_scRNA_TCF4'
IF_DIR = os.path.join(ROOT, 'IF', '20260106_human_TCF4_ERG')
OUT = os.path.join(ROOT, 'reconstruction', 'results_env_check', 'Fig4BC_stats_check_scipy.txt')

# Values reported in the manuscript for Figure 4B and 4C (Results 3.4; Expanded Methods S2.11)
REPORTED = dict(F=9.57, df=(3, 12), P_anova=0.0017, eta2=0.71, W=1.85, P_bf=0.192,
                dunnett={'PAB1W': 0.016, 'PAB2W': '<0.001', 'PAB4W': 0.285},   # 2W is reported as P < 0.001
                means={'Sham': 27.4, 'PAB1W': 67.0, 'PAB2W': 82.3, 'PAB4W': 44.5},
                fold=1.88, P_mw=0.057,
                welch_F=110.1, welch_df2=6.3)                                       # S2.11 (P reported as < 0.001)


def welch_anova(groups):
    """Welch's unequal-variance one-way ANOVA (Welch 1951); same formula as R's oneway.test(var.equal = FALSE)."""
    k = len(groups)
    n = np.array([len(x) for x in groups], float)
    m = np.array([x.mean() for x in groups])
    w = n / np.array([x.var(ddof=1) for x in groups])
    mw = (w * m).sum() / w.sum()
    lam = (((1 - w / w.sum()) ** 2) / (n - 1)).sum()
    F = ((w * (m - mw) ** 2).sum() / (k - 1)) / (1 + 2 * (k - 2) / (k ** 2 - 1) * lam)
    df2 = (k ** 2 - 1) / (3 * lam)
    return F, (k - 1, df2), stats.f.sf(F, k - 1, df2)


def main():
    L = ['Figure 4B and 4C statistics recomputed with SciPy (%s; SciPy %s, pandas %s)'
         % (pd.Timestamp.now().strftime('%Y-%m-%d %H:%M'), scipy.__version__, pd.__version__), '']
    # ── 4B (mouse)
    df = pd.read_csv(os.path.join(IF_DIR, 'mouse_data.csv'), encoding='utf-8-sig')
    df['Group'] = df['Group'].replace({'PAB': 'PAB4W'})
    sm = df.groupby(['Sample', 'Group'])['TriplePositive'].mean().reset_index()
    order = ['Sham', 'PAB1W', 'PAB2W', 'PAB4W']
    g = [sm.loc[sm['Group'] == k, 'TriplePositive'].to_numpy(float) for k in order]
    n = [len(x) for x in g]
    F, P = stats.f_oneway(*g)
    allv = np.concatenate(g)
    ss_b = sum(len(x) * (x.mean() - allv.mean()) ** 2 for x in g)
    ss_t = ((allv - allv.mean()) ** 2).sum()
    eta2 = ss_b / ss_t
    W, Pbf = stats.levene(*g, center='median')            # Brown–Forsythe (Levene's test centred on the median)
    Fw, dfw, Pw_anova = welch_anova(g)                     # S2.11 sensitivity check
    # Dunnett's P comes from quasi-Monte Carlo integration and varies slightly with the seed
    # (2W: 0.00076–0.00113 across seeds; 0.00088 by exact numerical integration), so the seed is fixed
    dn = stats.dunnett(g[1], g[2], g[3], control=g[0], random_state=42)
    dfs = (len(g) - 1, len(allv) - len(g))
    L += ['4B (mouse, per-mouse means, n = %s)' % ', '.join(map(str, n)),
          '  one-way ANOVA: F(%d,%d) = %.2f, P = %.4f (manuscript: F(3,12) = 9.57, P = 0.0017)' % (dfs[0], dfs[1], F, P),
          '  η² = %.3f (manuscript: 0.71)' % eta2,
          '  Brown–Forsythe (levene, center=median): W = %.2f, P = %.3f (manuscript: W = 1.85, P = 0.192)' % (W, Pbf),
          "  Welch's ANOVA: F(%d, %.2f) = %.1f, P = %.2e (manuscript S2.11: F(3, 6.3) = 110.1, P < 0.001)" % (dfw[0], dfw[1], Fw, Pw_anova)]
    for k, p in zip(order[1:], dn.pvalue):
        rep = REPORTED['dunnett'][k]
        L.append('  Dunnett %s vs Sham: P = %.5f (manuscript: %s)' % (k, p, rep if isinstance(rep, str) else '%.3f' % rep))
    for k, x in zip(order, g):
        L.append('  %s: mean %.2f (manuscript: %.1f)' % (k, x.mean(), REPORTED['means'][k]))
    # ── 4C (human)
    dh = pd.read_csv(os.path.join(IF_DIR, 'Human_5views.csv'), encoding='utf-8-sig')
    pm = dh.groupby(['Sample', 'Group'])['TriplePositiveRate'].mean().reset_index()
    pres = pm.loc[pm['Group'] == 'Preserved', 'TriplePositiveRate'].to_numpy(float)
    red = pm.loc[pm['Group'] == 'Reduced', 'TriplePositiveRate'].to_numpy(float)
    fold = red.mean() / pres.mean()
    U, Pmw = stats.mannwhitneyu(red, pres, alternative='two-sided')
    # Expanded Methods S2.11: "Welch's t-test as a parametric sensitivity check" (value not reported in the manuscript)
    tW, Pw = stats.ttest_ind(red, pres, equal_var=False)
    L += ['', '4C (human, per-patient means, n = %d Preserved, %d Reduced)' % (len(pres), len(red)),
          '  Reduced / Preserved = %.2f-fold (manuscript: 1.88)' % fold,
          '  Mann–Whitney U = %.1f, two-sided P = %.4f (manuscript: 0.057)' % (U, Pmw),
          "  Sensitivity check, Welch's t-test: t = %.2f, two-sided P = %.3f (value not reported; S2.11 states only that it was performed)" % (tW, Pw)]
    # ── Comparison with the manuscript (at the reported precision)
    ok = [round(F, 2) == REPORTED['F'], dfs == REPORTED['df'], round(P, 4) == REPORTED['P_anova'],
          round(eta2, 2) == REPORTED['eta2'], round(W, 2) == REPORTED['W'], round(Pbf, 3) == REPORTED['P_bf'],
          round(dn.pvalue[0], 3) == REPORTED['dunnett']['PAB1W'],
          dn.pvalue[1] < 0.001,
          round(dn.pvalue[2], 3) == REPORTED['dunnett']['PAB4W'],
          all(abs(x.mean() - REPORTED['means'][k]) < 0.051 for k, x in zip(order, g)),
          round(fold, 2) == REPORTED['fold'], round(Pmw, 3) == REPORTED['P_mw'],
          round(Fw, 1) == REPORTED['welch_F'] and round(dfw[1], 1) == REPORTED['welch_df2'] and Pw_anova < 0.001]
    L += ['', 'Check: %d / %d items match the manuscript' % (sum(ok), len(ok))]
    txt = '\n'.join(L)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, 'w', encoding='utf-8').write(txt + '\n')
    print(txt)
    assert all(ok), ok


if __name__ == '__main__':
    main()
