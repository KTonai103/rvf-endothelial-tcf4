#!/usr/bin/env python3
"""
RT-qPCR of Tcf4 in the CD31+ (EC-enriched) and CD31- (non-EC) fractions of the mouse RV free wall,
Sham versus 4-week PAB (Figure 4A; Results 3.4; Methods 2.3 and Expanded Methods S2.9).

- 2^-ddCq method, normalized to 36B4 (Rplp0) in the same sample; ddCq is taken against the mean dCq
  of the Sham samples of the same fraction
- Welch's t-test on the fold-change values, Sham versus PAB, in each fraction
- Each sample is one pool of RV free walls (Expanded Methods S2.9)
- Prints n, mean +/- SD and the t-test per fraction; the plot shows mean +/- SEM and the samples

Input : PCR/20250922/Book2.csv (Cq values; not included in this release), with the columns
          Sample  '<group>-<n>'; groups starting with 'CD31' are the CD31+ fraction, the others CD31-;
                  groups containing 'PAB' are PAB, the others Sham; rows containing 'NTC' are dropped
          Target  'TCF4' or '36B4'
          Cq      quantification cycle (rows without a Cq are dropped)
Output: PCR/20250922/TCF4_qPCR_results.csv (per-sample Cq, dCq, ddCq and fold change) and a plot of
        the result, PCR/20250922/TCF4_qPCR_ShamvsPAB.pdf and .png
Run   : python PCR/PCR_analysis_TCF4.py (set data_dir below first)
"""

import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib as mpl

# ── Style ──
mpl.rcParams.update({
    "font.family": "Arial",
    "font.size": 10,
    "axes.linewidth": 1.2,
    "xtick.major.width": 1.2,
    "ytick.major.width": 1.2,
})

# ── 1. Load data ──
data_dir = "/path/to/RVFailure_scRNA_TCF4/PCR/20250922"
df = pd.read_csv(f"{data_dir}/Book2.csv", na_values="NaN")

# Remove NTC and rows with missing Cq
df = df[~df["Sample"].str.contains("NTC", na=False)]
df = df.dropna(subset=["Cq"])

# ── 2. Reshape: pivot to get TCF4 and 36B4 Cq side by side ──
df_wide = df.pivot_table(index="Sample", columns="Target", values="Cq", aggfunc="first").reset_index()
df_wide.columns.name = None

# Parse group info
df_wide["Group"] = df_wide["Sample"].str.replace(r"-\d+$", "", regex=True)
df_wide["Fraction"] = df_wide["Group"].apply(lambda x: "CD31+" if x.startswith("CD31") else "CD31-")
df_wide["Condition"] = df_wide["Group"].apply(lambda x: "PAB" if "PAB" in x else "Sham")

# ── 3. ΔΔCq calculation ──
df_wide["dCq"] = df_wide["TCF4"] - df_wide["36B4"]

results_list = []
for frac in ["CD31+", "CD31-"]:
    subset = df_wide[df_wide["Fraction"] == frac].copy()
    mean_dCq_ctrl = subset.loc[subset["Condition"] == "Sham", "dCq"].mean()
    subset["ddCq"] = subset["dCq"] - mean_dCq_ctrl
    subset["FoldChange"] = 2 ** (-subset["ddCq"])
    subset["log2FC"] = np.log2(subset["FoldChange"])
    results_list.append(subset)

results = pd.concat(results_list, ignore_index=True)

# ── 4. Statistical tests ──
print("=" * 60)
print("RT-qPCR: TCF4 expression — Sham vs PAB 4w")
print("=" * 60)

for frac in ["CD31+", "CD31-"]:
    sub = results[results["Fraction"] == frac]
    ctrl = sub.loc[sub["Condition"] == "Sham", "FoldChange"].values
    pab = sub.loc[sub["Condition"] == "PAB", "FoldChange"].values
    t_stat, p_val = stats.ttest_ind(ctrl, pab, equal_var=False)  # Welch's t-test
    print(f"\n[{frac} fraction]")
    print(f"  Sham  (n={len(ctrl)}): mean FC = {ctrl.mean():.3f} ± {ctrl.std(ddof=1):.3f}")
    print(f"  PAB   (n={len(pab)}):  mean FC = {pab.mean():.3f} ± {pab.std(ddof=1):.3f}")
    print(f"  Welch's t-test: t = {t_stat:.3f}, p = {p_val:.4f}")

# ── 5. Figure ──
fig, axes = plt.subplots(1, 2, figsize=(6, 4), sharey=True)

colors = {"Sham": "#4DBBD5", "PAB": "#E64B35"}
fractions = ["CD31+", "CD31-"]
fraction_labels = ["CD31+ (EC-enriched)", "CD31− (non-EC)"]

for ax, frac, frac_label in zip(axes, fractions, fraction_labels):
    sub = results[results["Fraction"] == frac]

    for i, cond in enumerate(["Sham", "PAB"]):
        vals = sub.loc[sub["Condition"] == cond, "FoldChange"].values
        # Bar (mean)
        ax.bar(i, vals.mean(), width=0.5, color=colors[cond], alpha=0.7, edgecolor="black", linewidth=1)
        # SEM error bar
        sem = vals.std(ddof=1) / np.sqrt(len(vals))
        ax.errorbar(i, vals.mean(), yerr=sem, fmt="none", color="black", capsize=5, linewidth=1.2)
        # Individual data points
        jitter = np.random.default_rng(42).uniform(-0.1, 0.1, size=len(vals))
        ax.scatter(np.full_like(vals, i) + jitter, vals, color="black", s=30, zorder=5, edgecolors="white", linewidths=0.5)

    # p-value annotation
    ctrl_vals = sub.loc[sub["Condition"] == "Sham", "FoldChange"].values
    pab_vals = sub.loc[sub["Condition"] == "PAB", "FoldChange"].values
    _, p_val = stats.ttest_ind(ctrl_vals, pab_vals, equal_var=False)

    y_max = max(ctrl_vals.max(), pab_vals.max()) * 1.15
    # Bracket
    ax.plot([0, 0, 1, 1], [y_max, y_max * 1.05, y_max * 1.05, y_max], color="black", linewidth=1)
    p_text = f"p = {p_val:.3f}" if p_val >= 0.001 else f"p = {p_val:.1e}"
    if p_val < 0.05:
        p_text += " *"
    ax.text(0.5, y_max * 1.07, p_text, ha="center", va="bottom", fontsize=9)

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Sham", "PAB 4w"])
    ax.set_title(frac_label, fontsize=10, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

axes[0].set_ylabel("Relative TCF4 expression\n(Fold change vs Sham)", fontsize=10)

fig.suptitle("Tcf4 mRNA expression in MACS-sorted cardiac cells\n(RT-qPCR, ΔΔCq normalized to 36B4)",
             fontsize=11, fontweight="bold", y=1.02)

plt.tight_layout()
plt.savefig(f"{data_dir}/TCF4_qPCR_ShamvsPAB.pdf", bbox_inches="tight", dpi=300)
plt.savefig(f"{data_dir}/TCF4_qPCR_ShamvsPAB.png", bbox_inches="tight", dpi=300)
plt.show()

print(f"\nFigures saved to: {data_dir}/")

# ── 6. Export results table ──
export_cols = ["Sample", "Fraction", "Condition", "TCF4", "36B4", "dCq", "ddCq", "FoldChange", "log2FC"]
results[export_cols].to_csv(f"{data_dir}/TCF4_qPCR_results.csv", index=False)
print(f"Results table saved to: {data_dir}/TCF4_qPCR_results.csv")
