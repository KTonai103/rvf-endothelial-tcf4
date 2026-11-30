#!/usr/bin/env python
"""GO:BP over-representation of the human TCF4 regulon (pySCENIC, 42 genes, TCF4 removed),
background-corrected (universe = genes detected in Flex Vascular EC): term table and bar plot
(Figure 3C; Expanded Methods S2.7).

Reads the over-representation results (regulon_ORA_results.csv, written by regulon_GOBP_ORA.py in
the same folder), keeps the GO:BP rows (one per term), sorts them by adjusted P and writes
fig0_regulon_GOBP_ORA.csv; plots -log10(FDR) for the top 12 terms (Figure 3C shows the top eight) as fig0_regulon_GOBP_ORA.{png,pdf}. The four terms
with FDR < 0.05 (CARRY) are highlighted: they are the terms tested by the four-axis GSEA of
Figure 3D (recompute_4axis_GSEA_2026-09-23.py)."""
import os, re, warnings, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.patches import Patch
warnings.filterwarnings("ignore")
for fp in ["/System/Library/Fonts/Hiragino Sans GB.ttc","/Library/Fonts/Arial Unicode.ttf"]:
    if os.path.exists(fp): plt.rcParams["font.family"]=fm.FontProperties(fname=fp).get_name(); break
plt.rcParams["axes.unicode_minus"]=False
ROOT=os.environ.get("PROJECT_ROOT","/path/to/RVFailure_scRNA_TCF4")
OUT=f"{ROOT}/reconstruction/results_regulon_ORA"   # output folder of regulon_GOBP_ORA.py
SRC=f"{OUT}/regulon_ORA_results.csv"
# the 4 terms with FDR<0.05 (Figure 3C), tested by the four-axis GSEA of Figure 3D
CARRY={"Negative Regulation of Endothelial Cell Proliferation (GO:0001937)",
       "Negative Regulation of Endothelial Cell Migration (GO:0010596)",
       "Regulation of Anatomical Structure Morphogenesis (GO:0022603)",
       "Regulation of Dendrite Development (GO:0050773)"}

g=pd.read_csv(SRC); g=g[g.db=="GOBP"].drop_duplicates("Term").sort_values("Adjusted P-value")
g.to_csv(f"{OUT}/fig0_regulon_GOBP_ORA.csv",index=False)
top=g.head(12).copy()
def short(t): return re.sub(r"\s*\(GO:[0-9]+\)","",t)
top["lp"]=-np.log10(top["Adjusted P-value"]); top=top.sort_values("lp")
colors=["#c0392b" if t in CARRY else "#9aa0a6" for t in top["Term"]]

fig,ax=plt.subplots(figsize=(8.6,5.4))
ax.barh(range(len(top)),top["lp"],color=colors,edgecolor="k",linewidth=.3)
ax.set_yticks(range(len(top)))
ax.set_yticklabels([short(t) for t in top["Term"]],fontsize=9)
ax.axvline(-np.log10(0.05),color="k",ls="--",lw=.9)
ax.text(-np.log10(0.05),-0.9,"FDR 0.05",fontsize=8,ha="center",va="top",color="0.3")
ax.set_xlabel("-log10 (FDR)",fontsize=10)
nsig=int((g["Adjusted P-value"]<0.05).sum())
ax.set_title("TCF4 regulon (pySCENIC, 42 genes, TCF4 excluded) — GO:BP ORA\n"
             f"background-corrected (universe = detected Flex Vascular EC genes); {nsig} terms FDR<0.05",
             fontsize=10.5,fontweight="bold")
ax.legend(handles=[Patch(color="#c0392b",label="FDR<0.05 → carried to Fig 3D GSEA"),
                   Patch(color="#9aa0a6",label="other top terms")],
          fontsize=8.5,frameon=False,loc="lower right")
ax.spines[["top","right"]].set_visible(False); fig.tight_layout()
for e in ("png","pdf"): fig.savefig(f"{OUT}/fig0_regulon_GOBP_ORA.{e}",dpi=180,bbox_inches="tight")
plt.close(fig)
print(g[["Term","Overlap","Adjusted P-value"]].head(6).to_string(index=False))
print(f"saved fig0_regulon_GOBP_ORA  ({nsig} terms FDR<0.05)")
