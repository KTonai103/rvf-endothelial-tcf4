#!/usr/bin/env python
"""Fig 3B — GSEA of the human TCF4(+) regulon (42 targets, TCF4 excluded) in the
two HUVEC knockdown arms.

Computes the NES and P values reported in Results 3.3 (Figure 3B); also draws the panel.

Settings:
  - arms: KD1 / KD2
  - gene set: the 42 regulon targets (TCF4 excluded)
  - sign: the PyDESeq2 contrasts are KD vs siCtrl, so the rank metric is negated and
    **positive NES = TCF4-high (siCtrl) side** (the sign convention of Results 3.3)
  - seed 42 / 10,000 permutations; NES, P and FDR come from the same run

Input:  reconstruction/pySCENIC_3rd/results_scenic_human/regulons.pkl
        bulk_RNAseq/results_bulk_RNAseq/DEG_KD{1,2}_vs_siCtrl_all.csv
Output: reconstruction/figures/Fig3/Fig3_B_GSEA_TCF4regulon.pdf (Figure 3B)
        reconstruction/results_supp_S7/fig3B_gsea_KD1_KD2.csv (NES, P and FDR of Figure 3B)
Run: /path/to/home/miniforge3/envs/scrna-main-2026Feb/bin/python make_Fig3B_GSEA_KD1_KD2.py
"""
from __future__ import annotations

import pickle
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import gseapy as gp

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_style import (apply_style, panel_figsize, save_panel,  # noqa: F401
                          strip_titles, enforce_min_font)
from matplotlib.offsetbox import (AnchoredOffsetbox, DrawingArea, HPacker,
                                  TextArea, VPacker)
from matplotlib.font_manager import FontProperties
from matplotlib.text import Text
apply_style()  # AHA style (all text >= 8 pt; no bbox tight)
# Gene symbols are written as $\mathsf{...}$ and \mathsf is mapped to Arial Italic: mathtext's
# \it / \mathit italicize letters only and keep digits upright, so $\it{TCF4}$ would be drawn
# as italic "TCF" + upright "4".
plt.rcParams['mathtext.sf'] = 'Arial:italic'


ROOT = Path("/path/to/RVFailure_scRNA_TCF4")
sys.path.insert(0, str(ROOT / "reconstruction/scripts"))
from Nb14_utils import setup_publication_style, save_figure  # noqa: E402

# setup_publication_style() is not called: it resets tick and legend text to 7 pt.
# The style is set by apply_style() above (AHA: text in figures >= 8 pt).
REGULONS = ROOT / "reconstruction/pySCENIC_3rd/results_scenic_human/regulons.pkl"
RESDIR = ROOT / "bulk_RNAseq/results_bulk_RNAseq"
FIG3_DIR = ROOT / "reconstruction/figures/Fig3"
OUT_CSV = ROOT / "reconstruction/results_supp_S7/fig3B_gsea_KD1_KD2.csv"

SEED = 42
NPERM = 10000
GS_NAME = "TCF4_regulon_42"

ARMS = [
    {"key": "KD1", "csv": "DEG_KD1_vs_siCtrl_all.csv",
     "title": "KD1 (siCtrl vs siTCF4 KD1)", "color": "#4292C6"},
    {"key": "KD2", "csv": "DEG_KD2_vs_siCtrl_all.csv",
     "title": "KD2 (siCtrl vs siTCF4 KD2)", "color": "#6BAED6"},
]


def load_regulon() -> list[str]:
    """Human TCF4(+) regulon targets with the transcription factor itself removed."""
    regs = pickle.load(open(REGULONS, "rb"))  # self-generated pySCENIC output (trusted)
    for r in regs["signatures"]:
        if getattr(r, "name", "") == "TCF4(+)":
            genes = sorted(set(r.gene2weight.keys()) - {"TCF4"})
            return genes
    raise RuntimeError("TCF4(+) not found")


def make_rnk(csv: Path) -> pd.DataFrame:
    """Rank genes by the NEGATED PyDESeq2 Wald statistic.

    The contrasts are KD vs siCtrl, so `stat` > 0 means up in knockdown.
    Negating orients the ranking to the TCF4-high (siCtrl) side, matching the
    convention stated in Results 3.3: positive NES = higher on the TCF4-high side.
    """
    df = pd.read_csv(csv)[["symbol", "stat"]].dropna()
    df["stat"] = -df["stat"]
    df = df.drop_duplicates("symbol").sort_values("stat", ascending=False)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Statistics box
#
# P and FDR below 0.001 are written as "1.9 × 10⁻⁴" (true minus sign U+2212), as in the
# text and legends, not in e notation ("1.9e-04"). Typesetting constraints:
#   - Arial has no superscript glyphs for ⁻ and ⁴ (no U+207B or U+2074).
#   - A mathtext superscript ($10^{-4}$) is 0.7 × the body size (5.6 pt), and with Arial
#     matplotlib's x-height estimate (pclt table) comes out about twice too large, so the
#     superscript floats almost a cap height above the body (5.6 pt measured); the line
#     spacing grows and the box overlaps the curve.
#   - figure_style.enforce_min_font raises any string containing '^' to 10 pt as a whole.
# -> mathtext is not used; each line is built with offsetbox. Body 8 pt and superscript 7 pt
#   (a permitted exception, like the 7-pt subscript of π₁ in Figure 1F; registered in
#   FONT_EXCEPTIONS of the figure-assembly script, not included), with the superscript
#   baseline raised SUP_RAISE_PT above the body baseline.
#   The superscript sits in a zero-height DrawingArea (no clipping) and is not counted in the
#   line height. Counting it (as TeX does) makes the KD1 box 4 pt taller and its lower-left
#   corner almost touches the curve; with the plain line pitch (≈ 8.7 pt) the superscript
#   comes within 0.5 pt of the digits on the line above (both measured). -> Only lines that
#   carry a superscript get SUP_LINE_EXTRA_PT of extra space above them.
#   The box style (rounded corners, padding, 85% white, 0.5-pt grey frame, position) is that
#   of an ax.text bbox (boxstyle "round,pad=0.3").
BASE_PT = 8.0
SUP_PT = 7.0
SUP_RAISE_PT = 2.3     # raise of the superscript baseline (about 0.29 em of the 8-pt body)
LINE_SEP_PT = 1.1      # line spacing (matches the ≈ 8.7-pt line pitch of a multi-line ax.text)
SUP_LINE_EXTRA_PT = 1.0  # extra space added only above lines that carry a superscript


def _fmt(label: str, v: float) -> list[tuple[str, bool]]:
    """Permutation p/q: floor at 1/NPERM, avoid rounding small values to 0.000.

    Returns a list of (text, is_superscript) pairs.
    """
    if v < 1.0 / NPERM:
        return [(f"{label} < {1.0 / NPERM:g}", False)]
    if v >= 0.001:
        return [(f"{label} = {v:.3f}", False)]
    mant, exp = f"{v:.1e}".split("e")
    return [(f"{label} = {mant} × 10", False),
            (str(int(exp)).replace("-", "\u2212"), True)]


def _sup_area(fig, txt: str):
    """Return a box for one superscript (width = text width, height 0, no clipping) and its Text.

    DrawingArea coordinates are in points with the origin on the line baseline (HPacker
    align='baseline'), so a Text placed baseline-aligned at (0, SUP_RAISE_PT) sits
    SUP_RAISE_PT above the body baseline.
    """
    r = fig.canvas.get_renderer()
    w_px, _, _ = r.get_text_width_height_descent(
        txt, FontProperties(size=SUP_PT), ismath=False)
    da = DrawingArea(w_px * 72.0 / fig.dpi, 0, 0, 0, clip=False)
    t = Text(0, SUP_RAISE_PT, txt, fontsize=SUP_PT, ha="left", va="baseline")
    da.add_artist(t)
    return da, t


def _stat_box(ax, lines: list[list[tuple[str, bool]]], sup_texts: list) -> None:
    """Place the statistics box at the upper right; superscript Texts are collected in sup_texts (reset to 7 pt on saving)."""
    fig = ax.get_figure()
    rows = []
    for parts in lines:
        kids = []
        for txt, is_sup in parts:
            if not is_sup:
                kids.append(TextArea(txt, textprops=dict(fontsize=BASE_PT)))
                continue
            da, t = _sup_area(fig, txt)
            sup_texts.append(t)
            kids.append(da)
        line = HPacker(children=kids, align="baseline", pad=0, sep=0)
        if any(is_sup for _, is_sup in parts):
            line = VPacker(children=[DrawingArea(0, SUP_LINE_EXTRA_PT), line],
                           align="right", pad=0, sep=0)
        rows.append(line)
    box = VPacker(children=rows, align="right", pad=0, sep=LINE_SEP_PT)
    ab = AnchoredOffsetbox(loc="upper right", child=box, pad=0.3, borderpad=-0.3,
                           frameon=True, bbox_to_anchor=(0.97, 0.95),
                           bbox_transform=ax.transAxes, prop=dict(size=BASE_PT))
    # Same rounded corners and colours as ax.text(bbox=dict(boxstyle="round,pad=0.3", ...)).
    # Sizes are in units of the prop font size (8 pt), so rounding 0.3 = 2.4 pt.
    ab.patch.set_boxstyle("round,pad=0,rounding_size=0.3")
    ab.patch.set(facecolor="white", edgecolor="grey", alpha=0.85, linewidth=0.5)
    ax.add_artist(ab)


def _save_panel_keep_sup(fig, path: str, sup_texts) -> None:
    """Same as figure_style.save_panel, but the superscripts (sup_texts) are reset to SUP_PT before saving.

    enforce_min_font raises any text below 8 pt to 8 pt, which would include the superscripts.
    """
    strip_titles(fig)
    enforce_min_font(fig)
    for t in sup_texts:
        t.set_fontsize(SUP_PT)
    fig.savefig(path, format="pdf", bbox_inches=None, pad_inches=0.0)
    plt.close(fig)
    w, h = fig.get_size_inches()
    print(f"  saved {Path(path).name}  {w:.2f} x {h:.2f} in")


def main() -> None:
    gene_set = load_regulon()
    print(f"TCF4(+) regulon targets (TCF4 excluded): n = {len(gene_set)}")

    fig, axes = plt.subplots(
        2, 1, figsize=panel_figsize("Fig3/Fig3_B_GSEA_TCF4regulon.pdf"))
    rows = []
    sup_texts = []

    for ax, arm in zip(axes, ARMS):
        rnk = make_rnk(RESDIR / arm["csv"])
        res = gp.prerank(rnk=rnk, gene_sets={GS_NAME: gene_set},
                         min_size=5, max_size=1000, permutation_num=NPERM,
                         seed=SEED, outdir=None, no_plot=True)
        rec = res.results[GS_NAME]
        run_es = np.asarray(rec["RES"])
        hits = np.asarray(rec["hits"])
        nes, pval, fdr = rec["nes"], rec["pval"], rec["fdr"]

        ax.plot(np.arange(len(run_es)), run_es, color=arm["color"], lw=1.3)
        ax.axhline(0, color="#888888", lw=0.6)
        for h in hits:
            ax.vlines(h, -0.02, 0.02, transform=ax.get_xaxis_transform(),
                      color=arm["color"], lw=0.4, alpha=0.6)
        ax.set_ylabel("Running ES", fontsize=8)

        # The first line of the statistics box gives the arm name in bold, so the KD1 and KD2
        # plots can be told apart in the figure (placed clear of the curve).
        _stat_box(ax, [[(f"$\\bf{{{arm['key']}}}$", False)],
                       [(f"NES = {nes:+.2f}", False)],
                       _fmt(r"$\it{P}$", pval),
                       _fmt("FDR", fdr)], sup_texts)
        ax.tick_params(labelsize=8)

        print(f"{arm['key']}: NES={nes:+.3f}  P={pval:.5f}  FDR={fdr:.5f}  "
              f"hits={len(hits)}  ranked_genes={len(rnk)}")
        rows.append(dict(arm=arm["key"], contrast=f"siCtrl vs {arm['key']}",
                         n_geneset=len(gene_set), NES=round(float(nes), 3),
                         pval=float(pval), FDR=float(fdr),
                         n_leading_edge=len(hits), seed=SEED, n_perm=NPERM))

    # The label has to fit the 3.51-in panel width, hence the short ending "→ low".
    # TCF4 here is the gene (high / low expression), so it is italic.
    axes[1].set_xlabel("Gene rank (PyDESeq2 Wald statistic, $\\mathsf{TCF4}$-high → low)",
                       fontsize=8)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
    print(f"\nStats written: {OUT_CSV}")
    _save_panel_keep_sup(fig, str(FIG3_DIR / "Fig3_B_GSEA_TCF4regulon.pdf"),
                         sup_texts)


if __name__ == "__main__":
    main()
