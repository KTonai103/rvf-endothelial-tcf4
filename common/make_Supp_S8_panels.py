#!/usr/bin/env python
"""
Supplemental Figure S7: canonical EndoMT markers in the Vascular EC pool (capillary + arterial + venous
ECs), with an expression-matched background null. One PDF per panel; the panels are assembled into the
figure by a script that is not included in this release.

Panels A-F: per-marker Hedges' g (disease versus control) with its 95% CI, and the percentage of
disease-group cells expressing the gene, for
  EC-identity markers  PECAM1, CDH5, KDR, CLDN5
  EndoMT/mesenchymal   ACTA2, TAGLN, CNN1, S100A4, COL1A1, FN1, the EMT transcription factors
                       SNAI1, SNAI2, ZEB1, ZEB2, TWIST1, and VIM, CDH2
(mouse symbols for PAB and TAC). Data: results_M8_endomt/M8b_endomt_summary_Vascular.csv, written by
03_downstream/M8b_EndoMT_panel_Vascular.py.
Panel G: histogram of the expression-matched null (B = 10,000 draws) with the observed mean g of the EndoMT
markers and the genome-wide median g; the observed values and P are read from
results_M8_endomt/M8c_background_null.csv (03_downstream/M8c_EndoMT_background_null.py). The null draws are
not saved, so NULL_HIST below holds the 60 bin edges and counts per cohort read back from the panel G PDF
written by M8c_EndoMT_background_null.py: from the PDF content stream (coordinates in pt with 6 decimals),
the 60 grey bars of each cohort were read; x was calibrated on the two vertical lines (genome-wide median
and observed g from the CSV) and y on the total of 10,000 draws. Checks: the counts are within 0.0000 of
integers and sum to 10,000; the bin edges agree with np.linspace(lo, hi, 61) within 3e-8; the mean of the
bin centres agrees with null_mean_g in the CSV within 3e-5. Here, neither the h5ad files nor the random
draws are recomputed. M8c_EndoMT_background_null.py imports plot_null_panel() from this file and passes the
histogram of its own null draws.

The file letters (Supp_S8_<letter>_...) are not the printed letters; the assembly script re-letters the
panels in reading order:
  Supp_S8_A_PAB_EC.pdf           -> Supplemental Figure S7A (EC identity, PAB)
  Supp_S8_C_TAC_EC.pdf           -> S7B (EC identity, TAC)
  Supp_S8_B_PAB_EndoMT.pdf       -> S7C (EndoMT, PAB)
  Supp_S8_D_TAC_EndoMT.pdf       -> S7D (EndoMT, TAC)
  Supp_S8_E_Human_EC.pdf         -> S7E (EC identity, human RVF)
  Supp_S8_F_Human_EndoMT.pdf     -> S7F (EndoMT, human RVF)
  Supp_S8_G_background_null.pdf  -> S7G
The script and folder names keep the number this figure had during the analysis (S8).

Layout:
  - Each panel is drawn at the size of its slot in the assembled figure (PANEL_W_IN x EC_H_IN / EMT_H_IN;
    G_W_IN x G_H_IN). fit_to_target() adjusts figsize so that the size after save_figure's bbox='tight'
    (0.05-in padding) matches the slot, so the text stays at 8 pt or above.
  - No headings on the panels (AHA). In A-F the strip "← Control (Sham)" / "Disease (PAB) →" shows the
    direction of the comparison; it is at least STRIP_MIN_PT tall so that its 8-pt bold labels fit.
  - The percentage label is placed right of the CI upper end, the bar end and the zero line, whichever is
    furthest right, so that it does not overlap a negative bar or the dashed zero line.
  - In G, left to right PAB, TAC, human (stated in the figure legend); P is written inside each plot.
    Space is left above the bars for P and the line key, and the vertical lines stop below them.

Output: reconstruction/figures/Supp_S8/Supp_S8_{A..G}_*.pdf
Run: conda activate scrna-main-2026Feb && python common/make_Supp_S8_panels.py
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import ScaledTranslation

warnings.filterwarnings('ignore')

sys.path.insert(0, '/path/to/RVFailure_scRNA_TCF4/reconstruction/scripts')
from figure_style import apply_style
from Nb14_utils import setup_publication_style, save_figure
apply_style(supplementary=True)  # AHA: text in figures at least 8 pt

BASE = '/path/to/RVFailure_scRNA_TCF4/reconstruction'
SUM_CSV = f'{BASE}/results_M8_endomt/M8b_endomt_summary_Vascular.csv'   # Vascular EC pool
NULL_CSV = f'{BASE}/results_M8_endomt/M8c_background_null.csv'
OUT_DIR = f'{BASE}/figures/Supp_S8'

# (tag, ctrl_label, dis_label, (EC_letter, EndoMT_letter))
DATASETS = [
    ('PAB',   'Sham',      'PAB',     ('A', 'B')),
    ('TAC',   'Sham',      'TAC',     ('C', 'D')),
    ('Human', 'Preserved', 'Reduced', ('E', 'F')),
]

CTRL_COLOR = '#9e9e9e'   # neutral gray for Control
DIS_COLOR  = '#8b1a1a'   # dark red for Disease
STRIP_MIN_PT = 14.0      # minimum strip height (pt): fits the 8-pt bold labels with brackets and arrows

# Slots in the assembled figure (assemble_supp_figures.py, not included: page width 7.0 in, 10-pt margins,
# 8 pt between the two columns -> 238 pt per column). The saved size (bbox='tight' + 0.05-in padding)
# is made equal to the slot, so the assembly scale is >= 1.00.
PANEL_W_IN = 3.30        # slightly smaller than 238 pt = 3.306 in
EC_H_IN = 2.50           # 4 genes (file letters A, C, E)
EMT_H_IN = 4.90          # 13 genes (file letters B, D, F)
G_W_IN = 6.71            # full width, 484 pt = 6.722 in
G_H_IN = 2.60
SAVE_PAD_IN = 0.05       # pad_inches of Nb14_utils.save_figure

EC_MARKERS_MOUSE = ['Pecam1', 'Cdh5', 'Kdr', 'Cldn5']
EC_MARKERS_HUMAN = ['PECAM1', 'CDH5', 'KDR', 'CLDN5']
EMT_MARKERS_MOUSE = ['Acta2', 'Tagln', 'Cnn1', 'S100a4', 'Col1a1', 'Fn1',
                     'Snai1', 'Snai2', 'Zeb1', 'Zeb2', 'Twist1', 'Vim', 'Cdh2']
EMT_MARKERS_HUMAN = ['ACTA2', 'TAGLN', 'CNN1', 'S100A4', 'COL1A1', 'FN1',
                     'SNAI1', 'SNAI2', 'ZEB1', 'ZEB2', 'TWIST1', 'VIM', 'CDH2']

# ── G: histogram of the expression-matched null (B = 10,000; 60 bins, as np.histogram(null, bins=60)) ──
# Values read back from the panel G PDF written by M8c_EndoMT_background_null.py (see the module docstring).
# Bin edges = np.linspace(lo, hi, 61); lo / hi = minimum / maximum of the null draws.
NULL_HIST = {
    'PAB': dict(lo=-0.1979322890016462, hi=0.2397939856809623, counts=[
        1, 0, 0, 1, 2, 0, 4, 4, 4, 3, 8, 5, 11, 9, 13, 11, 21, 30, 47, 43, 54, 76, 85, 118, 121,
        146, 168, 206, 242, 260, 312, 384, 422, 471, 535, 517, 561, 615, 523, 603, 522, 533, 408,
        371, 306, 306, 239, 182, 145, 117, 71, 47, 38, 29, 22, 16, 5, 0, 4, 3]),
    'TAC': dict(lo=-0.08499088976549618, hi=0.2539793854307945, counts=[
        1, 1, 0, 3, 4, 6, 13, 11, 22, 30, 43, 52, 86, 118, 136, 167, 212, 230, 293, 326, 340, 386,
        437, 485, 462, 501, 510, 507, 540, 511, 461, 425, 426, 353, 331, 315, 259, 214, 157, 145,
        118, 93, 77, 52, 43, 26, 25, 13, 4, 11, 6, 5, 3, 0, 1, 1, 0, 0, 0, 3]),
    'Human': dict(lo=-0.1520691955229675, hi=0.22055019652187782, counts=[
        2, 2, 1, 0, 5, 6, 0, 11, 12, 32, 38, 44, 72, 89, 111, 125, 193, 207, 245, 296, 339, 397,
        449, 486, 444, 509, 496, 509, 502, 506, 502, 464, 426, 407, 365, 303, 232, 243, 196, 130,
        141, 95, 78, 74, 58, 43, 28, 27, 22, 13, 10, 5, 5, 3, 0, 0, 1, 0, 0, 1]),
}
NULL_B = 10_000
NULL_HIST_COLOR = '#D9DEE6'
GW_COLOR = '#5B6675'
# Observed EndoMT mean g: the same quantity in all three cohorts, drawn in the disease colour.
OBS_COLOR = '#E64B35'   # disease colour (as in Nb14_utils.CONDITION_PALETTE), all cohorts


def fit_to_target(fig, target_w, target_h, before_measure=None, tol=0.002, n_iter=10):
    """Adjust figsize so that the saved size (bbox='tight' + SAVE_PAD_IN padding) equals the target."""
    for _ in range(n_iter):
        fig.canvas.draw()
        if before_measure is not None:
            before_measure()
            fig.canvas.draw()
        bb = fig.get_tightbbox(fig.canvas.get_renderer())
        w, h = bb.width + 2 * SAVE_PAD_IN, bb.height + 2 * SAVE_PAD_IN
        if abs(w - target_w) < tol and abs(h - target_h) < tol:
            return w, h
        W, H = fig.get_size_inches()
        fig.set_size_inches(W + (target_w - w), H + (target_h - h))
    return w, h


def plot_class(summary, tag, klass_in_csv, gene_order, color, panel_letter,
               ctrl_label, dis_label, target_h):
    sub = summary[(summary['dataset'] == tag) & (summary['klass'] == klass_in_csv)].copy()
    sub = sub.set_index('gene').reindex(gene_order)
    fig, ax = plt.subplots(figsize=(PANEL_W_IN, target_h))
    y = np.arange(len(gene_order))
    g_vals = sub['hedges_g'].values
    g_lo = sub['g_ci_lo'].values
    g_hi = sub['g_ci_hi'].values
    pct_dis = sub['pct_disease'].values
    err = [g_vals - g_lo, g_hi - g_vals]
    ax.barh(y, g_vals, xerr=err, color=color, alpha=0.78, capsize=3,
            height=0.6, error_kw={'elinewidth': 0.6})
    ax.axvline(0, color='black', linewidth=0.7, linestyle='--')

    xmax = np.nanmax([np.nanmax(g_hi), 0]) if not np.all(np.isnan(g_hi)) else 0
    xmin = np.nanmin([np.nanmin(g_lo), 0]) if not np.all(np.isnan(g_lo)) else 0
    pad = 0.02 * max(xmax - xmin, 1e-3)
    for i, (gh, pd_) in enumerate(zip(g_hi, pct_dis)):
        if not np.isnan(pd_):
            # right of the CI upper end, the bar end and the zero line, whichever is furthest right
            # (a label for a negative bar whose CI is below 0 then does not overlap the bar or the dashed line)
            ax.text(max(gh, g_vals[i], 0.0) + pad, i, f'{pd_*100:.0f}%',
                    va='center', ha='left', fontsize=8, color='#555')
    ax.set_yticks(y)
    ax.set_yticklabels(gene_order, fontsize=8)
    ax.set_xlabel("Hedges' g  (disease − control)", fontsize=8)
    ax.spines[['top', 'right']].set_visible(False)

    half = max(abs(xmin), abs(xmax)) * 1.18 + 0.02
    ax.set_xlim(-half, half)

    # Group-direction strip (Control left / Disease right)
    # The strip is at least STRIP_MIN_PT tall in physical size. Constrained layout changes the axes
    # height, so the figure is drawn and measured again several times.
    # No heading above the strip (AHA: no headings on the figure).
    bar_y0 = 1.02
    state = dict(bar_h=0.045)
    r_ctrl = plt.Rectangle((0.0, bar_y0), 0.5, state['bar_h'], transform=ax.transAxes,
                           clip_on=False, facecolor=CTRL_COLOR, edgecolor='none', zorder=5)
    r_dis = plt.Rectangle((0.5, bar_y0), 0.5, state['bar_h'], transform=ax.transAxes,
                          clip_on=False, facecolor=DIS_COLOR, edgecolor='none', zorder=5)
    ax.add_patch(r_ctrl)
    ax.add_patch(r_dis)
    t_ctrl = ax.text(0.25, bar_y0 + state['bar_h']/2, f'← Control ({ctrl_label})',
                     transform=ax.transAxes, ha='center', va='center',
                     fontsize=8, color='white', fontweight='bold', zorder=6)
    t_dis = ax.text(0.75, bar_y0 + state['bar_h']/2, f'Disease ({dis_label}) →',
                    transform=ax.transAxes, ha='center', va='center',
                    fontsize=8, color='white', fontweight='bold', zorder=6)

    def adjust_strip():
        # a taller strip makes constrained layout shrink the axes; repeat a few times until stable
        for _ in range(4):
            ax_h_in = ax.get_position().height * fig.get_size_inches()[1]
            bar_h = max(0.045, (STRIP_MIN_PT + 0.05) / 72.0 / ax_h_in)
            state['bar_h'] = bar_h
            r_ctrl.set_height(bar_h)
            r_dis.set_height(bar_h)
            t_ctrl.set_y(bar_y0 + bar_h/2)
            t_dis.set_y(bar_y0 + bar_h/2)
            fig.canvas.draw()

    w, h = fit_to_target(fig, PANEL_W_IN, target_h, before_measure=adjust_strip)
    fig.canvas.draw()
    ax_h_in = ax.get_position().height * fig.get_size_inches()[1]
    # check that each strip label fits in its half of the strip (otherwise it runs into the other colour)
    r = fig.canvas.get_renderer()
    half_w = ax.get_window_extent(r).width / 2
    for t in (t_ctrl, t_dis):
        tw = t.get_window_extent(r).width
        assert tw < half_w - 2, f'{panel_letter}: strip text {t.get_text()!r} {tw:.0f} px > half {half_w:.0f} px'
    print(f'  {panel_letter} {tag} {klass_in_csv}: strip {state["bar_h"] * ax_h_in * 72:.2f} pt, '
          f'fit {w:.3f} x {h:.3f} in')

    save_figure(fig, f'{OUT_DIR}/Supp_S8_{panel_letter}_{tag}_{klass_in_csv}.pdf')


def plot_null_panel(null_hist, res, out_path, target_w=G_W_IN, target_h=G_H_IN):
    """Panel G: histogram of the expression-matched null, with the observed EndoMT mean g and the
    genome-wide median g.

    null_hist: {tag: dict(lo, hi, counts)} (edges and counts as from np.histogram(null, bins=60))
    res: M8c_background_null.csv (observed_mean_g, perm_P, genomewide_median_g)
    Left to right PAB, TAC, human (no headings; the figure legend states the order).
    """
    fig, axes = plt.subplots(1, 3, figsize=(target_w, target_h), sharey=False)
    tags = [d[0] for d in DATASETS]
    blocks = []
    for ax, tag in zip(axes, tags):
        hdat = null_hist[tag]
        counts = np.asarray(hdat['counts'], dtype=float)
        assert int(counts.sum()) == NULL_B, (tag, counts.sum())
        edges = np.linspace(hdat['lo'], hdat['hi'], len(counts) + 1)
        r = res[(res['dataset'] == tag) & (res['marker_set'] == 'EndoMT')].iloc[0]
        obs, gw_med, p = float(r['observed_mean_g']), float(r['genomewide_median_g']), float(r['perm_P'])
        ax.hist(edges[:-1], bins=edges, weights=counts, color=NULL_HIST_COLOR, edgecolor='none')
        # the vertical lines stop below the space above the bars (for P and the line key); ymax is set later
        l_gw = ax.axvline(gw_med, color=GW_COLOR, ls=':', lw=1.1,
                          label=f'genome-wide median\n(g = {gw_med:+.3f})')
        l_obs = ax.axvline(obs, color=OBS_COLOR, lw=1.8,
                           label=f'EndoMT observed\n(g = {obs:+.3f})')
        star = '***' if p < 1e-3 else ('**' if p < 0.01 else '*')
        # P at the top left inside the plot; the line key (with the values) below it
        t_p = ax.text(0.0, 1.0, f'$P$ = {p:.3g} {star}', transform=ax.transAxes,
                      ha='left', va='top', fontsize=8)
        off = ScaledTranslation(0, -11.0 / 72, fig.dpi_scale_trans)
        leg = ax.legend(fontsize=8, frameon=False, loc='upper left',
                        bbox_to_anchor=(0.0, 1.0), bbox_transform=ax.transAxes + off,
                        borderaxespad=0.0, borderpad=0.0, handlelength=1.8, handletextpad=0.5,
                        labelspacing=0.35)
        ax.tick_params(labelsize=8)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        # y ticks only from 0 to the highest count (none in the space above the bars)
        cmax = counts.max()
        ticks = [t for t in MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]).tick_values(0, cmax * 1.05)
                 if 0 <= t <= cmax * 1.05]
        ax.set_yticks(ticks)
        blocks.append((ax, t_p, leg, l_gw, l_obs, cmax, ticks))
    axes[0].set_ylabel(f'expression-matched\nnull draws (B = {NULL_B:,})', fontsize=8)
    # one x label for the whole figure (with one label per plot, the rightmost one is cut off)
    fig.supxlabel("mean Hedges' $g$ (disease vs control)", fontsize=8)

    def place():
        rr = fig.canvas.get_renderer()
        for ax, t_p, leg, l_gw, l_obs, cmax, ticks in blocks:
            ab = ax.get_window_extent(rr)
            lb = leg.get_window_extent(rr)
            free_top = (lb.y0 - ab.y0) / ab.height          # bottom of the line key (fraction of the axes height)
            line_top = free_top - 0.03
            bar_top = free_top - 0.07
            ax.set_ylim(0, cmax / bar_top)
            l_gw.set_ydata([0, line_top])
            l_obs.set_ydata([0, line_top])
            ax.spines['left'].set_bounds(0, max(ticks[-1], cmax))

    w, h = fit_to_target(fig, target_w, target_h, before_measure=place)
    fig.canvas.draw()
    place()
    fig.canvas.draw()
    # overlap checks: P and the line key must not overlap the bars or the vertical lines
    rr = fig.canvas.get_renderer()
    for ax, t_p, leg, l_gw, l_obs, cmax, ticks in blocks:
        lb = leg.get_window_extent(rr)
        pb = t_p.get_window_extent(rr)
        assert pb.y0 >= lb.y1 - 0.5, 'P overlaps the line key'
        bar_top_px = ax.transData.transform((0, cmax))[1]
        line_top_px = ax.transAxes.transform((0, l_obs.get_ydata()[1]))[1]
        assert lb.y0 > line_top_px and lb.y0 > bar_top_px, 'line key overlaps the bars or vertical lines'
        assert pb.x1 <= ax.get_window_extent(rr).x1 and lb.x1 <= ax.get_window_extent(rr).x1 + 1, \
            'P or line key extends past the right edge of the axes'
    print(f'  G background null: fit {w:.3f} x {h:.3f} in')
    save_figure(fig, out_path)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    summary = pd.read_csv(SUM_CSV)
    print('\nEC identity + EndoMT panels (Vascular EC pool)...')
    for tag, ctrl_label, dis_label, (ec_letter, emt_letter) in DATASETS:
        is_mouse = tag in ('PAB', 'TAC')
        ec_genes = EC_MARKERS_MOUSE if is_mouse else EC_MARKERS_HUMAN
        emt_genes = EMT_MARKERS_MOUSE if is_mouse else EMT_MARKERS_HUMAN
        plot_class(summary, tag, 'EC', ec_genes, '#2166ac', ec_letter,
                   ctrl_label, dis_label, EC_H_IN)
        plot_class(summary, tag, 'EndoMT', emt_genes, '#d6604d', emt_letter,
                   ctrl_label, dis_label, EMT_H_IN)

    print('\nG: expression-matched background null (drawn from the saved values)...')
    res = pd.read_csv(NULL_CSV)
    plot_null_panel(NULL_HIST, res, f'{OUT_DIR}/Supp_S8_G_background_null.pdf')

    print(f'\n✅ Supp_S8 panels saved to: {OUT_DIR}')
    for f in sorted(os.listdir(OUT_DIR)):
        print(f'    {f}')


if __name__ == '__main__':
    main()
