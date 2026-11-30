#!/usr/bin/env python
"""
Plotting style for the figure panels (AHA / Circulation: Heart Failure figure guidelines).
Imported by the analysis scripts that save plots (main and supplemental figures).

Compared with Nb14_utils.setup_publication_style(), this module

  1. sets every text element to at least 8 pt, the AHA minimum in figures
     (setup_publication_style() uses 7-pt tick and legend labels), and
  2. does not use savefig.bbox='tight' for main-figure panels. 'tight' trims the margins, so the
     saved PDF is not the size given by figsize; the panel is then rescaled when the figure is
     assembled and its text shrinks.

panel_figsize() reads regen_spec.json (the final size of each panel, derived from the page layout of
the assembled figures), so each panel is drawn at its final size and placed at a scale of 1.00.

Usage:

    from figure_style import apply_style, panel_figsize, save_panel

    apply_style()
    fig, ax = plt.subplots(figsize=panel_figsize('Fig4/Fig4_A_qPCR_CD31.pdf'))
    ...
    save_panel(fig, '/path/to/Fig4_A_qPCR_CD31.pdf')

AHA Figure Guidelines:
  - "Font used within the figure should be between 8 and 10 points for legibility."
  - "Avoid headings on the figure. Heading information should appear in the figure legend."
    -> panels have no titles; save_panel() removes any with strip_titles(fig).
"""
import json
import os

import matplotlib
import matplotlib.pyplot as plt

MIN_FONT_PT = 8          # AHA minimum font size in figures
# This release: the panel sizes (regen_spec.json, written by the figure assembly script, which is not included)
# are shipped beside this file.
SPEC = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'regen_spec.json')

_spec_cache = None


def apply_style(supplementary=False):
    """Set rcParams for AHA-style panels; all text is at least 8 pt.

    With supplementary=True, savefig.bbox='tight' is kept. Main-figure panels must have the exact
    size derived from the page layout of the assembled figure, so 'tight' is off for them.
    Supplementary panels have no fixed size, and with 8-pt text a clipped label is the larger risk,
    so matplotlib is left to add the margins.
    """
    plt.rcParams.update({
        'font.family': 'Arial',
        'font.size': MIN_FONT_PT,
        'axes.titlesize': MIN_FONT_PT,
        'axes.titleweight': 'bold',
        'axes.labelsize': MIN_FONT_PT,
        'xtick.labelsize': MIN_FONT_PT,      # 7 pt in Nb14_utils.setup_publication_style()
        'ytick.labelsize': MIN_FONT_PT,      # 7 pt in Nb14_utils.setup_publication_style()
        'legend.fontsize': MIN_FONT_PT,      # 7 pt in Nb14_utils.setup_publication_style()
        'figure.dpi': 150,
        'savefig.dpi': 600,                  # for any raster content
        'savefig.bbox': 'tight' if supplementary else None,
        'savefig.pad_inches': 0.02 if supplementary else 0.0,
        'figure.constrained_layout.use': True,
        'figure.constrained_layout.h_pad': 0.02,
        'figure.constrained_layout.w_pad': 0.02,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'mathtext.fontset': 'custom',
        'mathtext.rm': 'Arial',
        'mathtext.it': 'Arial:italic',
        'mathtext.bf': 'Arial:bold',
        'mathtext.sf': 'Arial',
        'mathtext.default': 'regular',
        'axes.linewidth': 0.8,
        'xtick.major.width': 0.6,
        'ytick.major.width': 0.6,
        'xtick.major.size': 3,
        'ytick.major.size': 3,
        'axes.spines.top': False,
        'axes.spines.right': False,
    })
    _verify_arial()


def _verify_arial():
    from matplotlib import font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    if 'Arial' not in names:
        raise RuntimeError(
            'Arial is not available to matplotlib. Stopping here: a fallback to DejaVu would not meet '
            'the figure requirement (Arial in all figures).')


def _spec():
    global _spec_cache
    if _spec_cache is None:
        with open(SPEC, encoding='utf-8') as fh:
            data = json.load(fh)
        _spec_cache = {p['panel']: p for p in data['panels']}
    return _spec_cache


def panel_figsize(panel, default=None):
    """Return the (width, height) in inches of a panel in the assembled figure.

    panel is a key of regen_spec.json (e.g. 'Fig4/Fig4_A_qPCR_CD31.pdf').
    """
    rec = _spec().get(panel)
    if rec is None:
        if default is not None:
            print(f'  !! panel not in regen_spec.json: {panel} -> default {default} is used')
            return default
        raise KeyError(f'panel not in regen_spec.json: {panel}\n'
                       f'  (regen_spec.json is written by the figure assembly script, '
                       f'assemble_main_figures.py, which is not included in this release)')
    return (rec['target_w'], rec['target_h'])


def _needs_mathtext_bump(txt):
    """True if the text contains a mathtext subscript or superscript.

    Raising every label that contains `$...$` to the 10-pt base would also enlarge labels such as
    `$\\it{P}$` (italic only), which would then be larger than the 8-pt labels of the same panel.
    Only subscripts and superscripts are scaled by 0.7, so the test is for `_` or `^`.
    """
    t = str(txt)
    if '$' not in t:
        return False
    return '_' in t or '^' in t


def enforce_min_font(fig, min_pt=MIN_FONT_PT, mathtext_base=10):
    """Raise every text element of the figure that is below the AHA minimum.

    scanpy dotplot / matrixplot and seaborn ignore rcParams and set their own font sizes
    (colour-bar ticks at 6.7 pt were measured), so setting rcParams is not enough; this
    function is the final check.

    Note: automatic tick labels are re-created at each draw, so set_fontsize() on their Text
    objects is undone when the figure is saved. Tick sizes are therefore set with
    ax.tick_params(labelsize=...).

    In mathtext labels (containing `$...$`), subscripts and superscripts are 0.7 x the base
    size, so the base is raised to mathtext_base to keep them at 7 pt or above. Smaller
    subscripts and superscripts are the typesetting convention; the AHA 8-10 pt applies to the
    label text itself.
    """
    # 1) tick labels (colour-bar axes are also in fig.axes)
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            try:
                labels = axis.get_ticklabels()
            except Exception:
                continue
            sizes = [t.get_fontsize() for t in labels if t.get_text().strip()]
            if not sizes:
                continue
            has_math = any(_needs_mathtext_bump(t.get_text()) for t in labels)
            want = mathtext_base if has_math else min_pt
            if min(sizes) < want - 0.05:
                ax.tick_params(axis='x' if axis is ax.xaxis else 'y',
                               labelsize=want)

    # 2) all other text (titles, axis labels, annotations, ax.text, legends)
    tick_texts = {id(t) for ax in fig.axes for axis in (ax.xaxis, ax.yaxis)
                  for t in axis.get_ticklabels()}
    for t in fig.findobj(match=lambda o: hasattr(o, 'get_fontsize')
                         and hasattr(o, 'get_text')):
        if id(t) in tick_texts:
            continue
        try:
            txt, size = t.get_text(), t.get_fontsize()
        except Exception:
            continue
        if not str(txt).strip():
            continue
        want = mathtext_base if _needs_mathtext_bump(txt) else min_pt
        if size < want - 0.05:
            t.set_fontsize(want)


def strip_titles(fig):
    """AHA: no headings on the figure (their content belongs in the figure legend).

    Removes the axes titles and the suptitle.
    """
    for ax in fig.axes:
        if ax.get_title():
            ax.set_title('')
    if fig._suptitle is not None:
        fig.suptitle('')


def save_panel(fig, path, strip_title=True):
    """Save at exactly the figsize (no bbox='tight'), after removing titles and raising small text."""
    if strip_title:
        strip_titles(fig)
    enforce_min_font(fig)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, format='pdf', bbox_inches=None, pad_inches=0.0)
    plt.close(fig)
    w, h = fig.get_size_inches()
    print(f'  saved {os.path.basename(path)}  {w:.2f} x {h:.2f} in')


def audit(path):
    """Return the page size (in) and the smallest font size (pt) of a saved PDF (a format check; PyMuPDF)."""
    import collections
    import fitz
    doc = fitz.open(path)
    page = doc[0]
    sizes = collections.Counter()
    for b in page.get_text('dict')['blocks']:
        for line in b.get('lines', []):
            for span in line['spans']:
                if span['text'].strip():
                    sizes[round(span['size'], 1)] += 1
    out = (page.rect.width / 72, page.rect.height / 72,
           min(sizes) if sizes else None)
    doc.close()
    return out
