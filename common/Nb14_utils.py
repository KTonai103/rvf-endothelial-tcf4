#!/usr/bin/env python
"""
Nb14_utils: shared helpers imported by the analysis and figure scripts (all figures).

Provides path constants, colour palettes, a matplotlib style (setup_publication_style), panel-label
helpers, an h5ad reader (read_h5ad_safe), gene-module loading, and save/verify functions.

Figure settings used here:
  - Font: Arial; setup_publication_style() uses 7-9 pt. Scripts that need 8 pt and above use
    figure_style.apply_style(), and save_figure() raises text below 8 pt before saving
    (figure_style.enforce_min_font)
  - Width: 180 mm (7.09 in) full page, 80 mm (3.15 in) half page; maximum height 235 mm (9.25 in)
  - PDF with TrueType embedding (fonttype=42)
  - Panel labels: upper-case bold, top left

Run directly for a self-test (style, paths, CausalCore gene list): python common/Nb14_utils.py
"""

import os
import sys
import warnings
import tempfile
import shutil
import gc
import numpy as np
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

warnings.filterwarnings('ignore')

# ══════════════════════════════════════════════════════════
# Dimension constants
# ══════════════════════════════════════════════════════════

FULL_WIDTH_IN = 7.09       # 180 mm
HALF_WIDTH_IN = 3.15       # 80 mm
MAX_HEIGHT_IN = 9.25       # 235 mm
PANEL_LABEL_SIZE = 12      # pt
PANEL_LABEL_WEIGHT = 'bold'

# ══════════════════════════════════════════════════════════
# Path constants
# ══════════════════════════════════════════════════════════

BASE = '/path/to/RVFailure_scRNA_TCF4/reconstruction'
PROJECT_ROOT = '/path/to/RVFailure_scRNA_TCF4'

H5AD_03 = os.path.join(BASE, 'h5ad/03_annotated')
H5AD_04 = os.path.join(BASE, 'h5ad/04_vascularEC')
SCENIC_PAB = os.path.join(BASE, 'pySCENIC_5th/results_scenic_PAB')
SCENIC_TAC = os.path.join(BASE, 'pySCENIC_5th/results_scenic_TAC')
SCENIC_HUMAN = os.path.join(BASE, 'pySCENIC_3rd/results_scenic_human')
SCREENING = os.path.join(BASE, 'results_celltype_screening')
ADDITIONAL = os.path.join(BASE, 'results_additional')
PHASE6 = os.path.join(BASE, 'results_phase6')
PSEUDOBULK = os.path.join(BASE, 'results_pseudobulk_DE')
CAUSAL_VALIDATION = os.path.join(BASE, 'results_causal_validation')
BULK_MODULES = os.path.join(PROJECT_ROOT, 'bulk_RNAseq/results_bulk_RNAseq/gene_modules')
BULK_RESULTS = os.path.join(PROJECT_ROOT, 'bulk_RNAseq/results_bulk_RNAseq')
PCR_DIR = os.path.join(PROJECT_ROOT, 'PCR/20250922')
FIGDIR = os.path.join(BASE, 'figures')

# Model configs
MODELS_03 = [
    {'key': 'PAB', 'label': 'Mouse PAB (RV)', 'h5ad': 'mouse_PAB_full_annotated.h5ad'},
    {'key': 'TAC', 'label': 'Mouse TAC (LV)', 'h5ad': 'mouse_TAC_full_annotated.h5ad'},
    {'key': 'Human', 'label': 'Human RVF', 'h5ad': 'human_RVF_full_annotated.h5ad'},
]

# ══════════════════════════════════════════════════════════
# Color palettes (colorblind-safe, no pure red-green pairs)
# ══════════════════════════════════════════════════════════

CELLTYPE_PALETTE = {
    'Cardiomyocytes': '#E64B35',
    'Fibroblasts': '#4DBBD5',
    'Endothelial Cells': '#00A087',
    'Myeloid Immune Cells': '#3C5488',
    'Lymphoid Immune Cells': '#F39B7F',
    'Pericytes': '#8491B4',
    'Smooth Muscle Cells': '#91D1C2',
    'Neuronal Cells': '#B09C85',
    'Endocardial/Epicardial Cells': '#E18727',
    'Lymphatic Endothelial Cells': '#7E6148',
    'Adipocytes': '#DC0000',
}

# Merge map: unify Endocardial/Epicardial variants → single label
CELLTYPE_MERGE = {
    'Epicardial Cells': 'Endocardial/Epicardial Cells',
    'Endocardial Cells': 'Endocardial/Epicardial Cells',
}


def merge_celltypes(adata, merge_map=None):
    """Merge cell_type categories using merge_map (default: CELLTYPE_MERGE)."""
    if merge_map is None:
        merge_map = CELLTYPE_MERGE
    adata.obs['cell_type'] = (adata.obs['cell_type']
                              .astype(str)
                              .replace(merge_map)
                              .astype('category'))
    return adata

EC_SUBTYPE_PALETTE = {
    'Capillary': '#E64B35',
    'Arterial': '#F39B7F',
    'Venous': '#4DBBD5',
    'Lymphatic': '#00A087',
    'LEC': '#00A087',
    'Endocardial': '#8491B4',
    'Endocardial/Epicardial': '#7E6148',
    'Epicardial': '#E18727',
    'Other': '#CCCCCC',
}

# Condition colours, the same in Human, PAB and TAC: control #4292C6 (blue), disease #E64B35 (red).
CONDITION_PALETTE = {
    'Sham': '#4292C6',
    'PAB': '#E64B35',
    'Disease': '#E64B35',
    'TAC': '#E64B35',
    'Preserved': '#4292C6',
    'Reduced': '#E64B35',
    'Control': '#4292C6',
}

# Dataset colours: one colour for Human, PAB and TAC (#4292C6, the control colour). They are used in
#   bar charts that show one dataset per panel and no control/disease contrast, so one colour is enough.
MODEL_COLORS = {
    'Human': '#4292C6',
    'PAB': '#4292C6',
    'TAC': '#4292C6',
}

EC_HIGHLIGHT = '#E31A1C'
OTHER_COLOR = '#B0B0B0'

# Short cell type names (for bar charts)
SHORT_CELLTYPE = {
    'Cardiomyocytes': 'CM',
    'Endothelial Cells': 'EC',
    'Fibroblasts': 'FB',
    'Lymphatic Endothelial Cells': 'LEC',
    'Lymphoid Immune Cells': 'Lymphoid',
    'Myeloid Immune Cells': 'Myeloid',
    'Neuronal Cells': 'Neuron',
    'Pericytes': 'PC',
    'Smooth Muscle Cells': 'SMC',
    'Adipocytes': 'Adipo',
    'Endocardial/Epicardial Cells': 'Endo/Epi',
}


# ══════════════════════════════════════════════════════════
# Style setup
# ══════════════════════════════════════════════════════════

def setup_publication_style():
    """Set matplotlib rcParams for the figures (Arial, 7-9 pt, TrueType embedding)."""
    plt.rcParams.update({
        'font.family': 'Arial',
        'font.size': 8,
        'axes.titlesize': 9,
        'axes.titleweight': 'bold',
        'axes.labelsize': 8,
        'xtick.labelsize': 7,
        'ytick.labelsize': 7,
        'legend.fontsize': 7,
        'figure.dpi': 150,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.05,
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
    """Check Arial is available in matplotlib."""
    available = {f.name for f in fm.fontManager.ttflist}
    if 'Arial' not in available:
        print("WARNING: Arial not found. Available sans-serif fonts:")
        sans = sorted(f for f in available if 'sans' in f.lower() or 'arial' in f.lower() or 'helv' in f.lower())
        for f in sans[:10]:
            print(f"  {f}")
        print("Falling back to Helvetica or DejaVu Sans")
        if 'Helvetica' in available:
            plt.rcParams['font.family'] = 'Helvetica'
        else:
            plt.rcParams['font.family'] = 'DejaVu Sans'
    else:
        print("Font check: Arial OK")


# ══════════════════════════════════════════════════════════
# Panel label helper
# ══════════════════════════════════════════════════════════

def add_panel_label(ax, label, x=-0.08, y=1.06):
    """Add bold uppercase panel label (A, B, C...) to top-left of axes."""
    ax.text(x, y, label, transform=ax.transAxes,
            fontsize=PANEL_LABEL_SIZE, fontweight=PANEL_LABEL_WEIGHT,
            fontfamily='Arial', va='bottom', ha='left')


def create_placeholder(ax, text, label):
    """Create placeholder panel for manual illustration (BioRender/Illustrator)."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.add_patch(plt.Rectangle((0.02, 0.02), 0.96, 0.96,
                                linewidth=1.5, edgecolor='#999999',
                                facecolor='#F5F5F5', linestyle='--',
                                transform=ax.transAxes))
    ax.text(0.5, 0.5, text, transform=ax.transAxes,
            fontsize=8, va='center', ha='center', color='#666666',
            style='italic', linespacing=1.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    add_panel_label(ax, label)


# ══════════════════════════════════════════════════════════
# h5ad I/O
# ══════════════════════════════════════════════════════════

def read_h5ad_safe(path):
    """Read an h5ad file after deleting the datasets whose encoding-type is 'null' (on a temporary copy)."""
    import scanpy as sc
    tmp = tempfile.mktemp(suffix='.h5ad')
    shutil.copy2(path, tmp)
    try:
        with h5py.File(tmp, 'a') as f:
            def fix_nulls(group):
                for key in list(group.keys()):
                    item = group[key]
                    if isinstance(item, h5py.Dataset):
                        enc = dict(item.attrs).get('encoding-type', None)
                        if enc is not None:
                            enc_str = enc.decode() if isinstance(enc, bytes) else str(enc)
                            if enc_str == 'null':
                                del group[key]
                    elif isinstance(item, h5py.Group):
                        fix_nulls(item)
            fix_nulls(f)
        return sc.read_h5ad(tmp)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


# ══════════════════════════════════════════════════════════
# Gene module I/O
# ══════════════════════════════════════════════════════════

def load_gene_module(name):
    """Load gene list from bulk_RNAseq gene_modules/{name}.txt."""
    path = os.path.join(BULK_MODULES, f'{name}.txt')
    with open(path) as f:
        return set(line.strip() for line in f if line.strip())


# ══════════════════════════════════════════════════════════
# Save & verify
# ══════════════════════════════════════════════════════════

def save_figure(fig, path, dpi=300):
    """Save figure as PDF and print file info."""
    # Final check of the AHA minimum font size in figures (8 pt): scanpy dotplot/matrixplot ignore
    # rcParams and set their own sizes (6.7 pt was measured), so small text is raised here, just
    # before saving.
    try:
        from figure_style import enforce_min_font
        enforce_min_font(fig)
    except Exception as exc:      # without figure_style, save without this check
        print(f"  (enforce_min_font skipped: {exc})")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches='tight', pad_inches=0.05)
    size_mb = os.path.getsize(path) / 1e6
    w_in, h_in = fig.get_size_inches()
    print(f"\nSaved: {path}")
    print(f"  Size: {size_mb:.2f} MB {'OK' if size_mb < 10 else 'WARNING: >10MB'}")
    print(f"  Dimensions: {w_in:.2f} x {h_in:.2f} in ({w_in*25.4:.0f} x {h_in*25.4:.0f} mm)")
    if h_in * 25.4 > 235:
        print(f"  WARNING: Height {h_in*25.4:.0f}mm exceeds 235mm max")
    plt.close(fig)
    return path


def verify_figure(pdf_path):
    """Post-generation verification checklist."""
    import subprocess
    print(f"\n{'='*50}")
    print(f"Verification: {os.path.basename(pdf_path)}")
    print(f"{'='*50}")

    size_mb = os.path.getsize(pdf_path) / 1e6
    print(f"  File size: {size_mb:.2f} MB — {'PASS' if size_mb < 10 else 'FAIL (>10MB)'}")

    try:
        info = subprocess.check_output(['pdfinfo', pdf_path], text=True, stderr=subprocess.DEVNULL)
        for line in info.split('\n'):
            if 'Page size' in line:
                print(f"  {line.strip()}")
    except (FileNotFoundError, subprocess.CalledProcessError):
        print("  pdfinfo not available")

    try:
        fonts = subprocess.check_output(['pdffonts', pdf_path], text=True, stderr=subprocess.DEVNULL)
        has_arial = 'Arial' in fonts or 'ARIAL' in fonts
        has_type3 = 'Type 3' in fonts
        print(f"  Arial embedded: {'PASS' if has_arial else 'CHECK (may use subset name)'}")
        print(f"  No Type3 fonts: {'PASS' if not has_type3 else 'FAIL'}")
    except (FileNotFoundError, subprocess.CalledProcessError):
        print("  pdffonts not available")

    print(f"{'='*50}\n")


# ══════════════════════════════════════════════════════════
# Stat annotation helpers
# ══════════════════════════════════════════════════════════

def format_pvalue(p):
    """Format p-value for figure annotation.

    AHA style: P is an italic capital, in the text and in figures.
    The mathtext has no `_` or `^`, so figure_style.enforce_min_font does not raise it to the
    10-pt mathtext base; it stays at 8 pt.
    """
    P = r'$\it{P}$'
    if p < 0.001:
        return f'{P} < 0.001'
    elif p < 0.05:
        return f'{P} = {p:.3f}'
    else:
        return f'{P} = {p:.2f}'


def add_stat_annotation(ax, x1, x2, y, p, h=0.02):
    """Add significance bracket between two x positions."""
    ax.plot([x1, x1, x2, x2], [y, y+h, y+h, y], lw=0.8, color='black')
    ax.text((x1+x2)/2, y+h, format_pvalue(p),
            ha='center', va='bottom', fontsize=8)  # AHA minimum font size in figures: 8 pt


# ══════════════════════════════════════════════════════════
# Standalone test
# ══════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("Nb14_utils self-test")
    print("=" * 50)

    setup_publication_style()
    print(f"\nFont family: {plt.rcParams['font.family']}")
    print(f"pdf.fonttype: {plt.rcParams['pdf.fonttype']}")
    print(f"Full width: {FULL_WIDTH_IN} in = {FULL_WIDTH_IN*25.4:.0f} mm")
    print(f"Max height: {MAX_HEIGHT_IN} in = {MAX_HEIGHT_IN*25.4:.0f} mm")

    print("\nPath checks:")
    paths_to_check = [
        ('BASE', BASE),
        ('H5AD_03', H5AD_03),
        ('SCREENING', SCREENING),
        ('BULK_MODULES', BULK_MODULES),
        ('FIGDIR', FIGDIR),
    ]
    for name, p in paths_to_check:
        exists = os.path.isdir(p)
        print(f"  {name}: {'OK' if exists else 'MISSING'} — {p}")

    print("\nGene module check:")
    try:
        cc = load_gene_module('CausalCore_KD142_positive')
        print(f"  CausalCore_KD142_positive: {len(cc)} genes — {'OK (142)' if len(cc) == 142 else 'UNEXPECTED'}")
    except FileNotFoundError as e:
        print(f"  {e}")

    print("\nSelf-test complete.")
