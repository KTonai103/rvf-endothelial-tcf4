#!/usr/bin/env python3
"""QA — matplotlib pre-render text overlap + frame-clipping detection.

A layout check only: it reports defects and writes a log, and does not change the figure or any
result. In this release it is called by 03_downstream/M8b_EndoMT_panel_Vascular.py (Supplemental
Figure S7). Run this file directly for a self-test: python common/qa_figure_overlap.py

Usage from any Figure script:

    from qa_figure_overlap import verify_no_text_overlap

    fig, ax = plt.subplots(...)
    # ... draw figure ...
    verify_no_text_overlap(
        fig,
        fig_name="Fig4D_Vascular_PAPI_scatter",
        tolerance_px=2,
        log_dir=BASE / "figures_qa",
    )
    fig.savefig(...)

The check runs against the *current canvas state* (before savefig).

It catches two kinds of layout defect:

  (1) text-vs-text overlap — pairs of visible Text/Annotation artists whose
      bbox intersection in display pixels exceeds tolerance_px².

  (2) text-vs-frame clipping — body text (annotations / ax.text() / data
      labels) whose bbox extends OUTSIDE the parent axes' inner rectangle
      by more than tolerance_px². This catches the case where an offset
      label is shoved past the y-axis spine or the title rectangle and
      sits on top of the plot frame.

Returns: list of overlap triples. Empty if clean.
Writes:  ``{log_dir}/_overlap_log/{fig_name}_overlap.csv``.

Skipped by design (high false-positive surface):
  - Text artists inside a Legend (matplotlib lays them out itself).
  - Empty / whitespace-only text.
  - Pairs of consecutive tick labels on the SAME axis.
  - tick / xlabel / ylabel / title — these are ALLOWED to live outside the
    inner axes rectangle by design; only ``body`` kind is checked for
    frame clipping.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable
import csv

import matplotlib
from matplotlib.text import Text, Annotation
from matplotlib.legend import Legend


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _is_inside_legend(artist) -> bool:
    """Walk up the artist parent chain; return True if any ancestor is a Legend."""
    parent = getattr(artist, "axes", None)
    # The matplotlib Text artists inside a legend have a chain
    # text -> offsetbox -> ... -> Legend (the parent of legend lives on the axes).
    cur = artist
    for _ in range(8):  # bound the climb so we never loop
        cur = getattr(cur, "_parent", None) or getattr(cur, "figure", None)
        if cur is None:
            break
        if isinstance(cur, Legend):
            return True
    # Fallback: check the legend objects on every axes and their children.
    ax = getattr(artist, "axes", None)
    if ax is None:
        return False
    leg = ax.get_legend()
    if leg is None:
        return False
    for child in leg.get_children():
        if artist is child:
            return True
        # legend internals nest 1-2 levels of offsetbox; cheap recursive scan
        try:
            for sub in child.get_children():
                if artist is sub:
                    return True
                for subsub in sub.get_children():
                    if artist is subsub:
                        return True
        except AttributeError:
            continue
    return False


def _short(s: str, n: int = 30) -> str:
    s = s.replace("\n", " ").strip()
    return s if len(s) <= n else s[: n - 1] + "…"


def _bbox_area(b) -> float:
    return max(0.0, b.x1 - b.x0) * max(0.0, b.y1 - b.y0)


def _intersection_area(a, b) -> float:
    dx = max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0))
    dy = max(0.0, min(a.y1, b.y1) - max(a.y0, b.y0))
    return dx * dy


def _iter_text_artists(fig) -> Iterable[tuple[str, "matplotlib.transforms.Bbox", str]]:
    """Yield (label, bbox, kind) for every text artist in the figure.

    ``kind`` is one of: ``"body"`` (regular Text/Annotation in an Axes),
    ``"tick"``, ``"axlabel"`` (xlabel/ylabel/title), ``"suptitle"``.
    """
    fig.canvas.draw()  # populate bboxes
    renderer = fig.canvas.get_renderer()

    for ax_idx, ax in enumerate(fig.get_axes()):
        # Direct children of the Axes (annotations, ax.text(), violin labels…).
        # Exclude well-known label/title artists; we yield those separately below.
        builtin_text_artists = {id(ax.title), id(ax.xaxis.label), id(ax.yaxis.label)}
        for art in ax.get_children():
            if not isinstance(art, (Text, Annotation)):
                continue
            if id(art) in builtin_text_artists:
                continue
            if not art.get_visible():
                continue
            s = art.get_text()
            if not s or not s.strip():
                continue
            if _is_inside_legend(art):
                continue
            try:
                bbox = art.get_window_extent(renderer=renderer)
            except (RuntimeError, ValueError):
                continue
            if _bbox_area(bbox) <= 0:
                continue
            yield (f"ax{ax_idx}:body:{_short(s)!r}", bbox, "body")

        # Tick labels (visible only).
        for axis_name, getter in (("x", ax.get_xticklabels), ("y", ax.get_yticklabels)):
            for tick_idx, tl in enumerate(getter()):
                if not tl.get_visible():
                    continue
                s = tl.get_text()
                if not s.strip():
                    continue
                try:
                    bbox = tl.get_window_extent(renderer=renderer)
                except (RuntimeError, ValueError):
                    continue
                if _bbox_area(bbox) <= 0:
                    continue
                yield (
                    f"ax{ax_idx}:tick_{axis_name}{tick_idx}:{_short(s, 20)!r}",
                    bbox,
                    f"tick_{axis_name}",
                )

        # Axis labels and title.
        for label_kind, axis_text in (
            ("xlabel", ax.xaxis.label),
            ("ylabel", ax.yaxis.label),
            ("title", ax.title),
        ):
            s = axis_text.get_text()
            if not s or not s.strip():
                continue
            try:
                bbox = axis_text.get_window_extent(renderer=renderer)
            except (RuntimeError, ValueError):
                continue
            if _bbox_area(bbox) <= 0:
                continue
            yield (f"ax{ax_idx}:{label_kind}:{_short(s)!r}", bbox, "axlabel")

    if getattr(fig, "_suptitle", None) is not None:
        s = fig._suptitle.get_text()
        if s and s.strip():
            try:
                bbox = fig._suptitle.get_window_extent(renderer=renderer)
                if _bbox_area(bbox) > 0:
                    yield (f"suptitle:{_short(s)!r}", bbox, "suptitle")
            except (RuntimeError, ValueError):
                pass


def _is_adjacent_tick_pair(la: str, lb: str, ka: str, kb: str) -> bool:
    """True if both labels are consecutive tick labels on the same axis."""
    if not (ka.startswith("tick_") and kb.startswith("tick_") and ka == kb):
        return False
    # extract axes index and tick index from labels of form 'ax{idx}:tick_x{tidx}:…'
    try:
        ax_a, mid_a, _ = la.split(":", 2)
        ax_b, mid_b, _ = lb.split(":", 2)
    except ValueError:
        return False
    if ax_a != ax_b:
        return False
    # mid_x = 'tick_x12' or 'tick_y3'
    try:
        i_a = int("".join(c for c in mid_a if c.isdigit() and mid_a.index(c) > mid_a.index("k")))
    except ValueError:
        return False
    try:
        i_b = int("".join(c for c in mid_b if c.isdigit() and mid_b.index(c) > mid_b.index("k")))
    except ValueError:
        return False
    return abs(i_a - i_b) == 1


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _iter_axes_inner_bboxes(fig):
    """Yield (ax_idx, inner_bbox) for every Axes. The inner bbox is the
    rectangle defined by the four spines (i.e. the data area)."""
    renderer = fig.canvas.get_renderer()
    for ax_idx, ax in enumerate(fig.get_axes()):
        try:
            bbox = ax.get_window_extent(renderer=renderer)
            if _bbox_area(bbox) > 0:
                yield ax_idx, bbox
        except (RuntimeError, ValueError):
            continue


def _outside_area(text_bbox, ax_bbox) -> float:
    """How many display px² of ``text_bbox`` fall OUTSIDE ``ax_bbox``."""
    text_area = _bbox_area(text_bbox)
    if text_area <= 0:
        return 0.0
    inter = _intersection_area(text_bbox, ax_bbox)
    return max(0.0, text_area - inter)


def verify_no_text_overlap(
    fig,
    fig_name: str,
    tolerance_px: float = 2.0,
    log_dir: Path | str | None = None,
    quiet: bool = False,
) -> list[tuple[str, str, float]]:
    """Detect text-vs-text overlap AND text-vs-frame clipping in ``fig``.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    fig_name : str
        Used for log filenames and console messages. Typically the PDF stem.
    tolerance_px : float
        Pairs whose bbox intersection (or out-of-frame area) is
        ≤ tolerance_px² are ignored. Default 2 px (= 4 px² area).
    log_dir : Path | str | None
        If given, a CSV at ``{log_dir}/_overlap_log/{fig_name}_overlap.csv``
        is always written (header-only when no defects).
    quiet : bool
        Suppress stdout WARN lines (still writes the CSV).

    Returns
    -------
    list[(text_a, text_b_or_frame, area_px2)]
        Empty when figure is clean. ``text_b_or_frame`` of the form
        ``"ax{idx}:frame"`` indicates a frame-clipping defect rather than a
        text-vs-text overlap.
    """
    items = list(_iter_text_artists(fig))
    defects: list[tuple[str, str, float]] = []
    tol_area = tolerance_px ** 2

    # (1) text-vs-text
    for i, (la, ba, ka) in enumerate(items):
        for lb, bb, kb in items[i + 1:]:
            area = _intersection_area(ba, bb)
            if area <= tol_area:
                continue
            if _is_adjacent_tick_pair(la, lb, ka, kb):
                continue
            defects.append((la, lb, area))

    # (2) text-vs-frame: body annotations must stay inside their axes' rectangle.
    ax_bboxes = dict(_iter_axes_inner_bboxes(fig))
    for la, ba, ka in items:
        if ka != "body":
            continue
        # Determine which axes this body artist belongs to.
        try:
            ax_idx_str = la.split(":", 1)[0]  # "ax{idx}"
            ax_idx = int(ax_idx_str[2:])
        except (ValueError, IndexError):
            continue
        ax_bbox = ax_bboxes.get(ax_idx)
        if ax_bbox is None:
            continue
        outside = _outside_area(ba, ax_bbox)
        if outside > tol_area:
            defects.append((la, f"ax{ax_idx}:frame", outside))

    if defects and not quiet:
        n_frame = sum(1 for _, b, _ in defects if b.endswith(":frame"))
        n_text = len(defects) - n_frame
        print(f"  [QA WARN] {fig_name}: {n_text} text-overlap + {n_frame} frame-clip defect(s)")
        for la, lb, area in defects[:5]:
            kind = "FRAME" if lb.endswith(":frame") else "TEXT"
            print(f"    - [{kind}] {la}  ⟷  {lb}  ({area:.0f} px²)")
        if len(defects) > 5:
            print(f"    - … ({len(defects) - 5} more in CSV)")
    elif not quiet:
        print(f"  [QA OK]   {fig_name}: no text overlaps, no frame clipping")

    if log_dir is not None:
        log_dir = Path(log_dir) / "_overlap_log"
        log_dir.mkdir(parents=True, exist_ok=True)
        out = log_dir / f"{fig_name}_overlap.csv"
        with open(out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["fig_name", "text_a", "text_b_or_frame", "area_px2"])
            for la, lb, area in defects:
                w.writerow([fig_name, la, lb, f"{area:.2f}"])

    return defects


# ---------------------------------------------------------------------------
# Self-test (run this file directly)
# ---------------------------------------------------------------------------

def _self_test() -> None:
    """Render three figures (clean / text-overlap / frame-clip) and report."""
    import matplotlib.pyplot as plt
    import numpy as np

    print("[self-test] qa_figure_overlap.py")

    # --- Clean case ---
    fig, ax = plt.subplots(figsize=(3, 2.5))
    ax.scatter(np.arange(10), np.arange(10))
    ax.set_xlabel("x label", fontsize=8)
    ax.set_ylabel("y label", fontsize=8)
    ax.set_title("clean", fontsize=9)
    out = verify_no_text_overlap(fig, fig_name="selftest_clean", tolerance_px=2)
    plt.close(fig)
    assert out == [], f"clean case should have 0 defects, got {len(out)}"

    # --- Text-vs-text overlap ---
    fig, ax = plt.subplots(figsize=(3, 2.5))
    ax.set_xlabel("x label", fontsize=8)
    ax.annotate("BIG OVERLAPPING TEXT", xy=(0.5, 0.5), xytext=(0.5, -0.15),
                xycoords="axes fraction", textcoords="axes fraction",
                fontsize=14, ha="center", va="center")
    out = verify_no_text_overlap(fig, fig_name="selftest_text_overlap", tolerance_px=2)
    plt.close(fig)
    assert any(not b.endswith(":frame") for _, b, _ in out), \
        f"text-vs-text case should flag a text pair, got {out}"

    # --- Text-vs-frame clip: annotation pushed outside the axes rectangle ---
    fig, ax = plt.subplots(figsize=(3, 2.5))
    ax.scatter([0.5], [0.5])
    # ax.text in axes coords (0, 0.5) drops the text bbox just inside (or
    # straddling) the left spine. We push the text way to the left so its
    # bbox sits on top of the y-axis spine.
    ax.text(-0.05, 0.5, "OUTSIDE", transform=ax.transAxes,
            fontsize=12, ha="center", va="center")
    out = verify_no_text_overlap(fig, fig_name="selftest_frame_clip", tolerance_px=2)
    plt.close(fig)
    assert any(b.endswith(":frame") for _, b, _ in out), \
        f"frame-clip case should flag a frame defect, got {out}"

    print("[self-test] OK — clean=0; text-overlap flagged; frame-clip flagged")


if __name__ == "__main__":
    _self_test()
