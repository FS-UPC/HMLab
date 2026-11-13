#!/usr/bin/env python3
"""
make_fig_architecture.py — generates Figure 3 of the HMLab SoftwareX article:
a sketch of the software architecture (v1.1: adds the uncertainty engine).

Run with (from the repository root):
    python figures/make_fig_architecture.py            # writes to figures/output/
    python figures/make_fig_architecture.py OUT_DIR

Writes ``fig_architecture.pdf`` (vector, for LaTeX) and ``fig_architecture.png``
(raster preview).

The drawing uses a 0-100 coordinate system in both directions, so the block
positions below read as percentages of the figure.  After drawing, the script
measures every label and reports any that is wider than the box holding it, so
edits that break the layout fail loudly instead of silently overlapping.

Only matplotlib is required:
    pip install matplotlib
"""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# ── Figure size (inches). The other article figures are ~7 in wide. ───────────
FIG_W, FIG_H = 6.6, 4.9

# ── Palette: (fill, edge/text) ────────────────────────────────────────────────
PALETTE = {
    "input":  ("#E7F0F7", "#3E6E96"),
    "entry":  ("#2F4858", "#2F4858"),   # dark block, white text
    "tab":    ("#DFEDE3", "#3F7D5B"),
    "engine": ("#FBF1DC", "#B08829"),
    "state":  ("#ECE6F2", "#6E579B"),
    "output": ("#F0F0F0", "#666666"),
}
BAND, BAND_EDGE = "#FAFAFA", "#CCCCCC"

FS_BLOCK = 8.6        # default block title
FS_TAB   = 8.2        # tab titles (five boxes in one row: less room)
FS_SUB   = 6.6        # block sub-label
FS_BAND  = 8.0        # band (layer) label
FS_NOTE  = 7.4        # arrow annotation

L, R = 4.0, 96.0      # left / right margin of the bands
_LABELS = []          # (text artist, (box_x, box_w)) for the fit check


def block(ax, x, y, w, h, title, sub=None, kind="tab", mono=True, fs=None,
          sub_mono=False):
    """Draw one rounded module box with a title and optional sub-label."""
    fill, edge = PALETTE[kind]
    dark = kind == "entry"
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=1.1",
        facecolor=fill, edgecolor=edge, linewidth=1.0, zorder=3))
    tcol = "white" if dark else edge
    ty = y + h / 2 + (1.5 if sub else 0)
    _LABELS.append((ax.text(
        x + w / 2, ty, title, ha="center", va="center",
        fontsize=fs or FS_BLOCK, color=tcol, zorder=4,
        family="monospace" if mono else "sans-serif",
        fontweight="bold" if dark else "normal"), (x, w)))
    if sub:
        _LABELS.append((ax.text(
            x + w / 2, y + h / 2 - 2.4, sub, ha="center", va="center",
            fontsize=FS_SUB, color=tcol, zorder=4,
            family="monospace" if sub_mono else "sans-serif"), (x, w)))


def band(ax, y, h, label):
    """Background band spanning the figure, with a rotated layer label."""
    ax.add_patch(FancyBboxPatch(
        (L, y), R - L, h, boxstyle="round,pad=0,rounding_size=1.0",
        facecolor=BAND, edgecolor=BAND_EDGE, linewidth=0.6,
        linestyle=(0, (4, 2)), zorder=1))
    ax.text(L - 1.5, y + h / 2, label, ha="right", va="center",
            fontsize=FS_BAND, color="#555555", family="sans-serif",
            rotation=90, linespacing=0.95)


def arrow(ax, x1, y1, x2, y2, two_way=False, color="#555555", lw=1.0):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle="<|-|>" if two_way else "-|>",
        mutation_scale=8, linewidth=lw, color=color,
        shrinkA=0, shrinkB=0, zorder=2))


def row(n, width_frac=1.0, gap=2.0):
    """x positions for *n* equal boxes spread between L and R. Returns (xs, w)."""
    span = (R - L) * width_frac
    x0 = L + ((R - L) - span) / 2
    w = (span - gap * (n - 1)) / n
    return [x0 + i * (w + gap) for i in range(n)], w


fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

# ── Layer 1 — input ───────────────────────────────────────────────────────────
band(ax, 87.0, 12.0, "Input")
xs, w = row(3, gap=3.0)
block(ax, xs[0], 88.5, w, 8.5, "Folder  /  ZIP", "user-selected data source",
      kind="input", mono=False)
block(ax, xs[1], 88.5, w, 8.5, "Mode 1 — *.csv", "one XRF report per point",
      kind="input")
block(ax, xs[2], 88.5, w, 8.5, "Mode 2 — *.xlsx", "one workbook per series",
      kind="input")

# ── Layer 2 — entry point ─────────────────────────────────────────────────────
arrow(ax, 50, 87.0, 50, 81.2)
block(ax, 30, 72.0, 40, 9.0, "app.py",
      "Streamlit entry point · tab dispatch", kind="entry")

# ── Layer 3 — presentation tabs ───────────────────────────────────────────────
arrow(ax, 50, 72.0, 50, 67.5)
ax.text(51.2, 69.7, "dispatch", ha="left", va="center",
        fontsize=FS_NOTE, color="#555555", style="italic")

band(ax, 56.0, 11.0, "Presentation\ntabs/")
tabs = [("kinetics.py", "Kinetics"), ("isotherms.py", "Isotherms"),
        ("indicators.py", "Indicators"), ("download.py", "Download"),
        ("help.py", "Help")]
xs, w = row(5, gap=1.8)
for x, (mod, lbl) in zip(xs, tabs):
    # tab name as the headline, module file underneath: reads better than the
    # bare filename and leaves room for the longest label ("Indicators")
    block(ax, x, 57.5, w, 8.0, lbl, mod, kind="tab", mono=False,
          fs=FS_TAB, sub_mono=True)

# ── Layer 4 — shared engines ──────────────────────────────────────────────────
# Every tab may call every engine, so a per-column arrow would wrongly suggest
# a one-to-one tab/engine mapping; one link between the layers is drawn instead.
arrow(ax, 50, 51.0, 50, 56.0, two_way=True, color="#8A8A8A", lw=1.0)
ax.text(51.6, 53.5, "every tab may call every engine", ha="left", va="center",
        fontsize=FS_NOTE, color="#666666", style="italic")

band(ax, 29.0, 22.0, "Shared\nengines")
engines = [("utils.py",       "parsers · models"),
           ("mode2.py",       "Mode 2 reader"),
           ("units.py",       "IUPAC · bases · z_eff"),
           ("uncertainty.py", "SE · AICc/BIC · CI"),
           ("indicators.py",  "competition L1–L3"),
           ("plots.py",       "+ indicator_plots.py"),
           ("exports.py",     "TXT · CSV exports")]
xs, w = row(4, gap=1.8)
for i, (mod, sub) in enumerate(engines[:4]):
    block(ax, xs[i], 40.5, w, 8.5, mod, sub, kind="engine", fs=FS_TAB)
xs3 = [xs[0] + (w + 1.8) / 2 + k * (w + 1.8) for k in range(3)]
for x, (mod, sub) in zip(xs3, engines[4:]):
    block(ax, x, 30.8, w, 8.5, mod, sub, kind="engine", fs=FS_TAB)

# ── Layer 5 — session state ───────────────────────────────────────────────────
arrow(ax, 50, 29.0, 50, 24.2)
block(ax, 13, 15.0, 66, 9.0, "st.session_state",
      "fits, SEs and bootstrap draws on the mass basis  ·  active basis", kind="state")
ax.text(80.5, 19.5, "shared across\nall modules", ha="left", va="center",
        fontsize=FS_NOTE, color="#6E579B", style="italic", linespacing=1.15)

# ── Layer 6 — output ──────────────────────────────────────────────────────────
arrow(ax, 50, 15.0, 50, 10.7)
xs, w = row(3, width_frac=0.92, gap=3.0)
block(ax, xs[0], 1.8, w, 8.8, "Interactive figures", "Plotly, in-browser",
      kind="output", mono=False)
block(ax, xs[1], 1.8, w, 8.8, "TXT report", "all three bases",
      kind="output", mono=False)
block(ax, xs[2], 1.8, w, 8.8, "CSV tables", "one set per basis",
      kind="output", mono=False)

# ── Fit check ─────────────────────────────────────────────────────────────────
fig.canvas.draw()
rend = fig.canvas.get_renderer()
ax_w = ax.get_window_extent().width
bad = []
for txt, (bx, bw) in _LABELS:
    wu = txt.get_window_extent(rend).width / ax_w * 100.0
    if wu > bw - 1.0:
        bad.append(f"{txt.get_text()!r}: {wu:.1f} units wide, box allows {bw - 1.0:.1f}")
if bad:
    print("WARNING - label wider than its box:")
    for b in bad:
        print("   ", b)
else:
    print("label fit check: all labels fit inside their boxes")

import os, sys
_out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(_out, exist_ok=True)
fig.savefig(os.path.join(_out, "fig_architecture.pdf"), bbox_inches="tight", pad_inches=0.02)
fig.savefig(os.path.join(_out, "fig_architecture.png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
print("wrote fig_architecture.pdf and fig_architecture.png")
