"""Fig. 2a-c schematics, drawn as vector graphics at final size.

2a (DMS workflow) and 2b (the three NMD rules) follow the redrawn versions in
manuscript/figures/Fig2/Fig2{a,b}_updated.pdf, which exist only as flattened
bitmaps; 2c follows manuscript/figures/drawio/PE.drawio. The library sizes in
2b and 2c are the sequenced libraries before filtering, counted from the raw
DMS tables in data/raw/DMS/.

Usage: python -m NMD.manuscript.PE.dms_schematics
"""

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Ellipse, FancyBboxPatch, Polygon, Rectangle, Wedge

from NMD.config import PROCESSED_DATA_DIR, RAW_DATA_DIR
from NMD.manuscript import figstyle

NAVY = "#0a2170"  # exons (2b)
INK = "#1a2848"  # outlines and headings (2a)
GREY_TEXT = "#485068"
PINK = "#f0a0a0"
SALMON = "#e0605a"
LIBRARY = "#f6bd2a"  # 2c library region
ARC_COLORS = ["#8fd98a", "#40c098", "#20a8b0", "#3a8fd8", "#4868e0"]
WAVE_COLORS = ["#40c098", "#4868e0"]


# --------------------------------------------------------------------------- data

def library_counts() -> dict:
    """PTC counts of the three DMS libraries as sequenced (before filtering) and as analysed."""
    raw_pe = pd.read_csv(RAW_DATA_DIR / "DMS" / "PE.csv")
    raw_le = pd.read_csv(RAW_DATA_DIR / "DMS" / "LE.csv")
    raw_sp = pd.read_csv(RAW_DATA_DIR / "DMS" / "SP.csv", usecols=["gene", "wild_type"])
    raw_sp = raw_sp[raw_sp["wild_type"] == "no"]  # one wild-type row per gene is not a PTC
    pe = pd.read_csv(PROCESSED_DATA_DIR / "DMS_PE" / "fitness.csv")
    le = pd.read_csv(PROCESSED_DATA_DIR / "DMS_LE" / "fitness.csv")
    sp = pd.read_csv(PROCESSED_DATA_DIR / "DMS_SP" / "fitness.csv", usecols=["gene"])
    return {
        "pe_total": len(raw_pe),
        "pe_genes": raw_pe["gene"].nunique(),
        "pe_per_gene": raw_pe["gene"].value_counts().to_dict(),
        "le_total": len(raw_le),
        "le_lengths": raw_le["exon_length"].nunique(),
        "sp_total": len(raw_sp),
        "sp_genes": raw_sp["gene"].nunique(),
        "analysed": {
            "pe_total": len(pe), "pe_per_gene": pe["gene"].value_counts().to_dict(),
            "le_total": len(le), "le_lengths": le["exon_length"].nunique(),
            "sp_total": len(sp), "sp_genes": sp["gene"].nunique(),
        },
    }


# ---------------------------------------------------------------------- drawing

def _canvas(panel: str):
    """Full-bleed axes in mm coordinates (origin bottom-left)."""
    figstyle.apply()
    w_in, h_in = figstyle.panel_size("Fig2", panel)
    fig = plt.figure(figsize=(w_in, h_in))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w_in / figstyle.MM)
    ax.set_ylim(0, h_in / figstyle.MM)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def _exon(ax, x0, x1, y, h, face=NAVY, edge=NAVY, gradient=None, lw=0.5):
    """Rounded exon box; `gradient` = (left colour, right colour, start fraction)."""
    box = FancyBboxPatch(
        (x0, y - h / 2), x1 - x0, h, boxstyle="round,pad=0,rounding_size=0.5",
        facecolor=face if gradient is None else "none", edgecolor=edge, linewidth=lw, zorder=3,
    )
    ax.add_patch(box)
    if gradient is not None:
        left, right, start = gradient
        cmap = LinearSegmentedColormap.from_list("g", [to_rgb(left), to_rgb(right)])
        n = 90
        edges = np.linspace(x0, x1, n + 1)
        for i in range(n):
            frac = (i + 0.5) / n
            t = 0 if frac < start else (frac - start) / (1 - start)
            strip = Rectangle(
                (edges[i], y - h / 2), 2 * (edges[i + 1] - edges[i]), h,  # overlap hides seams
                facecolor=cmap(t), edgecolor="none", linewidth=0, zorder=2,
            )
            strip.set_clip_path(box)
            ax.add_patch(strip)


def _intron(ax, x0, x1, y, h_top, color="0.25"):
    ax.plot([x0, (x0 + x1) / 2, x1], [y, h_top, y], ls=(0, (1.6, 1.2)), lw=0.45, color=color, zorder=1)


def _tick(ax, x, y_box_top, y_top, label, size=figstyle.SMALL_PT):
    ax.plot([x, x], [y_box_top, y_top], color="0.1", lw=0.5, zorder=1)
    ax.text(x, y_top + 0.5, label, ha="center", va="bottom", fontsize=size)


def _bracket(ax, x0, x1, y, label):
    ax.plot([x0, x0, x1, x1], [y + 0.8, y, y, y + 0.8], color="0.55", lw=0.6)
    ax.text((x0 + x1) / 2, y - 0.8, label, ha="center", va="top", fontsize=figstyle.BASE_PT,
            fontweight="bold", color=INK)


def _arrow(ax, x0, x1, y):
    ax.annotate("", xy=(x1, y), xytext=(x0, y),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.7, mutation_scale=5))


def _plasmid(ax, x, y, theta1, theta2, color, r=3.1):
    ring = 0.7
    for radius in (r, r - ring):
        ax.add_patch(plt.Circle((x, y), radius, fill=False, edgecolor=INK, lw=0.7, zorder=3))
    ax.add_patch(Wedge((x, y), r, theta1, theta2, width=ring, facecolor=color, edgecolor="none", zorder=2))


def draw_a():
    """DMS workflow: input plasmid library -> HeLa cells -> output RNA library."""
    fig, ax = _canvas("a")
    head_y = 27.5
    for x, text in [(30, "Input library (DNA)"), (90, "HeLa cells"), (150, "Output library (RNA)")]:
        ax.text(x, head_y, text, ha="center", va="center", fontsize=figstyle.TITLE_PT,
                fontweight="bold", color=INK)

    # input plasmids
    plasmids = [(20.5, 18.5, 95, 165), (30, 18.5, -5, 55), (39.5, 18.5, -35, 30),
                (25.2, 11, 155, 225), (34.8, 11, 285, 345)]
    for (x, y, t1, t2), color in zip(plasmids, ARC_COLORS):
        _plasmid(ax, x, y, t1, t2, color)
    _bracket(ax, 16.5, 43.5, 5.5, "NGS")

    _arrow(ax, 50, 70, 15)

    # culture dish with cells
    cx, top, depth, w, h = 90, 17.0, 2.6, 21, 6.0
    side = Polygon(
        [(cx - w / 2, top), (cx - w / 2, top - depth)]
        + [(cx + w / 2 * np.cos(t), top - depth + h / 2 * np.sin(t)) for t in np.linspace(np.pi, 2 * np.pi, 60)]
        + [(cx + w / 2, top)],
        closed=True, facecolor="#e0e8f0", edgecolor=INK, lw=0.6, zorder=2,
    )
    ax.add_patch(side)
    ax.add_patch(Ellipse((cx, top), w, h, facecolor="white", edgecolor=INK, lw=0.6, zorder=3))
    ax.add_patch(Ellipse((cx, top), w - 2.0, h - 1.2, facecolor="#f8dde5", edgecolor="none", zorder=4))
    for dx, dy in [(-4.5, 0.6), (-1.5, 1.5), (2.0, 1.2), (5.0, 0.0), (-2.6, -0.9), (1.4, -0.6)]:
        ax.add_patch(Ellipse((cx + dx, top + dy), 1.3, 0.75, facecolor="#f098a8", edgecolor="none", zorder=5))
        ax.add_patch(Ellipse((cx + dx, top + dy), 0.5, 0.3, facecolor="#c8506e", edgecolor="none", zorder=6))
    ax.text(cx, 7.5, "Depletion of\nNMD-sensitive variants", ha="center", va="center",
            fontsize=figstyle.BASE_PT, color=GREY_TEXT, linespacing=1.15)

    _arrow(ax, 110, 130, 15)

    # output transcripts
    xs = np.linspace(137, 163, 300)
    seg_centres = [150.5, 154, 149, 155, 147.5, 152.5, 156]
    for i, (y, centre) in enumerate(zip(np.linspace(22.5, 8.5, 7), seg_centres)):
        ys = y + 0.45 * np.sin((xs - 137) / 26 * 2.6 * 2 * np.pi)
        ax.plot(xs, ys, color=INK, lw=0.7, solid_capstyle="round", zorder=2)
        sel = np.abs(xs - centre) < 2.2
        ax.plot(xs[sel], ys[sel], color=WAVE_COLORS[i % 2], lw=0.95, solid_capstyle="round", zorder=3)
    _bracket(ax, 136.5, 163.5, 5.5, "NGS")
    return fig


def draw_b(counts: dict):
    """The three NMD-evasion rules tested by DMS."""
    fig, ax = _canvas("b")
    y, h, peak = 11.5, 3.6, 15.6
    title_y, caption_y, tick_top = 21.6, 3.6, 16.2
    for x in (60, 120):
        ax.plot([x, x], [1.5, 23], color="0.6", lw=0.5)

    def title(x, text):
        ax.text(x, title_y, text, ha="center", va="center", fontsize=figstyle.TITLE_PT, fontweight="bold")

    def caption(x, text):
        ax.text(x, caption_y, text, ha="center", va="center", fontsize=figstyle.BASE_PT)

    # penultimate exon
    title(30, "Penultimate exon rule")
    _tick(ax, 7, y + h / 2, tick_top, "START")
    _exon(ax, 7, 25, y, h)
    _intron(ax, 25, 30, y + h / 2, peak)
    _exon(ax, 30, 42, y, h, gradient=(NAVY, PINK, 0.3))
    ax.text(41.5, y + h / 2 + 0.6, "55nt", ha="right", va="bottom", fontsize=figstyle.SMALL_PT)
    _intron(ax, 42, 47, y + h / 2, peak)
    _exon(ax, 47, 54, y, h, face=PINK, edge=NAVY)
    _tick(ax, 54, y + h / 2, tick_top, "STOP")
    caption(30, f"{counts['pe_total']:,} PTCs across {counts['pe_genes']} genes")

    # long exon
    title(90, "Long exon rule")
    _tick(ax, 66, y + h / 2, tick_top, "START")
    _exon(ax, 66, 70, y, h)
    _intron(ax, 70, 74, y + h / 2, peak)
    _exon(ax, 74, 106, y, h, gradient=(SALMON, NAVY, 0.0))
    ax.text(90, y + h / 2 + 0.6, "Different exon lengths", ha="center", va="bottom", fontsize=figstyle.SMALL_PT)
    _intron(ax, 106, 110, y + h / 2, peak)
    _exon(ax, 110, 114, y, h)
    _tick(ax, 114, y + h / 2, tick_top, "STOP")
    caption(90, f"{counts['le_total']:,} PTCs across {counts['le_lengths']} exon lengths (1 gene)")

    # start proximal
    title(150, "Start proximal rule")
    _tick(ax, 125, y + h / 2, tick_top, "START")
    _exon(ax, 125, 134, y, h, gradient=(PINK, NAVY, 0.0))
    ax.text(125.3, y - h / 2 - 0.5, "250nt", ha="left", va="top", fontsize=figstyle.SMALL_PT)
    _intron(ax, 134, 138, y + h / 2, peak)
    _exon(ax, 138, 148, y, h)
    _intron(ax, 148, 152, y + h / 2, peak)
    _exon(ax, 152, 162, y, h)
    _intron(ax, 162, 166, y + h / 2, peak)
    _exon(ax, 166, 171, y, h)
    _tick(ax, 171, y + h / 2, tick_top, "STOP")
    caption(150, f"{counts['sp_total']:,} PTCs across {counts['sp_genes']} genes")
    return fig


def draw_c(counts: dict):
    """Penultimate-exon DMS minigenes (ATP7A and BRCA1)."""
    fig, ax = _canvas("c")
    ax.text(27, 44.5, "Penultimate exon rule\nDMS experiment setup", ha="center", va="top",
            fontsize=figstyle.TITLE_PT, fontweight="bold", linespacing=1.15)
    h = 4.2
    rows = [("ATP7A", 29.5, ("ex 2-3", "ex 4", "ex 5-6")), ("BRCA1", 13.5, ("VDJ", "ex 10", "ex 11"))]
    x_start, e1, i1, e2, lib, i2, e3 = 15, 23, 26.5, 43, 35.5, 45, 51.5
    for gene, y, (n1, n2, n3) in rows:
        ax.text(7, y, f"{gene}\nminigene\n(n = {counts['pe_per_gene'][gene]})", ha="center", va="center",
                fontsize=figstyle.BASE_PT, fontweight="bold", linespacing=1.15)
        _tick(ax, x_start, y + h / 2, y + 5.6, "START", size=5.0)
        _exon(ax, x_start, e1, y, h, face="white")
        ax.text((x_start + e1) / 2, y, n1, ha="center", va="center", fontsize=figstyle.SMALL_PT, zorder=5)
        _intron(ax, e1, i1, y + h / 2, y + 5.4)
        _exon(ax, i1, e2, y, h, face="white")
        lib_box = FancyBboxPatch((lib, y - h / 2), e2 - lib, h, boxstyle="round,pad=0,rounding_size=0.5",
                                 facecolor=LIBRARY, edgecolor=NAVY, lw=0.5, zorder=4)
        ax.add_patch(lib_box)
        ax.text(i1 + 0.8, y, n2, ha="left", va="center", fontsize=figstyle.SMALL_PT, zorder=5)
        ax.text((lib + e2) / 2, y + h / 2 + 0.4, "228nt", ha="center", va="bottom", fontsize=5.0)
        ax.text((lib + e2) / 2, y - h / 2 - 0.4, "Library", ha="center", va="top", fontsize=5.0)
        _intron(ax, e2, i2, y + h / 2, y + 5.4)
        _exon(ax, i2, e3, y, h, face="white")
        ax.text((i2 + e3) / 2, y, n3, ha="center", va="center", fontsize=figstyle.SMALL_PT, zorder=5)
        _tick(ax, e3, y + h / 2, y + 5.6, "STOP", size=5.0)
    ax.annotate("", xy=(i1, 5.6), xytext=(e2, 5.6),
                arrowprops=dict(arrowstyle="<|-|>", color="0.1", lw=0.5, mutation_scale=4, shrinkA=0, shrinkB=0))
    ax.text((i1 + e2) / 2, 4.6, "last 500nt", ha="center", va="top", fontsize=5.0)
    return fig


def main():
    counts = library_counts()
    print(counts)
    figstyle.save(draw_a(), "Fig2", "a")
    figstyle.save(draw_b(counts), "Fig2", "b")
    figstyle.save(draw_c(counts), "Fig2", "c")


if __name__ == "__main__":
    main()
