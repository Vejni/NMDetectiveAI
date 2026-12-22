"""Shared style for final (journal) main-figure panels.

Every panel is drawn at its final printed size, taken from the figure's layout
file (manuscript/figures_final/layouts/<fig>.yaml), so the assembly step only
translates panels and never rescales them.

Style: Arial, pdf.fonttype 42 (editable text), 6 pt base text, 5.5 pt ticks and
legends, 7 pt titles, 0.5 pt axis lines.

Arial must be installed (here: ~/.fonts/Arial*.TTF from the MS core fonts);
otherwise matplotlib silently falls back to DejaVu Sans. `apply()` raises if
Arial is not found.

draw.io schematics are exported headless with Xvfb, e.g.:
    X=~/anaconda3/envs/xvfb/x86_64-conda-linux-gnu/sysroot
    LD_LIBRARY_PATH=<dir with libcrypto.so.10 -> libcrypto.so.1.0.0>:$X/usr/lib64 \
        $X/usr/bin/Xvfb :87 -screen 0 1920x1080x24 -nolisten tcp &
    DISPLAY=:87 drawio -x -f pdf --crop -s <scale> -o out.pdf in.drawio --no-sandbox
"""

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import matplotlib._mathtext as _mathtext
import yaml
from matplotlib import font_manager

from NMD.config import PROJ_ROOT

FINAL_DIR = PROJ_ROOT / "manuscript" / "figures_final"
LAYOUT_DIR = FINAL_DIR / "layouts"
MM = 1 / 25.4  # inches per mm

FONT = "Arial"
BASE_PT = 6.0
SMALL_PT = 5.5
TITLE_PT = 7.0
LINE_PT = 0.5

# Paper palette (see Fig. 1-6): NMDetective-AI, NMDetective-B, DMS, TCGA.
AI_COLOR = "#022778"
B_COLOR = "#ff9e9d"
A_COLOR = "#2d8b4d"
DMS_COLOR = "#fcbb01"
TCGA_COLOR = "#7f7f7f"

MODEL_NAMES = {
    "ai": "NMDetective-AI",
    "a": "NMDetective-A",
    "b_original": "NMDetective-B (original)",
    "b_refit": "NMDetective-B (refit)",
}


def apply():
    """Set matplotlib rcParams for final figures."""
    path = font_manager.findfont(FONT, fallback_to_default=False)
    if "arial" not in Path(path).name.lower():
        raise RuntimeError(f"Arial not found (got {path}); install it and clear the font cache")
    matplotlib.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [FONT],
        "font.size": BASE_PT,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "mathtext.fontset": "custom",
        "mathtext.rm": FONT,
        "mathtext.it": f"{FONT}:italic",
        "mathtext.bf": f"{FONT}:bold",
        "mathtext.sf": FONT,
        "mathtext.default": "regular",
        "axes.titlesize": TITLE_PT,
        "axes.titleweight": "normal",
        "axes.labelsize": BASE_PT,
        "axes.labelweight": "normal",
        "axes.linewidth": LINE_PT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlepad": 3,
        "axes.labelpad": 2,
        "xtick.labelsize": SMALL_PT,
        "ytick.labelsize": SMALL_PT,
        "xtick.major.width": LINE_PT,
        "ytick.major.width": LINE_PT,
        "xtick.minor.width": LINE_PT * 0.8,
        "ytick.minor.width": LINE_PT * 0.8,
        "xtick.major.size": 2,
        "ytick.major.size": 2,
        "xtick.major.pad": 1.5,
        "ytick.major.pad": 1.5,
        "legend.fontsize": SMALL_PT,
        "legend.title_fontsize": SMALL_PT,
        "legend.frameon": False,
        "legend.handlelength": 1.5,
        "legend.handletextpad": 0.4,
        "legend.borderaxespad": 0.3,
        "legend.labelspacing": 0.3,
        "lines.linewidth": 0.8,
        "lines.markersize": 3,
        "patch.linewidth": LINE_PT,
        "grid.linewidth": 0.3,
        "hatch.linewidth": 0.4,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "figure.constrained_layout.h_pad": 0.02,
        "figure.constrained_layout.w_pad": 0.02,
        "figure.constrained_layout.hspace": 0.02,
        "figure.constrained_layout.wspace": 0.02,
    })


def load_layout(figure: str) -> dict:
    """Read manuscript/figures_final/layouts/<figure>.yaml (figure like 'Fig1')."""
    with open(LAYOUT_DIR / f"{figure.lower()}.yaml") as handle:
        return yaml.safe_load(handle)


def panel_box(figure: str, panel: str) -> dict:
    """Return the layout entry for one panel file (e.g. panel='def')."""
    for entry in load_layout(figure)["panels"]:
        if entry["name"] == panel:
            return entry
    raise KeyError(f"{figure}: no panel '{panel}' in layout")


def panel_size(figure: str, panel: str) -> tuple[float, float]:
    """Final (width, height) in inches for a panel."""
    box = panel_box(figure, panel)
    return box["w"] * MM, box["h"] * MM


def figure(figure_id: str, panel: str, **subplot_kw):
    """Create a constrained-layout figure at the panel's final size.

    Extra keyword arguments go to ``plt.subplots`` (nrows, ncols, gridspec_kw...).
    Returns (fig, axes).
    """
    apply()
    fig, axes = plt.subplots(
        figsize=panel_size(figure_id, panel), layout="constrained", **subplot_kw
    )
    return fig, axes


def panel_path(figure_id: str, panel: str, suffix: str = ".pdf") -> Path:
    """Output path of a final panel file."""
    out_dir = FINAL_DIR / figure_id / "panels"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / f"{figure_id}{panel}{suffix}"


def attach_data(fig, sheets: dict):
    """Record the values a panel draws, as {sheet name: DataFrame}; `save` writes them.

    Sheets hold exactly what is plotted (points, curves, bands, printed statistics)
    and become the panel's part of the figure's Source Data workbook.
    """
    fig.source_data = sheets
    return fig


def panel_data_path(figure_id: str, panel: str):
    return FINAL_DIR / "source_data" / "panels" / f"{figure_id}{panel}.xlsx"


def save(fig, figure_id: str, panel: str):
    """Save the panel PDF (vector, exact size), a PNG preview and, if attached, its plotted data."""
    pdf = panel_path(figure_id, panel, ".pdf")
    fig.savefig(pdf)
    fig.savefig(panel_path(figure_id, panel, ".png"), dpi=300)
    sheets = getattr(fig, "source_data", None)
    if sheets:
        import pandas as pd

        out = panel_data_path(figure_id, panel)
        out.parent.mkdir(parents=True, exist_ok=True)
        with pd.ExcelWriter(out, engine="openpyxl") as writer:
            for name, table in sheets.items():
                table.to_excel(writer, sheet_name=name, index=False)
    plt.close(fig)
    return pdf


# Mathtext draws superscripts at 0.7 x the text size, which puts the exponent of a P value below the
# journal's 5 pt minimum for any text <= 7 pt. At 0.85 a 6 pt P value has a 5.1 pt exponent.
_mathtext.SHRINK_FACTOR = 0.85


def format_p(p: float, digits: int = 2) -> str:
    """P value as mathtext '1.5 × 10^{-19}' (no e-notation); write it at BASE_PT so the
    exponent stays >= 5 pt."""
    if p >= 1e-3:
        return f"{p:.{digits}g}"
    mantissa, exponent = f"{p:.{digits - 1}e}".split("e")
    return rf"{mantissa} $\times$ 10$^{{{int(exponent)}}}$"
