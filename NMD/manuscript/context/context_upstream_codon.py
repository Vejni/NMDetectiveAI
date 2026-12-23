"""
Upstream codon and amino acid effect on NMD prediction error (Fig. 5g).

Boxplot of the loess-model residual (observed - predicted RNA levels),
grouped by the codon immediately upstream of the PTC, with amino acid
labels annotated below. Red dashed line at zero indicates no prediction
error. Only NMD-sensitive variants (fitness_gene_specific < 0) are shown.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
from Bio.Data.CodonTable import standard_dna_table
from loguru import logger

from NMD.config import RAW_DATA_DIR
from NMD.manuscript import figstyle
from NMD.manuscript.output import get_paths

SCRIPT_NAME = "context_upstream_codon"

# ── Paths ─────────────────────────────────────────────────────────────────────
GENES_139_FILE = RAW_DATA_DIR / "DMS" / "genes_139.csv"

# ── Visual ────────────────────────────────────────────────────────────────────
Y_LIM = (-3, 2.7)   # headroom for the n written above each upper whisker
AA_ROW_OFFSET_PT = 15.5
N_PT = 5.0   # n labels, journal minimum

# ── Amino acid biochemical groups and colours ─────────────────────────────────
_AA_GROUPS: dict[str, str] = {
    # Nonpolar / hydrophobic
    "G": "Nonpolar", "A": "Nonpolar", "V": "Nonpolar", "L": "Nonpolar",
    "I": "Nonpolar", "P": "Nonpolar", "F": "Nonpolar", "W": "Nonpolar",
    "M": "Nonpolar",
    # Polar uncharged
    "S": "Polar", "T": "Polar", "N": "Polar", "Q": "Polar",
    "Y": "Polar", "C": "Polar",
    # Positively charged
    "K": "Positive", "R": "Positive", "H": "Positive",
    # Negatively charged
    "D": "Negative", "E": "Negative",
}
_GROUP_COLORS: dict[str, str] = {
    "Nonpolar": "#d4a96a",   # warm tan
    "Polar":    "#7ec8c8",   # teal
    "Positive": "#6a8fd4",   # blue
    "Negative": "#d46a6a",   # red
    "unknown":  "#b3b3b3",   # fallback grey
}

# ── Genetic code ──────────────────────────────────────────────────────────────
# forward_table maps all 61 sense codons → single-letter AA
_CODON_TO_AA: dict[str, str] = {
    codon.upper(): aa
    for codon, aa in standard_dna_table.forward_table.items()
}


def _codon_to_aa(codon: str) -> str:
    """Translate a DNA codon to its single-letter amino acid."""
    codon = codon.upper().replace("U", "T")
    return _CODON_TO_AA.get(codon, "?")


# ── Data ──────────────────────────────────────────────────────────────────────

def load_data() -> pd.DataFrame:
    """Load genes_139 data and filter for NMD-sensitive variants with upstream codon info."""
    logger.info(f"Loading genes_139 data from {GENES_139_FILE}")
    df = pd.read_csv(GENES_139_FILE, index_col=0, low_memory=False)

    # Keep only NMD-sensitive variants (RNA levels below WT)
    df = df[df["fitness_gene_specific"] < 0].copy()
    # Drop rows without upstream codon info
    df = df.dropna(subset=["threents_upPTC"])
    # Compute residual column for safety (should match obs-pred)
    df["residual"] = df["fitness_gene_specific"] - df["predicted"]

    logger.info(f"Filtered to {len(df)} NMD-sensitive variants with upstream codon data")
    return df


def plot_upstream_codon(data: pd.DataFrame):
    """Fig. 5g: loess residual (observed - predicted RNA level) per codon immediately upstream of
    the PTC, boxes coloured by the amino-acid property; whiskers 1.5 x IQR, outliers not drawn."""
    fig, ax = figstyle.figure("Fig5", "g")

    ordered_codons = sorted(data["threents_upPTC"].unique())
    ordered_aas = [_codon_to_aa(c) for c in ordered_codons]
    box_data = [
        data.loc[data["threents_upPTC"] == codon, "residual"].dropna().values
        for codon in ordered_codons
    ]

    lw = figstyle.LINE_PT
    bp = ax.boxplot(
        box_data,
        positions=range(len(ordered_codons)),
        widths=0.65,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="black", linewidth=lw * 1.5),
        whiskerprops=dict(linewidth=lw),
        capprops=dict(linewidth=lw),
        boxprops=dict(linewidth=lw),
    )
    for patch, aa in zip(bp["boxes"], ordered_aas):
        patch.set_facecolor(_GROUP_COLORS[_AA_GROUPS.get(aa, "unknown")])
        patch.set_alpha(0.85)

    ax.axhline(y=0, color="red", linestyle="--", linewidth=lw, zorder=0)

    # n per box, written vertically just above the upper whisker
    for x, (d, w) in enumerate(zip(box_data, bp["whiskers"][1::2])):
        ax.text(x, w.get_ydata()[1] + 0.08, str(len(d)), rotation=90, ha="center", va="bottom",
                fontsize=N_PT)

    ax.set_xticks(range(len(ordered_codons)))
    ax.set_xticklabels(ordered_codons, rotation=90, fontsize=figstyle.SMALL_PT)
    ax.set_xlim(-0.5, len(ordered_codons) - 0.5)
    ax.set_ylim(Y_LIM)
    # Amino-acid letters in a row under the rotated codon labels, as submitted
    sec = ax.secondary_xaxis("bottom")
    sec.spines["bottom"].set_position(("outward", AA_ROW_OFFSET_PT))
    sec.spines["bottom"].set_visible(False)
    sec.set_xticks(range(len(ordered_codons)))
    sec.set_xticklabels(ordered_aas, fontsize=figstyle.SMALL_PT, fontweight="bold")
    sec.tick_params(length=0, pad=0)
    for label, aa in zip(sec.get_xticklabels(), ordered_aas):
        label.set_color(_GROUP_COLORS.get(_AA_GROUPS.get(aa, "unknown"), "#333333"))

    handles = [
        mpatches.Patch(facecolor=col, label=grp, alpha=0.85, linewidth=lw, edgecolor="black")
        for grp, col in _GROUP_COLORS.items() if grp != "unknown"
    ]
    fig.legend(handles=handles, title="Amino-acid property", loc="outside right upper",
               handlelength=1.0, handleheight=0.8, frameon=False)
    fig.legend(handles=[mlines.Line2D([], [], linestyle="none")],
               labels=["Numbers above\nboxes: n PTC\nvariants per box"], loc="outside right lower",
               handlelength=0, handletextpad=0, frameon=False)

    sec.set_xlabel("Codon upstream of the PTC")
    ax.set_ylabel("Observed − predicted\nRNA level")

    counts = pd.Series([len(d) for d in box_data], index=ordered_codons)
    stats = pd.DataFrame({
        "codon": ordered_codons,
        "amino acid": ordered_aas,
        "amino-acid property": [_AA_GROUPS.get(a, "unknown") for a in ordered_aas],
        "n": counts.values,
        "median": [np.median(d) for d in box_data],
        "Q1": [np.percentile(d, 25) for d in box_data],
        "Q3": [np.percentile(d, 75) for d in box_data],
        "lower whisker": [w.get_ydata()[1] for w in bp["whiskers"][0::2]],
        "upper whisker": [w.get_ydata()[1] for w in bp["whiskers"][1::2]],
    })
    points = data[["gene", "PTCposition", "threents_upPTC", "up_aa", "residual"]].rename(columns={
        "PTCposition": "PTC position (codon)", "threents_upPTC": "upstream codon",
        "up_aa": "upstream amino acid", "residual": "observed - predicted RNA level"})
    figstyle.attach_data(fig, {"5g": points, "5g boxes": stats})
    return fig


# ── Main ──────────────────────────────────────────────────────────────────────

def main(
    figure_label: str | None = None,
    figure_number: str | None = None,
    regenerate: bool = False,
):
    """Generate Fig. 5g (the source data file is only written when regenerate is True)."""
    paths = get_paths(
        script_name=SCRIPT_NAME,
        figure_label=figure_label,
        figure_number=figure_number,
    )

    if not regenerate and paths.source_data.exists():
        logger.info(f"Loading existing source data from {paths.source_data}")
        data = pd.read_csv(paths.source_data)
    else:
        data = load_data()
        source = data[["gene", "PTCposition", "threents_upPTC", "up_aa", "residual"]].copy()
        paths.source_data.parent.mkdir(parents=True, exist_ok=True)
        source.to_csv(paths.source_data, index=False)
        logger.info(f"Saved source data to {paths.source_data}")

    fig = plot_upstream_codon(data)
    pdf = figstyle.save(fig, "Fig5", "g")
    logger.success(f"Fig. 5g saved: {pdf}")


if __name__ == "__main__":
    main()
