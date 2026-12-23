"""
PTC position effect on NMD prediction error (Fig. 5h).

Boxplot of the loess-model residual (observed - predicted RNA levels),
grouped by PTC position (codon number). Red dashed line at zero indicates
no prediction error. Only NMD-sensitive variants (fitness_gene_specific < 0)
are shown.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from loguru import logger

from NMD.config import RAW_DATA_DIR
from NMD.manuscript import figstyle
from NMD.manuscript.output import get_paths

SCRIPT_NAME = "context_ptc_position"

# ── Paths ─────────────────────────────────────────────────────────────────────
GENES_139_FILE = RAW_DATA_DIR / "DMS" / "genes_139.csv"

# ── Visual ────────────────────────────────────────────────────────────────────
BOX_COLOR = "#b3b3b3"
TREND_COLOR = "#022778"
Y_LIM = (-2.5, 2.85)   # covers every whisker (lowest -2.38) and the two n rows above them
N_ROWS_Y = (2.0, 2.4)   # n per box, alternating between these two heights
N_PT = 5.0   # n labels, journal minimum
ROLLING_WINDOW = 7   # positions for the smoothed median trend


# ── Data ──────────────────────────────────────────────────────────────────────

def load_data() -> pd.DataFrame:
    """Load genes_139 data and filter for NMD-sensitive variants."""
    logger.info(f"Loading genes_139 data from {GENES_139_FILE}")
    df = pd.read_csv(GENES_139_FILE, index_col=0, low_memory=False)

    # Keep only NMD-sensitive variants (RNA levels below WT)
    df = df[df["fitness_gene_specific"] < 0].copy()
    # Compute residual
    df["residual"] = df["fitness_gene_specific"] - df["predicted"]

    logger.info(f"Filtered to {len(df)} NMD-sensitive variants")
    return df


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_ptc_position(data: pd.DataFrame):
    """Fig. 5h: loess residual (observed - predicted RNA level) per PTC position; box widths scale
    with sqrt(n); whiskers 1.5 x IQR, outliers not drawn; rolling median of the box medians."""
    fig, ax = figstyle.figure("Fig5", "h")
    lw = figstyle.LINE_PT

    positions = sorted(data["PTCposition"].dropna().unique())
    positions = [int(p) for p in positions if p > 0]  # exclude WT (0)
    box_data = [
        data.loc[data["PTCposition"] == pos, "residual"].dropna().values
        for pos in positions
    ]
    ns = np.array([len(d) for d in box_data], dtype=float)
    widths = 0.3 + 0.5 * (np.sqrt(ns) / np.sqrt(ns.max()))

    bp = ax.boxplot(
        box_data,
        positions=range(len(positions)),
        widths=widths,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="black", linewidth=lw * 1.5),
        whiskerprops=dict(linewidth=lw),
        capprops=dict(linewidth=lw),
        boxprops=dict(linewidth=lw),
    )
    for patch in bp["boxes"]:
        patch.set_facecolor(BOX_COLOR)
        patch.set_alpha(0.85)

    medians = np.array([np.median(d) for d in box_data])
    trend = (
        pd.Series(medians)
        .rolling(window=ROLLING_WINDOW, center=True, min_periods=3)
        .median()
    )
    ax.plot(range(len(positions)), trend, color=TREND_COLOR, linewidth=1.5, zorder=3,
            label=f"Rolling median of\nbox medians\n(window = {ROLLING_WINDOW})")
    ax.axhline(y=0, color="red", linestyle="--", linewidth=lw, zorder=0)
    for x, n in enumerate(ns.astype(int)):
        ax.text(x, N_ROWS_Y[x % 2], str(n), ha="center", va="bottom", fontsize=N_PT)

    # Codon numbering as submitted (PTCposition - 1), every fifth position labelled
    ax.set_xticks(range(len(positions)))
    ax.set_xticklabels([str(p - 1) if idx % 5 == 0 else "" for idx, p in enumerate(positions)])
    fig.legend(loc="outside right upper", frameon=False, handlelength=1.5)
    fig.legend(handles=[mlines.Line2D([], [], linestyle="none")],
               labels=["Numbers above\nboxes: n PTC\nvariants per box"], loc="outside right lower",
               handlelength=0, handletextpad=0, frameon=False)
    ax.set_ylim(Y_LIM)
    ax.set_xlim(-1.0, len(positions) - 0.5)   # room for the first n label
    ax.set_xlabel("PTC position (codon)")
    ax.set_ylabel("Observed − predicted\nRNA level")

    stats = pd.DataFrame({
        "PTC position (codon)": [p - 1 for p in positions],
        "n": ns.astype(int),
        "median": medians,
        "Q1": [np.percentile(d, 25) for d in box_data],
        "Q3": [np.percentile(d, 75) for d in box_data],
        "lower whisker": [w.get_ydata()[1] for w in bp["whiskers"][0::2]],
        "upper whisker": [w.get_ydata()[1] for w in bp["whiskers"][1::2]],
        f"rolling median (window {ROLLING_WINDOW})": trend.values,
    })
    points = data[["gene", "PTCposition", "residual"]].copy()
    points["PTCposition"] = points["PTCposition"] - 1
    points = points.rename(columns={"PTCposition": "PTC position (codon)",
                                    "residual": "observed - predicted RNA level"})
    figstyle.attach_data(fig, {"5h": points, "5h boxes": stats})
    return fig


# ── Main ──────────────────────────────────────────────────────────────────────

def main(
    figure_label: str | None = None,
    figure_number: str | None = None,
    regenerate: bool = False,
):
    """Generate Fig. 5h (the source data file is only written when regenerate is True)."""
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
        source = data[["gene", "PTCposition", "residual"]].copy()
        paths.source_data.parent.mkdir(parents=True, exist_ok=True)
        source.to_csv(paths.source_data, index=False)
        logger.info(f"Saved source data to {paths.source_data}")

    fig = plot_ptc_position(data)
    pdf = figstyle.save(fig, "Fig5", "h")
    logger.success(f"Fig. 5h saved: {pdf}")


if __name__ == "__main__":
    main()
