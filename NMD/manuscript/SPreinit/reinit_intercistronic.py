"""
Reinitiation intercistronic distance plot (Fig 6f).

Scatter/boxplot of AUG-driven RNA stabilisation as a function of the
intercistronic distance (PTC-to-downstream-AUG distance in codons), coloured
by upstream ORF length (uORF length / PTC position).  Shows that longer
intercistronic distances and longer uORFs lead to greater transcript
stabilisation through translation reinitiation.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.colorbar as mcolorbar
from scipy import stats as scipy_stats
from loguru import logger

from NMD.config import RAW_DATA_DIR
from NMD.manuscript import figstyle
from NMD.manuscript.output import get_paths

SCRIPT_NAME = "reinit_intercistronic"

# ── Paths ─────────────────────────────────────────────────────────────────────
BRCA1_SPR_FILE = RAW_DATA_DIR / "DMS" / "BRCA1_SPR.csv"

# ── Filter ────────────────────────────────────────────────────────────────────
INTERCISTRONIC_DISTANCES = [1, 5, 10, 20, 30, 40, 50, 60, 70, 80]

# ── Visual ────────────────────────────────────────────────────────────────────
FIGURE_SIZE = (10, 4)
DPI = 300
CMAP = plt.cm.viridis


# ── Data ──────────────────────────────────────────────────────────────────────

def load_data() -> pd.DataFrame:
    """Load BRCA1 SPR data, filter for UGA with specific intercistronic distances."""
    logger.info(f"Loading BRCA1 SPR data from {BRCA1_SPR_FILE}")
    df = pd.read_csv(BRCA1_SPR_FILE, index_col=0)
    df = df[
        (df["stop_type"] == "UGA")
        & (df["PTC_AUG_dist"].isin(INTERCISTRONIC_DISTANCES))
    ].copy()
    logger.info(f"Filtered to {len(df)} UGA variants with intercistronic distances "
                f"{INTERCISTRONIC_DISTANCES}")
    return df


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_intercistronic(data: pd.DataFrame):
    """Fig. 5c: AUG-driven RNA stabilisation by intercistronic distance; points coloured by
    uORF length; least-squares line with Pearson r and two-sided P."""
    fig, ax = figstyle.figure("Fig5", "c")
    norm = mcolors.Normalize(vmin=data["uORF_length"].min(), vmax=data["uORF_length"].max())
    positions = sorted(data["PTC_AUG_dist"].unique())
    box_data = [data.loc[data["PTC_AUG_dist"] == d, "AUG_driven_fitness_enrichment"].dropna().values
                for d in positions]
    bp = ax.boxplot(box_data, positions=positions, widths=3, patch_artist=True, showfliers=False,
                    medianprops=dict(color="black", linewidth=0.8),
                    whiskerprops=dict(linewidth=0.5, color="gray"), capprops=dict(linewidth=0.5, color="gray"),
                    boxprops=dict(linewidth=0.5), zorder=1)
    for patch in bp["boxes"]:
        patch.set_facecolor("white")
        patch.set_edgecolor("gray")

    # Same jitter as the submitted panel (seeded)
    jitter = np.random.default_rng(42).uniform(-1.5, 1.5, size=len(data))
    sc = ax.scatter(data["PTC_AUG_dist"] + jitter, data["AUG_driven_fitness_enrichment"],
                    c=data["uORF_length"], cmap=CMAP, norm=norm, s=3, alpha=0.8, linewidths=0, zorder=2)

    valid = data.dropna(subset=["AUG_driven_fitness_enrichment"])
    r, p = scipy_stats.pearsonr(valid["PTC_AUG_dist"], valid["AUG_driven_fitness_enrichment"])
    slope, intercept = np.polyfit(valid["PTC_AUG_dist"], valid["AUG_driven_fitness_enrichment"], 1)
    x_line = np.array([min(positions), max(positions)])
    ax.plot(x_line, slope * x_line + intercept, color="#ff9e9d", linewidth=1.0, zorder=3)
    ax.text(0.02, 0.97, f"r = {r:.2f}, P = {figstyle.format_p(p)} (n = {len(valid)})",
            transform=ax.transAxes, va="top", fontsize=figstyle.BASE_PT)

    ax.set_xlabel("Intercistronic distance in codons (n per box)")
    ax.set_ylabel("AUG-driven RNA stabilisation")
    ax.set_xticks(positions, [f"{d}\n({len(v)})" for d, v in zip(positions, box_data)])
    ax.set_ylim(-0.6, 1.7)
    cbar = fig.colorbar(sc, ax=ax, pad=0.01, fraction=0.04, aspect=15)
    cbar.set_label("uORF length (codons)")
    cbar.outline.set_linewidth(figstyle.LINE_PT)
    cbar.ax.tick_params(width=figstyle.LINE_PT)
    cbar.solids.set_rasterized(False)
    cbar.solids.set_alpha(1)

    points = pd.DataFrame({"intercistronic distance (codons)": data["PTC_AUG_dist"],
                           "x plotted (with jitter)": data["PTC_AUG_dist"] + jitter,
                           "uORF length (codons)": data["uORF_length"],
                           "AUG-driven RNA stabilisation": data["AUG_driven_fitness_enrichment"]})
    boxes = pd.DataFrame([{"intercistronic distance (codons)": d, "n": len(v), "median": np.median(v),
                           "Q1": np.percentile(v, 25), "Q3": np.percentile(v, 75)}
                          for d, v in zip(positions, box_data)])
    fit = pd.DataFrame([{"Pearson r": r, "two-sided P": p, "n": len(valid), "slope": slope,
                         "intercept": intercept}])
    figstyle.attach_data(fig, {"5c": points, "5c boxes": boxes, "5c fit": fit})
    return fig


def main(
    figure_label: str | None = None,
    figure_number: str | None = None,
    regenerate: bool = False,
):
    """Generate Fig. 5c (the source data file is only written when regenerate is True)."""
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
        source = data[["uORF_length", "PTC_AUG_dist", "AUG_driven_fitness_enrichment"]].copy()
        paths.source_data.parent.mkdir(parents=True, exist_ok=True)
        source.to_csv(paths.source_data, index=False)
        logger.info(f"Saved source data to {paths.source_data}")

    fig = plot_intercistronic(data)
    pdf = figstyle.save(fig, "Fig5", "c")
    logger.success(f"Fig. 5c saved: {pdf}")


if __name__ == "__main__":
    main()
