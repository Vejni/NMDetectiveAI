"""
Reinitiation Kozak similarity correlation (Fig 6g).

Scatter plot of Kozak motif similarity score vs mean AUG-driven RNA
stabilisation for each AUG position along the BRCA1 5' region, showing
that AUGs embedded in stronger Kozak contexts drive greater transcript
stabilisation via translation reinitiation.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats as scipy_stats
from loguru import logger

from NMD.config import RAW_DATA_DIR
from NMD.manuscript import figstyle
from NMD.manuscript.output import get_paths

SCRIPT_NAME = "reinit_kozak"

# ── Paths ─────────────────────────────────────────────────────────────────────
BRCA1_SPR_FILE = RAW_DATA_DIR / "DMS" / "BRCA1_SPR.csv"

# ── Visual ────────────────────────────────────────────────────────────────────
FIGURE_SIZE = (5, 5)
DPI = 300
POINT_COLOR = "#022778"
LINE_COLOR = "#ff9e9d"


# ── Data ──────────────────────────────────────────────────────────────────────

def load_data() -> pd.DataFrame:
    """Load BRCA1 SPR data and extract unique AUG-position summaries.

    Keeps one row per AUG position with the mean AUG-driven fitness enrichment
    (fitness_per_AUG) and Kozak similarity score.

    Returns:
        DataFrame with columns: AUG, fitness_per_AUG, kozak_similarity.
    """
    logger.info(f"Loading BRCA1 SPR data from {BRCA1_SPR_FILE}")
    df = pd.read_csv(BRCA1_SPR_FILE, index_col=0)

    # Keep only UGA variants with a computed fitness_per_AUG
    df = df[df["fitness_per_AUG"].notna()].copy()

    # Deduplicate to one row per AUG position
    df = df.drop_duplicates(subset="AUG").copy()
    df = df[["AUG", "fitness_per_AUG", "kozak_similarity"]].copy()
    df = df.dropna(subset=["kozak_similarity"])

    logger.info(f"Unique AUG positions with data: {len(df)}")
    return df


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_kozak(data: pd.DataFrame):
    """Fig. 5d: mean AUG-driven stabilisation per AUG position against Kozak similarity;
    least-squares line with Pearson r and two-sided P."""
    fig, ax = figstyle.figure("Fig5", "d")
    ax.scatter(data["kozak_similarity"], data["fitness_per_AUG"], color=POINT_COLOR, s=5, alpha=0.75,
               linewidths=0)
    r, p = scipy_stats.pearsonr(data["kozak_similarity"], data["fitness_per_AUG"])
    slope, intercept = np.polyfit(data["kozak_similarity"], data["fitness_per_AUG"], 1)
    x_range = np.linspace(data["kozak_similarity"].min(), data["kozak_similarity"].max(), 100)
    ax.plot(x_range, slope * x_range + intercept, color=LINE_COLOR, linewidth=1.0)
    ax.text(0.03, 0.97, f"r = {r:.2f}, P = {figstyle.format_p(p, 2)} (n = {len(data)})",
            transform=ax.transAxes, va="top", fontsize=figstyle.BASE_PT)
    ax.set_xlabel("Kozak similarity")
    ax.set_ylabel("AUG-driven RNA\nstabilisation")
    ax.set_ylim(top=data["fitness_per_AUG"].max() + 0.15)

    points = data[["AUG", "kozak_similarity", "fitness_per_AUG"]].rename(columns={
        "kozak_similarity": "Kozak similarity", "fitness_per_AUG": "mean AUG-driven RNA stabilisation"})
    fit = pd.DataFrame([{"Pearson r": r, "two-sided P": p, "n": len(data), "slope": slope, "intercept": intercept}])
    figstyle.attach_data(fig, {"5d": points, "5d fit": fit})
    return fig


def main(
    figure_label: str | None = None,
    figure_number: str | None = None,
    regenerate: bool = False,
):
    """Generate Fig. 5d (the source data file is only written when regenerate is True)."""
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
        source = data[["AUG", "fitness_per_AUG", "kozak_similarity"]].copy()
        paths.source_data.parent.mkdir(parents=True, exist_ok=True)
        source.to_csv(paths.source_data, index=False)
        logger.info(f"Saved source data to {paths.source_data}")

    fig = plot_kozak(data)
    pdf = figstyle.save(fig, "Fig5", "d")
    logger.success(f"Fig. 5d saved: {pdf}")


if __name__ == "__main__":
    main()
