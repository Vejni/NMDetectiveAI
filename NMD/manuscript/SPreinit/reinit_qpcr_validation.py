"""
DMS vs qPCR validation scatter plot (Fig 6e).

Pearson correlation of DMS-measured RNA levels against individual qPCR
measurements for 22 variants spanning the full NMD range.  The WT datapoint
is highlighted in blue.  Variant "21'" is excluded due to a failed qPCR
replicate (as in the original analysis).
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats as scipy_stats
from loguru import logger

from NMD.config import RAW_DATA_DIR
from NMD.manuscript import figstyle
from NMD.manuscript.output import get_paths

SCRIPT_NAME = "reinit_qpcr_validation"

# ── Paths ─────────────────────────────────────────────────────────────────────
QPCR_FILE = RAW_DATA_DIR / "DMS" / "qPCR_vs_DMS_val.csv"

# ── Visual ────────────────────────────────────────────────────────────────────
FIGURE_SIZE = (5, 5)
DPI = 300
POINT_COLOR = "#022778"
WT_COLOR = "#1a80c4"
LINE_COLOR = "#ff9e9d"


# ── Data ──────────────────────────────────────────────────────────────────────

def load_data() -> pd.DataFrame:
    """Load qPCR vs DMS validation data, excluding the failed variant '21''.

    Returns:
        DataFrame with columns: new_name, DMS_fitness, mean_delta_CT, WT_factor.
    """
    logger.info(f"Loading qPCR validation data from {QPCR_FILE}")
    df = pd.read_csv(QPCR_FILE)
    df = df[df["new_name"] != "21'"].copy()
    df = df[["new_name", "DMS_fitness", "mean_delta_CT", "WT_factor"]].dropna()
    logger.info(f"Loaded {len(df)} variants for validation scatter")
    return df


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_qpcr_validation(data: pd.DataFrame):
    """Fig. 5e: DMS RNA levels against qPCR (-dCt) for 21 PTC variants; least-squares line
    with Pearson r and two-sided P. The wild-type reporter (variant 4') is not plotted and,
    since the final version, not included in r or the line (it was in the submitted r = 0.82)."""
    fig, ax = figstyle.figure("Fig5", "e")
    variants = data[data["WT_factor"] != "WT"]
    ax.scatter(variants["mean_delta_CT"], variants["DMS_fitness"], color=POINT_COLOR, s=6, alpha=0.85,
               linewidths=0, zorder=2)
    r, p = scipy_stats.pearsonr(variants["mean_delta_CT"], variants["DMS_fitness"])
    slope, intercept = np.polyfit(variants["mean_delta_CT"], variants["DMS_fitness"], 1)
    x_range = np.linspace(variants["mean_delta_CT"].min(), variants["mean_delta_CT"].max(), 100)
    ax.plot(x_range, slope * x_range + intercept, color=LINE_COLOR, linewidth=1.0, zorder=1)
    ax.text(0.03, 0.97, f"r = {r:.2f}, P = {figstyle.format_p(p)} (n = {len(variants)})",
            transform=ax.transAxes, va="top", fontsize=figstyle.BASE_PT)
    ax.set_xlabel("qPCR (\u2212\u0394Ct)")
    ax.set_ylabel("DMS (RNA levels)")

    points = variants[["new_name", "mean_delta_CT", "DMS_fitness"]].rename(columns={
        "new_name": "variant", "mean_delta_CT": "qPCR (-dCt)", "DMS_fitness": "DMS RNA levels"})
    fit = pd.DataFrame([{"Pearson r": r, "two-sided P": p, "n": len(variants), "slope": slope,
                         "intercept": intercept}])
    figstyle.attach_data(fig, {"5e": points, "5e fit": fit})
    return fig


def main(
    figure_label: str | None = None,
    figure_number: str | None = None,
    regenerate: bool = False,
):
    """Generate Fig. 5e (the source data file is only written when regenerate is True)."""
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
        source = data[["new_name", "DMS_fitness", "mean_delta_CT", "WT_factor"]].copy()
        paths.source_data.parent.mkdir(parents=True, exist_ok=True)
        source.to_csv(paths.source_data, index=False)
        logger.info(f"Saved source data to {paths.source_data}")

    fig = plot_qpcr_validation(data)
    pdf = figstyle.save(fig, "Fig5", "e")
    logger.success(f"Fig. 5e saved: {pdf}")


if __name__ == "__main__":
    main()
