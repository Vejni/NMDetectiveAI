"""
Reinitiation boxplot: AUG vs non-AUG RNA levels (Fig 6e).

Boxplot comparing DMS-measured RNA levels (fitness) between UGA-PTC variants
with and without a downstream AUG methionine, demonstrating that translation
reinitiation through downstream AUGs stabilises transcripts.
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats as scipy_stats
from loguru import logger

from NMD.config import RAW_DATA_DIR, CONTRASTING_2_COLOURS
from NMD.manuscript import figstyle
from NMD.manuscript.output import get_paths

SCRIPT_NAME = "reinit_boxplot"

# ── Paths ─────────────────────────────────────────────────────────────────────
BRCA1_SPR_FILE = RAW_DATA_DIR / "DMS" / "BRCA1_SPR.csv"

# ── Visual ────────────────────────────────────────────────────────────────────
FIGURE_SIZE = (4, 7)
DPI = 300

BOX_COLORS = {
    "no": CONTRASTING_2_COLOURS[1],   # pink
    "yes": CONTRASTING_2_COLOURS[0],  # dark blue
}


# ── Data ──────────────────────────────────────────────────────────────────────

def load_data() -> pd.DataFrame:
    """Load BRCA1 SPR data and filter for UGA variants."""
    logger.info(f"Loading BRCA1 SPR data from {BRCA1_SPR_FILE}")
    df = pd.read_csv(BRCA1_SPR_FILE, index_col=0)
    df = df[df["stop_type"] == "UGA"].copy()
    logger.info(f"Filtered to {len(df)} UGA variants")
    return df


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_boxplot(data: pd.DataFrame):
    """Fig. 5b: RNA levels of UGA-PTC variants with and without a downstream AUG.
    Two-sided Student's t-test. Boxes: median and quartiles; whiskers: furthest point
    within 1.5 x IQR; circles: points beyond the whiskers."""
    fig, ax = figstyle.figure("Fig5", "b")
    groups = ["no", "yes"]
    group_data = [data.loc[data["AUG_presence"] == g, "fitness"].values for g in groups]
    bp = ax.boxplot(group_data, positions=[0, 1], widths=0.55, patch_artist=True, vert=False,
                    medianprops=dict(color="black", linewidth=0.9),
                    whiskerprops=dict(linewidth=0.5), capprops=dict(linewidth=0.5),
                    boxprops=dict(linewidth=0.5),
                    flierprops=dict(marker="o", markersize=1.8, markerfacecolor="none",
                                    markeredgewidth=0.4, markeredgecolor="gray"))
    for patch, group in zip(bp["boxes"], groups):
        patch.set_facecolor(BOX_COLORS[group])
        patch.set_alpha(0.7)

    test = scipy_stats.ttest_ind(group_data[1], group_data[0])
    df_t = len(group_data[0]) + len(group_data[1]) - 2
    x_ann = max(d.max() for d in group_data) + 0.15
    ax.plot([x_ann - 0.05, x_ann, x_ann, x_ann - 0.05], [0, 0, 1, 1], color="black", linewidth=0.5)
    ax.text(x_ann + 0.05, 0.5, f"P = {figstyle.format_p(test.pvalue)}", ha="left", va="center",
            fontsize=figstyle.BASE_PT)
    ax.set_yticks([0, 1], [f"No (n = {len(group_data[0])})", f"Yes (n = {len(group_data[1])})"])
    ax.set_ylabel("Downstream\nAUG")
    ax.set_xlabel("RNA levels (fitness)")
    ax.set_xlim(right=x_ann + 0.75)

    points = pd.DataFrame({"downstream AUG": data["AUG_presence"], "RNA levels (fitness)": data["fitness"]})
    stats_table = pd.DataFrame([{
        "group": g, "n": len(v), "median": np.median(v), "Q1": np.percentile(v, 25),
        "Q3": np.percentile(v, 75), "mean": v.mean()} for g, v in zip(["no AUG", "AUG"], group_data)])
    test_table = pd.DataFrame([{"test": "two-sided Student's t-test", "t": test.statistic,
                                "df": df_t, "P": test.pvalue}])
    figstyle.attach_data(fig, {"5b": points, "5b statistics": stats_table, "5b test": test_table})
    return fig


def main(
    figure_label: str | None = None,
    figure_number: str | None = None,
    regenerate: bool = False,
):
    """Generate Fig. 5b (the source data file is only written when regenerate is True)."""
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
        source = data[["AUG_presence", "fitness"]].copy()
        paths.source_data.parent.mkdir(parents=True, exist_ok=True)
        source.to_csv(paths.source_data, index=False)
        logger.info(f"Saved source data to {paths.source_data}")

    fig = plot_boxplot(data)
    pdf = figstyle.save(fig, "Fig5", "b")
    logger.success(f"Fig. 5b saved: {pdf}")


if __name__ == "__main__":
    main()
