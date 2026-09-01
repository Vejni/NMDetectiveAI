"""Plot predicted splice effects for the start-proximal DMS library."""

import matplotlib.pyplot as plt
import pandas as pd

from NMD.config import RAW_DATA_DIR
from NMD.manuscript.output import get_paths


SCRIPT_NAME = "DMS_spliceai_scores"
INPUT_TABLE = RAW_DATA_DIR / "DMS" / "alt_score.csv"
SPLICE_SITE_ORDER = ("Acceptor", "Donor")
SPLICE_SITE_COLORS = {"Acceptor": "#e68613", "Donor": "#4c78a8"}
DPI = 300


def process_data():
    """Load high-quality library variants with SpliceAI scores."""
    data = pd.read_csv(INPUT_TABLE)
    data = data.loc[data["quality_genes"].eq("good")].copy()
    data["RNA_degradation"] = data["RNA_degradation"].str.title()
    data["splice_site"] = pd.Categorical(
        data["splice_site"], categories=SPLICE_SITE_ORDER, ordered=True
    )
    return data[["gene", "RNA_degradation", "score", "splice_site"]].dropna()


def save_source_data(data, source_path):
    """Save the SpliceAI observations plotted in FigS14d."""
    data.to_csv(source_path, index=False)


def load_source_data(source_path):
    """Load FigS14d source data."""
    return pd.read_csv(source_path)


def plot_from_table(data, axis=None, title=None):
    """Plot SpliceAI scores by RNA degradation status and splice-site type."""
    owns_figure = axis is None
    if owns_figure:
        figure, axis = plt.subplots(figsize=(5, 4))
    else:
        figure = axis.figure
    degradation_order = ("No", "Yes")
    degradation_labels = ("NMD-evading", "NMD-triggering")
    box_data = []
    positions = []
    colors = []
    labels = []
    for degradation_index, degradation in enumerate(degradation_order):
        for splice_index, splice_site in enumerate(SPLICE_SITE_ORDER):
            values = data.loc[
                data["RNA_degradation"].eq(degradation)
                & data["splice_site"].eq(splice_site),
                "score",
            ].dropna()
            box_data.append(values)
            positions.append(degradation_index + (splice_index - 0.5) * 0.34)
            colors.append(SPLICE_SITE_COLORS[splice_site])
            labels.append(splice_site)

    boxes = axis.boxplot(
        box_data,
        positions=positions,
        widths=0.28,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "black", "linewidth": 1.2},
    )
    for box, color in zip(boxes["boxes"], colors):
        box.set_facecolor(color)
        box.set_alpha(0.85)

    handles = [
        plt.Line2D([0], [0], color=SPLICE_SITE_COLORS[splice_site], linewidth=8)
        for splice_site in SPLICE_SITE_ORDER
    ]
    axis.legend(
        handles,
        SPLICE_SITE_ORDER,
        title="Splice Site",
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        frameon=False,
    )
    axis.set_xticks(range(len(degradation_order)))
    axis.set_xticklabels(degradation_labels)
    axis.set_xlabel("Minigenes")
    axis.set_ylabel("SpliceAI score")
    if title:
        axis.set_title(title, fontsize=12, fontweight="bold")
    axis.set_ylim(0, 0.6)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    if owns_figure:
        figure.tight_layout()
    return figure


def main(figure_label=None, figure_number=None, regenerate=False):
    """Generate FigS14d through the manuscript figure API."""
    paths = get_paths(SCRIPT_NAME, figure_label, figure_number, ".csv")
    if paths.is_manuscript_mode and paths.source_data.exists() and not regenerate:
        data = load_source_data(paths.source_data)
    else:
        data = process_data()
        if paths.is_manuscript_mode:
            save_source_data(data, paths.source_data)
    figure = plot_from_table(data)
    figure.savefig(paths.figure_png, dpi=DPI, bbox_inches="tight")
    figure.savefig(paths.figure_pdf, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()