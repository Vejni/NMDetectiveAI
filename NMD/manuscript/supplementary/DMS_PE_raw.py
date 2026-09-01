"""Plot raw RNA-level observations from the penultimate exon DMS experiment."""

import matplotlib.pyplot as plt
import pandas as pd

from NMD.config import RAW_DATA_DIR
from NMD.manuscript.output import get_paths


SCRIPT_NAME = "DMS_PE_raw"
INPUT_TABLE = RAW_DATA_DIR / "DMS" / "PE.csv"
GENES = ("ATP7A", "BRCA1")
STOP_COLORS = {
    "UAA": "#2ca25f",
    "UAG": "#333333",
    "UGA": "#63a9f2",
}
FIGURE_SIZE = (14, 4)
DPI = 300
FIFTY_NT_BOUNDARY = -54


def process_data():
    """Load raw penultimate-exon DMS fitness scores for the plotted genes."""
    data = pd.read_csv(INPUT_TABLE)
    data = data[data["gene"].isin(GENES)].copy()
    return data[[
        "gene", "stop_type", "PTC_pos_rev", "nt_position", "fitness_TGG", "sigma",
    ]].sort_values(["gene", "stop_type", "nt_position"])


def save_source_data(data, source_path):
    """Save all raw DMS values and DiMSum errors plotted in FigS6."""
    data.to_csv(source_path, index=False)


def load_source_data(source_path):
    """Load the FigS6 raw DMS source data."""
    return pd.read_csv(source_path)


def plot_from_table(data, container=None, panel_label=None, panel_labels=None):
    """Plot raw RNA levels along the penultimate-exon PTC position axis."""
    owns_figure = container is None
    figure = plt.figure(figsize=FIGURE_SIZE) if owns_figure else container
    axes = figure.subplots(1, 2, sharey=False)

    for index, (axis, gene) in enumerate(zip(axes, GENES)):
        gene_data = data[data["gene"] == gene]
        for stop_type, color in STOP_COLORS.items():
            values = gene_data[gene_data["stop_type"] == stop_type]
            axis.errorbar(
                values["nt_position"],
                values["fitness_TGG"],
                yerr=values["sigma"],
                fmt="o-",
                color=color,
                markersize=3,
                linewidth=1,
                capsize=1.5,
                label=stop_type,
                alpha=0.9,
            )

        axis.axhline(0, color="gray", linestyle=(0, (2, 2)), linewidth=1)
        axis.axvline(
            FIFTY_NT_BOUNDARY,
            color="gray",
            linestyle=(0, (2, 2)),
            linewidth=1,
        )
        title = f"{gene} penultimate-exon DMS RNA levels"
        if panel_labels is not None:
            title = f"{panel_labels[index]}  {title}"
        axis.set_title(title, fontsize=14, pad=2, loc="left", fontweight="bold")
        axis.set_xlabel("PTC position 5'-3' (nts)", fontsize=12)
        axis.tick_params(labelsize=10)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    axes[0].set_ylabel("RNA levels", fontsize=12)
    handles, labels = axes[0].get_legend_handles_labels()
    if panel_label and panel_labels is None:
        axes[0].text(
            -0.08, 1.12, panel_label, transform=axes[0].transAxes,
            fontsize=16, fontweight="bold", va="top", ha="right",
        )
    figure.legend(
        handles,
        labels,
        title="Stop type",
        loc="upper center",
        bbox_to_anchor=(0.5, 1.08),
        ncol=3,
        frameon=False,
        handlelength=1,
        columnspacing=0.7,
    )
    if owns_figure:
        figure.tight_layout(rect=(0, 0, 1, 0.92), w_pad=2)
    else:
        figure.subplots_adjust(left=0.07, right=0.98, bottom=0.16, top=0.82, wspace=0.18)
    return figure


def main(figure_label=None, figure_number=None, regenerate=False):
    """Generate FigS6 through the manuscript figure API."""
    paths = get_paths(
        SCRIPT_NAME,
        figure_label=figure_label,
        figure_number=figure_number,
        source_data_ext=".csv",
    )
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