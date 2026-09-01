"""Plot raw RNA-level observations from the long-exon DMS experiment."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from NMD.config import RAW_DATA_DIR
from NMD.manuscript.output import get_paths


SCRIPT_NAME = "DMS_LE_raw"
INPUT_TABLE = RAW_DATA_DIR / "DMS" / "LE.csv"
EXON_LENGTHS = (
    "125bps", "250bps", "500bps", "750bps", "1000bps", "1500bps",
    "2500bps", "3000bps", "3426bps",
)
STOP_COLORS = {
    "UAA": "#2ca25f",
    "UAG": "#333333",
    "UGA": "#63a9f2",
}
FIGURE_SIZE = (9, 8)
DPI = 300
FIFTY_NT_BOUNDARY_PTC = 81.5
REGRESSION_EXCLUDED_PTC = 82


def process_data():
    """Load raw long-exon DMS fitness scores for the plotted exon lengths."""
    data = pd.read_csv(INPUT_TABLE)
    data = data[data["exon_length"].isin(EXON_LENGTHS)].copy()
    return data[[
        "exon_length", "stop_type", "PTC", "fitness", "sigma", "fifty_nt_boundary",
    ]].sort_values(["exon_length", "stop_type", "PTC"])


def save_source_data(data, source_path):
    """Save all raw DMS values and DiMSum errors plotted in FigS8."""
    data.to_csv(source_path, index=False)


def load_source_data(source_path):
    """Load the FigS8 raw DMS source data."""
    return pd.read_csv(source_path)


def plot_from_table(data, container=None, panel_label=None):
    """Plot raw long-exon RNA levels by exon length and stop codon type."""
    owns_figure = container is None
    figure = plt.figure(figsize=FIGURE_SIZE) if owns_figure else container
    axes = figure.subplots(3, 3, squeeze=False)

    for index, (axis, exon_length) in enumerate(zip(axes.ravel(), EXON_LENGTHS)):
        exon_data = data[data["exon_length"] == exon_length]
        for stop_type, color in STOP_COLORS.items():
            values = exon_data[exon_data["stop_type"] == stop_type].dropna(
                subset=["fitness", "sigma"]
            )
            axis.errorbar(
                values["PTC"],
                values["fitness"],
                yerr=values["sigma"],
                fmt="o-",
                color=color,
                markersize=2.5,
                linewidth=0.8,
                capsize=1.5,
                alpha=0.8,
                label=stop_type,
            )

            regression_data = values[values["PTC"] != REGRESSION_EXCLUDED_PTC]
            if len(regression_data) > 1:
                slope, intercept = np.polyfit(
                    regression_data["PTC"], regression_data["fitness"], 1
                )
                x_values = np.array([
                    regression_data["PTC"].min(), regression_data["PTC"].max(),
                ])
                axis.plot(
                    x_values,
                    slope * x_values + intercept,
                    color=color,
                    linewidth=1.5,
                    zorder=3,
                )

        axis.axvline(
            FIFTY_NT_BOUNDARY_PTC,
            color="gray",
            linestyle=(0, (2, 2)),
            linewidth=1,
        )
        title = f"{exon_length.replace('bps', ' bp')} exon"
        if index == 0 and panel_label:
            title = f"{panel_label}  {title}"
        axis.set_title(title, fontsize=13, pad=3, loc="left", fontweight="bold")
        axis.tick_params(labelsize=10)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    figure.supylabel("RNA levels", fontsize=17, x=0.02)
    figure.supxlabel("PTC position from 5' to 3' (codons)", fontsize=17, y=0.02)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        title="Stop type",
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        frameon=False,
        handlelength=1,
        columnspacing=0.7,
        fontsize=12,
        title_fontsize=13,
    )
    if owns_figure:
        figure.tight_layout(rect=(0.04, 0.04, 1, 0.94), h_pad=1.1, w_pad=0.8)
    else:
        figure.subplots_adjust(
            left=0.07, right=0.98, bottom=0.08, top=0.9,
            hspace=0.35, wspace=0.25,
        )
    return figure


def main(figure_label=None, figure_number=None, regenerate=False):
    """Generate FigS8 through the manuscript figure API."""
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