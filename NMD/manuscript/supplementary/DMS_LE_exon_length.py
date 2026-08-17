"""Plot long-exon DMS RNA levels across exon lengths at fixed PTC positions."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from NMD.config import RAW_DATA_DIR
from NMD.manuscript.output import get_paths


SCRIPT_NAME = "DMS_LE_exon_length"
INPUT_TABLE = RAW_DATA_DIR / "DMS" / "LE.csv"
EXON_LENGTHS = (
    "125bps", "250bps", "500bps", "750bps", "1000bps", "1500bps",
    "2500bps", "3000bps", "3426bps",
)
PTC_POSITIONS = (61, 62, 63, 66, 68, 71, 76, 77, 78, 79, 80, 81)
STOP_COLORS = {
    "UAA": "#2ca25f",
    "UAG": "#333333",
    "UGA": "#63a9f2",
}
FIGURE_SIZE = (12, 5)
DPI = 300


def process_data():
    """Load raw LE DMS scores for fixed-position exon-length comparisons."""
    data = pd.read_csv(INPUT_TABLE)
    data = data[
        data["exon_length"].isin(EXON_LENGTHS)
        & data["PTC"].isin(PTC_POSITIONS)
    ].copy()
    data["exon_length_index"] = data["exon_length"].map(
        {exon_length: index for index, exon_length in enumerate(EXON_LENGTHS, 1)}
    )
    return data[[
        "exon_length", "exon_length_index", "stop_type", "PTC", "fitness", "sigma",
    ]].sort_values(["PTC", "stop_type", "exon_length_index"])


def save_source_data(data, source_path):
    """Save every raw score and DiMSum error plotted in FigS9a."""
    data.to_csv(source_path, index=False)


def load_source_data(source_path):
    """Load FigS9a source data."""
    return pd.read_csv(source_path)


def plot_from_table(data):
    """Plot RNA levels across exon-length libraries for fixed PTC positions."""
    figure, axes = plt.subplots(2, 6, figsize=FIGURE_SIZE, squeeze=False)

    for axis, ptc_position in zip(axes.ravel(), PTC_POSITIONS):
        panel_data = data[data["PTC"] == ptc_position]
        for stop_type, color in STOP_COLORS.items():
            values = panel_data[panel_data["stop_type"] == stop_type].dropna(
                subset=["fitness", "sigma"]
            )
            axis.errorbar(
                values["exon_length_index"],
                values["fitness"],
                yerr=values["sigma"],
                fmt="o-",
                color=color,
                markersize=2.5,
                linewidth=0.8,
                capsize=1.5,
                alpha=0.85,
                label=stop_type,
            )
            if len(values) > 1:
                slope, intercept = np.polyfit(
                    values["exon_length_index"], values["fitness"], 1
                )
                x_values = np.array([
                    values["exon_length_index"].min(),
                    values["exon_length_index"].max(),
                ])
                axis.plot(
                    x_values,
                    slope * x_values + intercept,
                    color=color,
                    linewidth=1.5,
                    zorder=3,
                )

        axis.set_title(f"PTC {ptc_position}", fontsize=9, pad=2)
        axis.set_xticks(sorted(panel_data["exon_length_index"].unique()))
        axis.tick_params(labelsize=8)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    figure.supylabel("RNA levels", fontsize=14, x=0.02)
    figure.supxlabel("Exon length library", fontsize=14, y=0.03)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        title="Stop type",
        loc="center left",
        bbox_to_anchor=(0.98, 0.5),
        frameon=False,
        handlelength=1,
    )
    figure.tight_layout(rect=(0.04, 0.07, 0.94, 1), h_pad=1.1, w_pad=0.8)
    return figure


def main(figure_label=None, figure_number=None, regenerate=False):
    """Generate FigS9a through the manuscript figure API."""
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