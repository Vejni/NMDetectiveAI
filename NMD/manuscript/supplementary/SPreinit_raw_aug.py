"""Plot raw UGA start-proximal DMS RNA levels by PTC-AUG distance."""

import matplotlib.pyplot as plt
from matplotlib import colormaps
import pandas as pd

from NMD.config import RAW_DATA_DIR
from NMD.manuscript.output import get_paths


SCRIPT_NAME = "SPreinit_raw_aug"
INPUT_TABLE = RAW_DATA_DIR / "DMS" / "BRCA1_SPR.csv"
INTERCISTRONIC_DISTANCES = (0, 1, 5, 10, 20, 30, 40, 50, 60, 70, 80)
DPI = 300


def process_data():
    """Load raw UGA DMS variants with selected downstream-AUG distances."""
    data = pd.read_csv(INPUT_TABLE, index_col=0)
    data = data[
        data["stop_type"].eq("UGA")
        & data["PTC_AUG_dist"].isin(INTERCISTRONIC_DISTANCES)
        & data["WT"].ne(True)
    ].copy()
    return data[["uORF_length", "PTC_AUG_dist", "fitness", "sigma"]].sort_values(
        ["PTC_AUG_dist", "uORF_length"]
    )


def save_source_data(data, source_path):
    """Save raw DMS measurements and DiMSum errors for FigS14b."""
    data.to_csv(source_path, index=False)


def load_source_data(source_path):
    """Load FigS14b source data."""
    return pd.read_csv(source_path)


def plot_from_table(data, axis=None, title=None):
    """Plot UGA RNA levels along the PTC axis by intercistronic distance."""
    owns_figure = axis is None
    if owns_figure:
        figure, axis = plt.subplots(figsize=(6, 4))
    else:
        figure = axis.figure
    colors = colormaps["turbo"]
    for index, distance in enumerate(INTERCISTRONIC_DISTANCES):
        values = data[data["PTC_AUG_dist"] == distance]
        if values.empty:
            continue
        axis.errorbar(
            values["uORF_length"], values["fitness"], yerr=values["sigma"],
            fmt="o-", color=colors(index / (len(INTERCISTRONIC_DISTANCES) - 1)),
            markersize=2.5, linewidth=0.8, capsize=1.5, alpha=0.85,
            label=str(distance),
        )
    axis.set_xlabel("PTC position from 5' to 3' (codons)", fontsize=12)
    axis.set_ylabel("RNA levels", fontsize=12)
    if title:
        axis.set_title(title, fontsize=12, fontweight="bold")
    axis.legend(
        title="Intercistronic\ndistance", loc="upper right", ncol=2,
        frameon=False, handlelength=1, columnspacing=0.7, fontsize=8,
    )
    axis.tick_params(labelsize=10)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    if owns_figure:
        figure.tight_layout()
    return figure


def main(figure_label=None, figure_number=None, regenerate=False):
    """Generate FigS14b through the manuscript figure API."""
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