"""Plot start-proximal LOESS prediction errors by downstream trinucleotide."""

import matplotlib.pyplot as plt
import pandas as pd

from NMD.config import RAW_DATA_DIR
from NMD.manuscript.output import get_paths


SCRIPT_NAME = "SPreinit_downstream_trinuc"
INPUT_TABLE = RAW_DATA_DIR / "DMS" / "genes_139.csv"
DPI = 300


def process_data():
    """Load NMD-sensitive gene-library variants and calculate LOESS residuals."""
    data = pd.read_csv(INPUT_TABLE, index_col=0, low_memory=False)
    data = data[data["fitness_gene_specific"] < 0].dropna(
        subset=["nt1to3_downPTC", "predicted"]
    ).copy()
    data = data[data["nt1to3_downPTC"].str.strip().ne("")]
    data["residual"] = data["fitness_gene_specific"] - data["predicted"]
    return data[["gene", "PTCposition", "nt1to3_downPTC", "residual"]].sort_values(
        "nt1to3_downPTC"
    )


def save_source_data(data, source_path):
    """Save all residuals plotted in FigS14c."""
    data.to_csv(source_path, index=False)


def load_source_data(source_path):
    """Load FigS14c source data."""
    return pd.read_csv(source_path)


def plot_from_table(data, axis=None, title=None):
    """Plot observed-minus-predicted RNA levels by downstream trinucleotide."""
    owns_figure = axis is None
    if owns_figure:
        figure, axis = plt.subplots(figsize=(8, 4))
    else:
        figure = axis.figure
    trinucleotides = sorted(data["nt1to3_downPTC"].unique())
    values = [
        data.loc[data["nt1to3_downPTC"] == trinucleotide, "residual"]
        for trinucleotide in trinucleotides
    ]
    boxplot = axis.boxplot(values, patch_artist=True, showfliers=False)
    for box in boxplot["boxes"]:
        box.set_facecolor("#b3b3b3")
    axis.axhline(0, color="red", linestyle="--", linewidth=1)
    axis.set_xticklabels(trinucleotides, rotation=90, fontsize=7)
    axis.set_xlabel("Three nucleotides downstream of the PTC", fontsize=12)
    axis.set_ylabel("Observed - predicted", fontsize=12)
    if title:
        axis.set_title(title, fontsize=12, fontweight="bold")
    axis.tick_params(axis="y", labelsize=10)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    if owns_figure:
        figure.tight_layout()
    return figure


def main(figure_label=None, figure_number=None, regenerate=False):
    """Generate FigS14c through the manuscript figure API."""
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