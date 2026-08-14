import pandas as pd
from matplotlib import pyplot as plt
from statsmodels.nonparametric.smoothers_lowess import lowess

from NMD.config import RAW_DATA_DIR
from NMD.manuscript.output import get_paths


SCRIPT_NAME = "SP_all_raw"
INPUT_TABLE = RAW_DATA_DIR / "DMS" / "SP.csv"
FIGURE_SIZE = (24, 22)
DPI = 300

def process_data():
    """Load all SP rows and mark wild-type observations."""
    dms = pd.read_csv(INPUT_TABLE)
    dms["is_wild_type"] = dms["wild_type"].eq("yes")
    return dms[[
        "gene", "PTCposition", "fitness", "quality_genes", "is_wild_type"
    ]].sort_values(["gene", "is_wild_type", "PTCposition"])


def save_source_data(data, source_path):
    """Save the plotted SP variant values and wild-type markers."""
    data.to_csv(source_path, index=False)


def load_source_data(source_path):
    """Load FigS12 source data."""
    return pd.read_csv(source_path)


def plot_from_table(data, paths):
    """Plot one raw-fitness profile subplot for every gene."""
    genes = sorted(data["gene"].unique())
    n_cols = 10
    n_rows = (len(genes) + n_cols - 1) // n_cols
    figure, axes = plt.subplots(
        n_rows, n_cols, figsize=FIGURE_SIZE, sharex=True, sharey=True,
        squeeze=False,
    )
    axes = axes.ravel()
    for index, gene in enumerate(genes):
        axis = axes[index]
        gene_data = data[data["gene"] == gene]
        variants = gene_data[~gene_data["is_wild_type"]]
        wild_type = gene_data[gene_data["is_wild_type"]]
        axis.scatter(
            variants["PTCposition"], variants["fitness"],
            s=5, alpha=0.7, color="tab:blue",
        )
        if len(variants) > 10:
            loess_fit = lowess(variants["fitness"], variants["PTCposition"], frac=0.3)
            axis.plot(loess_fit[:, 0], loess_fit[:, 1], color="tab:red", linewidth=1)
        axis.scatter(
            wild_type["PTCposition"], wild_type["fitness"],
            marker="*", s=55, color="red", edgecolors="black", linewidths=0.3,
            zorder=4,
        )
        is_quality_gene = gene_data["quality_genes"].eq("good").any()
        axis.set_title(gene, fontsize=9, fontweight="bold" if is_quality_gene else "normal")
        axis.tick_params(labelsize=7)
        axis.set_xlabel("")
        axis.set_ylabel("")

    for axis in axes[len(genes):]:
        figure.delaxes(axis)
    figure.supxlabel("PTC position", fontsize=12)
    figure.supylabel("RNA levels", fontsize=12, x=0.005)
    figure.tight_layout(rect=(0.04, 0.03, 1, 1))
    figure.subplots_adjust(wspace=0.2, hspace=0.4)
    figure.savefig(paths.figure_png, dpi=DPI, bbox_inches="tight")
    figure.savefig(paths.figure_pdf, bbox_inches="tight")
    plt.close(figure)


def main(figure_label=None, figure_number=None, regenerate=False):
    """Generate FigS12 through the manuscript figure API."""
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
    plot_from_table(data, paths)


if __name__ == "__main__":
    main()