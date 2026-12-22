"""Clustered heatmap of start-proximal sigmoid parameters for Fig. 4g."""

import pandas as pd
import numpy as np
import seaborn as sns
from loguru import logger
from matplotlib.colors import LinearSegmentedColormap
from sklearn.preprocessing import StandardScaler

from NMD.config import TABLES_DIR
from NMD.manuscript import figstyle
from NMD.manuscript.output import get_paths

SCRIPT_NAME = "start_prox_clustering"

# Input paths (produced by analysis scripts)
SIGMOID_PARAMS_FILE = TABLES_DIR / "SP" / "sigmoid_params_observations.csv"
CLUSTER_TABLE = TABLES_DIR / "SP" / "cluster_assignments.csv"

# Visualisation parameters
PARAM_COLS = ["A", "K", "B", "M", "r2"]
PARAM_LABELS = ["Min NMDeff", "Max NMDeff", "Steepness", "Midpoint", "Sigmoid R²"]
HIGHLIGHT_GENES = ["TP53", "MTOR", "EPHA5", "STK11", "NSD1", "ZFHX3"]
GENE_COLORS = ["#e41a1c", "#377eb8", "#4daf4a", "#ff7f00", "#a65628", "#f781bf"]
CLUSTER_COLORS = ["#C23B23", "#2778FF", "#6A4C93"]


def _load_data() -> pd.DataFrame:
    """Load sigmoid parameters and profile-based cluster assignments."""
    if not SIGMOID_PARAMS_FILE.exists():
        raise FileNotFoundError(
            f"Sigmoid parameters not found at {SIGMOID_PARAMS_FILE}. "
            "Run NMD.analysis.dms_sigmoid_fitting first."
        )
    if not CLUSTER_TABLE.exists():
        raise FileNotFoundError(
            f"Cluster assignments not found at {CLUSTER_TABLE}. "
            "Run NMD.analysis.start_prox_clustering.main() first."
        )

    params_df = pd.read_csv(SIGMOID_PARAMS_FILE)
    clusters_df = pd.read_csv(CLUSTER_TABLE)
    merged = params_df.merge(
        clusters_df, on="gene", how="inner", validate="one_to_one",
    )
    logger.info(f"Loaded {len(merged)} genes with sigmoid parameters and clusters")
    return merged


CLUSTER_LABELS = {1: "Strong early evasion", 2: "Moderate early evasion", 3: "Weak or absent early evasion"}


def plot_clustered_heatmap(params_df: pd.DataFrame):
    """Fig. 4g: logistic fit parameters of 96 genes, standardized across genes; genes grouped
    by DMS profile cluster (colour bar) and ordered within each cluster by Ward linkage."""
    from scipy.cluster.hierarchy import leaves_list, linkage
    from matplotlib.colors import ListedColormap

    params_df = params_df.reset_index(drop=True)
    scaled_df = pd.DataFrame(StandardScaler().fit_transform(params_df[PARAM_COLS]),
                             index=params_df.index, columns=PARAM_COLS)
    ordered_indices = []
    for cluster in sorted(params_df["cluster"].unique()):
        cluster_indices = params_df.index[params_df["cluster"] == cluster]
        if len(cluster_indices) > 2:
            order = leaves_list(linkage(scaled_df.loc[cluster_indices], method="ward"))
            cluster_indices = cluster_indices[order]
        ordered_indices.extend(cluster_indices)
    ordered_df = params_df.loc[ordered_indices].reset_index(drop=True)
    values = StandardScaler().fit_transform(ordered_df[PARAM_COLS]).T
    genes = ordered_df["gene"].to_numpy()
    clusters = ordered_df["cluster"].to_numpy()

    fig, (ax_bar, ax) = figstyle.figure("Fig4", "g", nrows=2, ncols=1, sharex=True,
                                        gridspec_kw={"height_ratios": [1, 6.5]})
    cmap = LinearSegmentedColormap.from_list("nmd_efficiency", ["#022778", "white", "#ff9e9d"], N=100)
    limit = np.abs(values).max()
    mesh = ax.pcolormesh(values, cmap=cmap, vmin=-limit, vmax=limit, edgecolors="white", linewidth=0.2)
    ax.invert_yaxis()
    ax.set_yticks(np.arange(len(PARAM_LABELS)) + 0.5, PARAM_LABELS)
    ax.set_xticks(np.arange(len(genes)) + 0.5, genes, rotation=90, fontsize=5)
    ax.tick_params(length=0, pad=1)
    for label in ax.get_xticklabels():
        if label.get_text() in HIGHLIGHT_GENES:
            label.set_color(GENE_COLORS[HIGHLIGHT_GENES.index(label.get_text())])
            label.set_fontweight("bold")

    ax_bar.pcolormesh(clusters[None, :] - 1, cmap=ListedColormap(CLUSTER_COLORS), vmin=-0.5,
                      vmax=len(CLUSTER_COLORS) - 0.5, edgecolors="white", linewidth=0.2)
    ax_bar.set_yticks([0.5], ["Cluster"])
    ax_bar.tick_params(length=0, pad=1, labelbottom=False)
    boundaries = np.cumsum(ordered_df.groupby("cluster", sort=True).size().to_numpy())[:-1]
    for a in (ax, ax_bar):
        for spine in a.spines.values():
            spine.set_visible(False)
        for boundary in boundaries:
            a.axvline(boundary, color="black", linewidth=0.8)

    cbar = fig.colorbar(mesh, ax=[ax_bar, ax], pad=0.005, fraction=0.012, aspect=10)
    cbar.set_label("Standardized value", fontsize=5)
    cbar.outline.set_linewidth(figstyle.LINE_PT)
    cbar.ax.tick_params(width=figstyle.LINE_PT, labelsize=5)
    cbar.solids.set_rasterized(False)

    table = ordered_df[["gene", "cluster"] + PARAM_COLS].rename(columns=dict(zip(PARAM_COLS, PARAM_LABELS)))
    table.insert(2, "cluster name", table["cluster"].map(CLUSTER_LABELS))
    for label, row in zip(PARAM_LABELS, values):
        table[f"{label} (standardized, plotted)"] = row
    table.insert(0, "column order", np.arange(1, len(table) + 1))
    figstyle.attach_data(fig, {"4g": table})
    return fig


def main(
    figure_label: str | None = None,
    figure_number: str | None = None,
    regenerate: bool = False,
):
    """Generate Fig. 4g.

    Args:
        figure_label: Panel label when called from the manuscript app.
        figure_number: Figure number when called from the manuscript app.
        regenerate: If False and source data exists, draw from it (the file is not rewritten).
    """
    paths = get_paths(SCRIPT_NAME, figure_label=figure_label, figure_number=figure_number)

    if not regenerate and paths.source_data.exists():
        logger.info(f"Loading existing source data from {paths.source_data}")
        params_df = pd.read_csv(paths.source_data)
    else:
        params_df = _load_data()
        params_df[["gene"] + PARAM_COLS + ["cluster"]].to_csv(paths.source_data, index=False)
        logger.info(f"Saved source data to {paths.source_data}")

    fig = plot_clustered_heatmap(params_df)
    pdf = figstyle.save(fig, "Fig4", "g")
    logger.success(f"Fig. 4g saved: {pdf}")


if __name__ == "__main__":
    main()
