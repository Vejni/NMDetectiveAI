"""Clustered heatmap of start-proximal sigmoid parameters for Fig. 4g."""

import pandas as pd
import numpy as np
import seaborn as sns
from loguru import logger
from matplotlib.colors import LinearSegmentedColormap
from sklearn.preprocessing import StandardScaler

from NMD.config import TABLES_DIR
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


def plot_clustered_heatmap(params_df: pd.DataFrame):
    """Create the legacy parameter heatmap with the new cluster annotation."""
    scaled_values = StandardScaler().fit_transform(params_df[PARAM_COLS])
    scaled_df = pd.DataFrame(
        scaled_values, index=params_df.index, columns=PARAM_COLS,
    )
    ordered_indices = []
    for cluster in sorted(params_df["cluster"].unique()):
        cluster_indices = params_df.index[params_df["cluster"] == cluster]
        if len(cluster_indices) > 2:
            from scipy.cluster.hierarchy import leaves_list, linkage

            order = leaves_list(linkage(scaled_df.loc[cluster_indices], method="ward"))
            cluster_indices = cluster_indices[order]
        ordered_indices.extend(cluster_indices)

    ordered_df = params_df.loc[ordered_indices].reset_index(drop=True)
    heatmap_data = pd.DataFrame(
        StandardScaler().fit_transform(ordered_df[PARAM_COLS]).T,
        index=PARAM_LABELS,
        columns=ordered_df["gene"].values,
    )
    cluster_palette = {
        cluster: CLUSTER_COLORS[cluster - 1]
        for cluster in sorted(ordered_df["cluster"].unique())
    }
    gene_cluster_colors = pd.Series(
        ordered_df["cluster"].values, index=ordered_df["gene"].values,
    ).map(cluster_palette)
    cmap = LinearSegmentedColormap.from_list(
        "nmd_efficiency", ["#022778", "white", "#ff9e9d"], N=100,
    )

    grid = sns.clustermap(
        heatmap_data,
        cmap=cmap,
        center=0,
        figsize=(20, 4),
        linewidths=0.5,
        linecolor="white",
        yticklabels=True,
        xticklabels=True,
        row_cluster=False,
        col_cluster=False,
        col_colors=gene_cluster_colors,
        cbar_pos=(0.11, 0.2, 0.015, 0.6),
        cbar_kws={"label": "Standardized value"},
    )

    grid.ax_heatmap.tick_params(axis="y", labelsize=16)
    grid.ax_heatmap.tick_params(axis="x", labelsize=12, rotation=90)
    grid.ax_heatmap.set_yticklabels(
        [label.get_text() for label in grid.ax_heatmap.get_yticklabels()],
        va="center",
        rotation=20,
        fontsize=16,
    )
    grid.ax_heatmap.set_title(
        f"Clusters of start-proximal NMD evasion profiles (n={len(params_df)})",
        fontsize=18,
        pad=4,
        weight="bold",
        y=1.04,
    )

    cluster_sizes = ordered_df.groupby("cluster", sort=True).size().to_numpy()
    for boundary in np.cumsum(cluster_sizes)[:-1]:
        grid.ax_heatmap.axvline(boundary, color="black", linewidth=1.5)
        grid.ax_col_colors.axvline(boundary, color="black", linewidth=1.5)

    for label in grid.ax_heatmap.get_xticklabels():
        gene_name = label.get_text()
        if gene_name in HIGHLIGHT_GENES:
            index = HIGHLIGHT_GENES.index(gene_name)
            label.set_color(GENE_COLORS[index])
            label.set_weight("bold")
            label.set_fontsize(14)

    return grid


def main(
    figure_label: str | None = None,
    figure_number: str | None = None,
    regenerate: bool = False,
):
    """Generate the parameter heatmap for profile-based clusters.

    Args:
        figure_label: Panel label when called from the manuscript app.
        figure_number: Figure number when called from the manuscript app.
        regenerate: If False and source data exists, load it instead of recomputing.
    """
    paths = get_paths(SCRIPT_NAME, figure_label=figure_label, figure_number=figure_number)

    if not regenerate and paths.source_data.exists():
        logger.info(f"Loading existing source data from {paths.source_data}")
        params_df = pd.read_csv(paths.source_data)
    else:
        params_df = _load_data()
        params_df[["gene"] + PARAM_COLS + ["cluster"]].to_csv(
            paths.source_data, index=False,
        )
        logger.info(f"Saved source data to {paths.source_data}")

    for cluster in sorted(params_df["cluster"].unique()):
        count = (params_df["cluster"] == cluster).sum()
        logger.info(f"Cluster {cluster}: {count} genes")

    grid = plot_clustered_heatmap(params_df)
    grid.savefig(paths.figure_png, dpi=300, bbox_inches="tight")
    grid.savefig(paths.figure_pdf, bbox_inches="tight")
    logger.info(f"Saved figure to {paths.figure_png}")
    grid.fig.clf()

    logger.success("Clustering heatmap complete!")


if __name__ == "__main__":
    main()
