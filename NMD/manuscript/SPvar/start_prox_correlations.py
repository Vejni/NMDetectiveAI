"""
Correlation heatmap between PCA components and sigmoid parameters (Fig 6d).

Reads the pre-computed PCA matrix and sigmoid parameter table and shows the
Pearson correlation between each PC and each sigmoid parameter.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from loguru import logger

from NMD.config import TABLES_DIR
from NMD.manuscript import figstyle
from NMD.manuscript.output import get_paths

SCRIPT_NAME = "start_prox_correlations"

# Number of principal components to include
N_PCS = 4

FIGURE_SIZE = (12, 4)
DPI = 300


def _load_combined_data() -> pd.DataFrame:
    """Load and merge PCA matrix with sigmoid parameters."""
    pca_file = TABLES_DIR / "SP" / "pca_matrix.csv"
    sigmoid_file = TABLES_DIR / "SP" / "sigmoid_params_observations.csv"

    if not pca_file.exists():
        raise FileNotFoundError(f"PCA matrix not found at {pca_file}. Run dms_pca_analysis.main() first.")
    if not sigmoid_file.exists():
        raise FileNotFoundError(f"Sigmoid parameters not found at {sigmoid_file}. Run dms_sigmoid_fitting.fit_sigmoids_to_observations() first.")

    pca_df = pd.read_csv(pca_file, index_col=0)
    sigmoid_df = pd.read_csv(sigmoid_file).set_index("gene")[["A", "K", "B", "M", "r2"]]

    combined = pca_df.join(sigmoid_df, how="inner").dropna()
    logger.info(f"Combined dataset: {len(combined)} genes")
    return combined


def plot_correlation_heatmap(df: pd.DataFrame):
    """Fig. 4d: Pearson correlation (pandas .corr) across 96 genes between the scores on
    PC1-PC4 and the 4-parameter logistic fit parameters and fit R2."""
    row_features = [f"PC{i+1}" for i in range(N_PCS)]
    col_features = ["A", "K", "B", "M", "r2"]
    col_labels = ["Min NMDeff", "Max NMDeff", "Steepness", "Midpoint", "Sigmoid R\u00b2"]

    corr = np.array([[df[pc].corr(df[feat]) for feat in col_features] for pc in row_features])
    corr_df = pd.DataFrame(corr, index=row_features, columns=col_labels)

    fig, ax = figstyle.figure("Fig4", "d")
    cmap = LinearSegmentedColormap.from_list("custom", ["#022778", "white", "#ff9e9d"], N=100)
    mesh = ax.pcolormesh(corr, cmap=cmap, vmin=-1, vmax=1, edgecolors="white", linewidth=0.5)
    for i in range(corr.shape[0]):
        for j in range(corr.shape[1]):
            value = corr[i, j]
            ax.text(j + 0.5, i + 0.5, f"{value:.2f}".replace("-", "\u2212"), ha="center", va="center",
                    fontsize=figstyle.SMALL_PT, color="white" if value < -0.55 else "black")
    ax.set_xticks(np.arange(len(col_labels)) + 0.5, col_labels)
    ax.set_yticks(np.arange(len(row_features)) + 0.5, row_features)
    ax.invert_yaxis()
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(mesh, ax=ax, pad=0.015, fraction=0.04, aspect=12, ticks=[-1, 0, 1])
    cbar.set_label("Pearson r")
    cbar.outline.set_linewidth(figstyle.LINE_PT)
    cbar.ax.tick_params(width=figstyle.LINE_PT)
    cbar.solids.set_rasterized(False)

    long = corr_df.reset_index(names="component").melt(
        id_vars="component", var_name="feature", value_name="Pearson r")
    figstyle.attach_data(fig, {"4d": long})
    return fig


def main(
    figure_label: str | None = None,
    figure_number: str | None = None,
    regenerate: bool = False,
):
    """Generate Fig. 4d.

    Args:
        figure_label: Panel label when called from the manuscript app.
        figure_number: Figure number when called from the manuscript app.
        regenerate: If False and source data exists, draw from it (the file is not rewritten).
    """
    paths = get_paths(SCRIPT_NAME, figure_label=figure_label, figure_number=figure_number)

    if not regenerate and paths.source_data.exists():
        logger.info(f"Loading existing source data from {paths.source_data}")
        df = pd.read_csv(paths.source_data, index_col="gene")
    else:
        df = _load_combined_data()
        df.index.name = "gene"
        df.to_csv(paths.source_data)
        logger.info(f"Saved source data to {paths.source_data}")

    fig = plot_correlation_heatmap(df)
    pdf = figstyle.save(fig, "Fig4", "d")
    logger.success(f"Fig. 4d saved: {pdf}")


if __name__ == "__main__":
    main()
