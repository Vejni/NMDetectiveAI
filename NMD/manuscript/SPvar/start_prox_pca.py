"""
PCA scatter plot of DMS SP fitness data (Fig 6c).

Reads the pre-computed PCA matrix (TABLES_DIR/SP/pca_matrix.csv) produced by
``dms_pca_analysis.main()`` and plots PC1 vs PC2 with highlighted genes.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from loguru import logger
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from NMD.config import TABLES_DIR
from NMD.manuscript import figstyle
from NMD.manuscript.output import get_paths

SCRIPT_NAME = "start_prox_pca"

# Genes to highlight
HIGHLIGHT_GENES = ["TP53", "MTOR"]
GENE_COLORS = ["#e41a1c", "#377eb8"]


def _load_pca_data() -> pd.DataFrame:
    """Load PCA matrix and return a 2-column (PC1, PC2) DataFrame."""
    pca_file = TABLES_DIR / "SP" / "pca_matrix.csv"
    if not pca_file.exists():
        raise FileNotFoundError(
            f"PCA matrix not found at {pca_file}. Run dms_pca_analysis.main() first."
        )
    pca_full = pd.read_csv(pca_file, index_col=0)
    pca_df = pca_full[["PC1", "PC2"]].copy()
    return pca_df


def _load_explained_variance() -> tuple[float, float]:
    """Compute PC1 and PC2 variance ratios from the LOESS matrix."""
    matrix_file = TABLES_DIR / "SP" / "loess_interpolated_matrix.csv"
    if not matrix_file.exists():
        raise FileNotFoundError(
            f"LOESS matrix not found at {matrix_file}. Run dms_pca_analysis.main() first."
        )
    matrix = pd.read_csv(matrix_file, index_col=0)
    scaled_matrix = StandardScaler().fit_transform(matrix)
    variance_ratio = PCA(n_components=2).fit(scaled_matrix).explained_variance_ratio_
    return tuple(variance_ratio)


# Colours of the extreme genes match their curves in Fig. 4b
EXTREME_COLORS = {"EPHA5": "#4daf4a", "STK11": "#ff7f00", "NSD1": "#a65628", "ZFHX3": "#f781bf"}


def plot_pca(pca_df: pd.DataFrame, explained_variance: tuple[float, float]):
    """Fig. 4c: PC1 and PC2 of the LOESS-interpolated DMS profiles of 96 genes; TP53 and
    MTOR (circles) and the genes at the PC1/PC2 extremes (diamonds) are labelled."""
    from matplotlib.lines import Line2D

    fig, ax = figstyle.figure("Fig4", "c")
    highlight_mask = pca_df.index.isin(HIGHLIGHT_GENES)
    ax.scatter(pca_df.loc[~highlight_mask, "PC1"], pca_df.loc[~highlight_mask, "PC2"],
               c="lightgray", s=6, alpha=0.8, linewidths=0, zorder=2)

    labelled = []
    for gene, color in zip(HIGHLIGHT_GENES, GENE_COLORS):
        labelled.append((gene, color, "o", "selected gene"))
    extremes = {"PC1 max": pca_df["PC1"].idxmax(), "PC1 min": pca_df["PC1"].idxmin(),
                "PC2 max": pca_df["PC2"].idxmax(), "PC2 min": pca_df["PC2"].idxmin()}
    for kind, gene in extremes.items():
        if gene not in HIGHLIGHT_GENES:
            labelled.append((gene, EXTREME_COLORS.get(gene, "black"), "D", kind))

    for gene, color, marker, _ in labelled:
        x, y = pca_df.loc[gene, "PC1"], pca_df.loc[gene, "PC2"]
        ax.scatter(x, y, c=color, s=16 if marker == "o" else 13, marker=marker,
                   edgecolors="black", linewidths=0.4, zorder=10)
        ax.annotate(gene, (x, y), xytext=(3, 2), textcoords="offset points",
                    fontsize=figstyle.SMALL_PT, fontweight="bold", zorder=11)

    ax.set_xlabel(f"PC1 ({explained_variance[0] * 100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({explained_variance[1] * 100:.1f}% variance)")
    ax.grid(True, alpha=0.3)
    ax.margins(x=0.08, y=0.12)
    ax.legend(handles=[
        Line2D([], [], marker="o", linestyle="none", markersize=2.5, markerfacecolor="lightgray",
               markeredgewidth=0, label="Other genes"),
        Line2D([], [], marker="D", linestyle="none", markersize=2.5, markerfacecolor="white",
               markeredgecolor="black", markeredgewidth=0.4, label="PC1/PC2 extreme"),
    ], loc="lower right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.85)

    table = pca_df[["PC1", "PC2"]].reset_index()
    table.columns = ["gene", "PC1", "PC2"]
    kinds = {gene: kind for gene, _, _, kind in labelled}
    table["annotation"] = table["gene"].map(kinds).fillna("")
    variance = pd.DataFrame({"component": ["PC1", "PC2"], "variance explained": list(explained_variance)})
    figstyle.attach_data(fig, {"4c": table, "4c variance explained": variance})
    return fig


def main(
    figure_label: str | None = None,
    figure_number: str | None = None,
    regenerate: bool = False,
):
    """Generate Fig. 4c.

    Args:
        figure_label: Panel label when called from the manuscript app.
        figure_number: Figure number when called from the manuscript app.
        regenerate: If False and source data exists, draw from it (the file is not rewritten).
    """
    paths = get_paths(
        script_name=SCRIPT_NAME,
        figure_label=figure_label,
        figure_number=figure_number,
    )

    if not regenerate and paths.source_data.exists():
        logger.info(f"Loading existing source data from {paths.source_data}")
        pca_df = pd.read_csv(paths.source_data, index_col="gene")
    else:
        pca_df = _load_pca_data()
        pca_df.index.name = "gene"
        pca_df.to_csv(paths.source_data)
        logger.info(f"Saved source data to {paths.source_data}")

    explained_variance = _load_explained_variance()
    fig = plot_pca(pca_df, explained_variance)
    pdf = figstyle.save(fig, "Fig4", "c")
    logger.success(f"Fig. 4c saved: {pdf}")


if __name__ == "__main__":
    main()
