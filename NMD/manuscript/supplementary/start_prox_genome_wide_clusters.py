"""Genome-wide start-proximal NMD sigmoid clusters for FigS13."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from loguru import logger
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.preprocessing import StandardScaler

from NMD.analysis.dms_sigmoid_fitting import fit_logistic, logistic4
from NMD.analysis.genome_wide_sp_analysis import N_CLUSTERS, PARAM_COLS, load_gw_predictions
from NMD.config import MANUSCRIPT_TABLES_DIR
from NMD.manuscript.output import get_paths

SCRIPT_NAME = "start_prox_genome_wide_clusters"
N_EXAMPLES = 3
DPI = 300
MAX_LOGISTIC_GROWTH_RATE = 15.0  # Table S8 and Extended Data Fig. 7b-d use this cap
SLOPE_BOUND_TOLERANCE = 1e-6


def _fit_sigmoids(predictions: pd.DataFrame) -> pd.DataFrame:
    """Fit four-parameter sigmoids to all eligible genome-wide prediction curves."""
    rows = []
    for gene, gene_data in predictions.groupby("gene_name", sort=True):
        gene_data = gene_data.sort_values("cds_position")
        try:
            fit = fit_logistic(
                gene_data["cds_position"].to_numpy(),
                gene_data["prediction"].to_numpy(),
                max_slope=MAX_LOGISTIC_GROWTH_RATE,
            )
        except RuntimeError:
            continue
        rows.append({
            "gene": gene,
            "transcript_id": gene_data["transcript_id"].iloc[0],
            "A": fit["params"][0], "K": fit["params"][1],
            "B": fit["params"][2], "M": fit["params"][3],
            "slope_upper_bound": MAX_LOGISTIC_GROWTH_RATE,
            "slope_at_upper_bound": bool(
                np.isclose(
                    fit["params"][2],
                    MAX_LOGISTIC_GROWTH_RATE,
                    rtol=0,
                    atol=SLOPE_BOUND_TOLERANCE,
                )
            ),
            "r2": fit["r2"], "x_min": fit["x_min"], "x_max": fit["x_max"],
            "n_predictions": len(gene_data),
        })
    fits = pd.DataFrame(rows)
    logger.info(f"Fitted sigmoids for {len(fits)} genome-wide start-proximal curves")
    return fits


def _cluster_fits(fits: pd.DataFrame) -> pd.DataFrame:
    """Cluster fresh fits and label clusters from smallest to largest."""
    scaled = StandardScaler().fit_transform(fits[PARAM_COLS])
    result = fits.copy()
    result["cluster"] = fcluster(linkage(scaled, method="ward"), N_CLUSTERS, criterion="maxclust")
    size_order = result.groupby("cluster").size().sort_values().index
    result["cluster"] = result["cluster"].map({label: index for index, label in enumerate(size_order, 1)})
    logger.info(
        "Genome-wide clusters: " + ", ".join(
            f"{cluster}={count}"
            for cluster, count in result["cluster"].value_counts().sort_index().items()
        )
    )
    return result


def _select_examples(fits: pd.DataFrame) -> pd.DataFrame:
    """Select three curves closest to each cluster's standardized centroid."""
    selected = []
    for _, cluster_fits in fits.groupby("cluster", sort=True):
        scaled = StandardScaler().fit_transform(cluster_fits[PARAM_COLS])
        distances = np.linalg.norm(scaled - scaled.mean(axis=0), axis=1)
        selected.append(cluster_fits.assign(centroid_distance=distances).nsmallest(N_EXAMPLES, "centroid_distance"))
    return pd.concat(selected, ignore_index=True)


def _build_source_data(predictions: pd.DataFrame, fits: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Build complete source data for the selected curves and cluster summaries."""
    example_rows = []
    for fit in _select_examples(fits).itertuples():
        gene_data = predictions[predictions["gene_name"] == fit.gene].sort_values("cds_position")
        positions = gene_data["cds_position"].to_numpy()
        scaled = (positions - fit.x_min) / (fit.x_max - fit.x_min)
        example_rows.append(pd.DataFrame({
            "cluster": fit.cluster, "gene": fit.gene, "transcript_id": fit.transcript_id,
            "cds_position": positions, "prediction": gene_data["prediction"].to_numpy(),
            "fitted_prediction": logistic4(scaled, fit.A, fit.K, fit.B, fit.M),
        }))

    normalized_position = np.linspace(0, 1, 101)
    average_rows = []
    for cluster, cluster_fits in fits.groupby("cluster", sort=True):
        curves = np.array([
            logistic4(normalized_position, row.A, row.K, row.B, row.M)
            for row in cluster_fits.itertuples()
        ])
        average_rows.append(pd.DataFrame({
            "cluster": cluster, "normalized_cds_position": normalized_position,
            "mean_fitted_prediction": curves.mean(axis=0), "n_genes": len(cluster_fits),
            "mean_r2": cluster_fits["r2"].mean(),
        }))
    return {
        "sigmoid_parameters": fits,
        "example_predictions": pd.concat(example_rows, ignore_index=True),
        "cluster_averages": pd.concat(average_rows, ignore_index=True),
    }


def _save_source_data(source_data: dict[str, pd.DataFrame], output_path) -> None:
    """Save FigS13 plotting data in a standard multi-sheet workbook."""
    with pd.ExcelWriter(output_path) as writer:
        for sheet_name, data in source_data.items():
            data.to_excel(writer, sheet_name=sheet_name, index=False)


def _load_source_data(source_path) -> dict[str, pd.DataFrame]:
    """Load the FigS13 source-data workbook."""
    sheets = ("sigmoid_parameters", "example_predictions", "cluster_averages")
    return {sheet: pd.read_excel(source_path, sheet_name=sheet) for sheet in sheets}


def _save_supplementary_table(fits: pd.DataFrame) -> None:
    """Save fresh genome-wide sigmoid fits and cluster assignments for the manuscript."""
    table_path = MANUSCRIPT_TABLES_DIR / "startprox_GW_fit_parameters.csv"
    fits.to_csv(table_path, index=False)
    logger.info(f"Saved genome-wide start-proximal fit parameters to {table_path}")


def _plot(source_data: dict[str, pd.DataFrame], container=None, panel_label=None):
    """Plot three representative genes and the curve distribution per cluster."""
    fits = source_data["sigmoid_parameters"]
    examples = source_data["example_predictions"]
    averages = source_data["cluster_averages"]
    clusters = sorted(fits["cluster"].unique())
    owns_figure = container is None
    figure = plt.figure(figsize=(16, 10.5)) if owns_figure else container
    axes = figure.subplots(
        len(clusters), N_EXAMPLES + 1, sharey=True, squeeze=False
    )

    for row, cluster in enumerate(clusters):
        cluster_examples = examples[examples["cluster"] == cluster]
        for column, (gene, gene_data) in enumerate(cluster_examples.groupby("gene", sort=False)):
            axis = axes[row, column]
            fit = fits[(fits["cluster"] == cluster) & (fits["gene"] == gene)].iloc[0]
            axis.scatter(gene_data["cds_position"], gene_data["prediction"], color="#2778ff", alpha=0.6, s=15)
            axis.plot(gene_data["cds_position"], gene_data["fitted_prediction"], color="#fb4d3d", linewidth=1.7)
            title = f"Cluster {cluster} · {gene}"
            if row == 0 and column == 0 and panel_label:
                title = f"{panel_label}  {title}"
            axis.set_title(title, fontsize=9, fontweight="bold")
            axis.text(0.97, 0.05, f"A={fit.A:.2f}  K={fit.K:.2f}\nB={fit.B:.2f}  M={fit.M:.2f}\nR²={fit.r2:.2f}", transform=axis.transAxes, ha="right", va="bottom", fontsize=7)
            axis.set_ylim(-1, 1)
            axis.grid(alpha=0.25, linestyle=":")
            if row == len(clusters) - 1:
                axis.set_xlabel("CDS position (nt)", fontsize=9)
            if column == 0:
                axis.set_ylabel("NMD prediction", fontsize=9)

        average_axis = axes[row, N_EXAMPLES]
        normalized_position = np.linspace(0, 1, 101)
        cluster_fits = fits[fits["cluster"] == cluster]
        for fit in cluster_fits.itertuples():
            average_axis.plot(
                normalized_position,
                logistic4(normalized_position, fit.A, fit.K, fit.B, fit.M),
                color="gray",
                alpha=0.12,
                linewidth=0.4,
            )
        average = averages[averages["cluster"] == cluster]
        average_axis.plot(average["normalized_cds_position"], average["mean_fitted_prediction"], color="#fb4d3d", linewidth=2)
        average_axis.set_title(f"Cluster {cluster} average (n={int(average['n_genes'].iloc[0])})", fontsize=9, fontweight="bold")
        average_axis.text(0.97, 0.05, f"R²={average['mean_r2'].iloc[0]:.2f} (mean)", transform=average_axis.transAxes, ha="right", va="bottom", fontsize=7)
        average_axis.set_ylim(-1, 1)
        average_axis.grid(alpha=0.25, linestyle=":")
        if row == len(clusters) - 1:
            average_axis.set_xlabel("Normalised CDS position", fontsize=9)
    if owns_figure:
        figure.tight_layout()
    else:
        figure.subplots_adjust(
            left=0.06, right=0.99, bottom=0.07, top=0.97,
            hspace=0.28, wspace=0.18,
        )
    return figure


def main(figure_label=None, figure_number=None, regenerate=False):
    """Generate FigS13 from current genome-wide NMDetective-AI predictions."""
    paths = get_paths(SCRIPT_NAME, figure_label=figure_label, figure_number=figure_number, source_data_ext=".xlsx")
    if regenerate or not paths.source_data.exists():
        predictions = load_gw_predictions()
        source_data = _build_source_data(predictions, _cluster_fits(_fit_sigmoids(predictions)))
        _save_source_data(source_data, paths.source_data)
        logger.info(f"Saved FigS13 source data to {paths.source_data}")
    else:
        source_data = _load_source_data(paths.source_data)
    _save_supplementary_table(source_data["sigmoid_parameters"])
    figure = _plot(source_data)
    figure.savefig(paths.figure_png, dpi=DPI, bbox_inches="tight")
    figure.savefig(paths.figure_pdf, bbox_inches="tight")
    plt.close(figure)
    logger.success(f"Saved FigS13 to {paths.figure_png}")


if __name__ == "__main__":
    main(regenerate=True)