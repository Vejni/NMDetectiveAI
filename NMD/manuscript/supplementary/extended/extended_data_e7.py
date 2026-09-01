"""Create Extended Data Fig. 7 from start-proximal analyses."""

import matplotlib.pyplot as plt
import pandas as pd
from loguru import logger

from NMD.config import MANUSCRIPT_SUPPLEMENTARY_FIGURES_DIR
from NMD.manuscript.output import get_paths
from NMD.manuscript.supplementary import (
    DMS_spliceai_scores,
    SPreinit_downstream_trinuc,
    SPreinit_raw_aug,
    SPreinit_raw_non_aug,
    start_prox_genome_wide_clusters,
)

SCRIPT_NAME = "extended_data_e7"
DPI = 300
FIGURE_SIZE = (18, 18)
LEGACY_SOURCE_DIR = MANUSCRIPT_SUPPLEMENTARY_FIGURES_DIR / "source_data"
SOURCE_SHEETS = {
    "cluster_averages",
    "non_aug_dms",
    "aug_dms",
    "downstream_trinucleotide",
    "spliceai_scores",
}


def _save_source_data(cluster_data, non_aug, aug, trinucleotide, spliceai,
                      source_path):
    """Save only values required to redraw Extended Data Fig. 7."""
    with pd.ExcelWriter(source_path, engine="openpyxl") as writer:
        cluster_data["cluster_averages"].to_excel(
            writer, sheet_name="cluster_averages", index=False
        )
        non_aug.to_excel(writer, sheet_name="non_aug_dms", index=False)
        aug.to_excel(writer, sheet_name="aug_dms", index=False)
        trinucleotide.to_excel(writer, sheet_name="downstream_trinucleotide", index=False)
        spliceai.to_excel(writer, sheet_name="spliceai_scores", index=False)


def _load_source_data(source_path):
    """Load plotting data from the Extended Data Fig. 7 workbook."""
    sheets = pd.read_excel(source_path, sheet_name=None)
    cluster_data = {"cluster_averages": sheets["cluster_averages"]}
    return (
        cluster_data,
        sheets["non_aug_dms"],
        sheets["aug_dms"],
        sheets["downstream_trinucleotide"],
        sheets["spliceai_scores"],
    )


def _load_legacy_source_data():
    """Load former FigS13 and FigS14 source files for initial migration."""
    legacy_cluster_data = start_prox_genome_wide_clusters._load_source_data(
        LEGACY_SOURCE_DIR / "FigS13" / "FigS13.xlsx"
    )
    cluster_data = {"cluster_averages": legacy_cluster_data["cluster_averages"]}
    sheets = pd.read_excel(
        LEGACY_SOURCE_DIR / "FigS14" / "FigS14.xlsx", sheet_name=None
    )
    return (
        cluster_data,
        sheets["non_aug"],
        sheets["aug"],
        sheets["trinucleotide"],
        sheets["spliceai"],
    )


def _process_data():
    """Recompute all analyses represented in Extended Data Fig. 7."""
    predictions = start_prox_genome_wide_clusters.load_gw_predictions()
    fits = start_prox_genome_wide_clusters._cluster_fits(
        start_prox_genome_wide_clusters._fit_sigmoids(predictions)
    )
    full_cluster_data = start_prox_genome_wide_clusters._build_source_data(
        predictions, fits
    )
    cluster_data = {"cluster_averages": full_cluster_data["cluster_averages"]}
    return (
        cluster_data,
        SPreinit_raw_non_aug.process_data(),
        SPreinit_raw_aug.process_data(),
        SPreinit_downstream_trinuc.process_data(),
        DMS_spliceai_scores.process_data(),
    )


def _plot_cluster_averages(cluster_data, container):
    """Plot the three mean start-proximal cluster profiles in one row."""
    averages = cluster_data["cluster_averages"]
    clusters = sorted(averages["cluster"].unique())
    axes = container.subplots(1, len(clusters), sharex=True, sharey=True)
    for panel_label, axis, cluster in zip("abc", axes, clusters):
        data = averages[averages["cluster"].eq(cluster)]
        n_genes = int(data["n_genes"].iloc[0])
        axis.plot(
            data["normalized_cds_position"],
            data["mean_fitted_prediction"],
            color="red",
            linewidth=3,
        )
        axis.set_title(
            f"{panel_label}  Cluster {cluster} mean profile (n={n_genes:,})",
            loc="left",
            fontsize=13,
            fontweight="bold",
        )
        axis.set_xlabel("Normalized CDS position", fontsize=11)
        axis.tick_params(labelsize=10)
        axis.grid(alpha=0.25, linestyle=":")
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("NMDetective-AI prediction", fontsize=11)
    container.subplots_adjust(
        left=0.07, right=0.98, bottom=0.22, top=0.88, wspace=0.18
    )


def plot_from_tables(cluster_data, non_aug, aug, trinucleotide, spliceai):
    """Draw genome-wide and DMS start-proximal analyses on one canvas."""
    figure = plt.figure(figsize=FIGURE_SIZE)
    cluster_figure, dms_figure = figure.subfigures(
        2, 1, height_ratios=(0.62, 2), hspace=0.03
    )
    _plot_cluster_averages(cluster_data, cluster_figure)
    axes = dms_figure.subplots(2, 2)
    SPreinit_raw_non_aug.plot_from_table(
        non_aug, axes[0, 0], "d  DMS RNA levels by stop type"
    )
    axes[0, 0].legend(
        title="Stop type", loc="upper right", ncol=3, frameon=False,
        handlelength=1, columnspacing=0.7,
    )
    SPreinit_raw_aug.plot_from_table(
        aug, axes[0, 1], "e  DMS RNA levels by downstream AUG distance"
    )
    SPreinit_downstream_trinuc.plot_from_table(
        trinucleotide, axes[1, 0], "f  Prediction residuals by downstream codon"
    )
    DMS_spliceai_scores.plot_from_table(
        spliceai, axes[1, 1], "g  SpliceAI scores by NMD response"
    )
    axes[1, 1].legend(
        title="Splice site",
        loc="upper left",
        ncol=1,
        frameon=True,
    )
    dms_figure.subplots_adjust(
        left=0.07, right=0.98, bottom=0.07, top=0.95,
        hspace=0.35, wspace=0.25,
    )
    return figure


def main(figure_label=None, figure_number=None, regenerate=False):
    """Generate Extended Data Fig. 7 and its plotting-only source workbook."""
    paths = get_paths(SCRIPT_NAME, figure_label, figure_number, ".xlsx")
    legacy_paths = [
        LEGACY_SOURCE_DIR / "FigS13" / "FigS13.xlsx",
        LEGACY_SOURCE_DIR / "FigS14" / "FigS14.xlsx",
    ]
    if paths.source_data.exists() and not regenerate:
        data = _load_source_data(paths.source_data)
        if set(pd.ExcelFile(paths.source_data).sheet_names) != SOURCE_SHEETS:
            _save_source_data(*data, paths.source_data)
    elif not regenerate and all(path.exists() for path in legacy_paths):
        data = _load_legacy_source_data()
        _save_source_data(*data, paths.source_data)
    else:
        data = _process_data()
        _save_source_data(*data, paths.source_data)

    figure = plot_from_tables(*data)
    figure.savefig(paths.figure_png, dpi=DPI, bbox_inches="tight")
    figure.savefig(paths.figure_pdf, bbox_inches="tight")
    plt.close(figure)
    logger.success(f"Extended Data Fig. 7 saved to {paths.figure_png}")


if __name__ == "__main__":
    main()