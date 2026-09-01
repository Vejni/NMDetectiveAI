"""Create Extended Data Fig. 4 from DMS quality-control analyses."""

import matplotlib.pyplot as plt
import pandas as pd
from loguru import logger

from NMD.config import MANUSCRIPT_SUPPLEMENTARY_FIGURES_DIR
from NMD.manuscript.output import get_paths
from NMD.manuscript.supplementary import (
    DMS_interreplicate_correlations_all as replicate_correlations,
    DMS_stop_codon_levels as stop_codon_levels,
)

SCRIPT_NAME = "extended_data_e4"
DPI = 300
FIGURE_SIZE = (18, 11)
LEGACY_SOURCE_DIR = MANUSCRIPT_SUPPLEMENTARY_FIGURES_DIR / "source_data" / "FigS5"


def _save_source_data(all_observations, all_statistics, filtered_observations,
                      filtered_statistics, stop_observations, stop_statistics,
                      source_path):
    """Save only values required to redraw Extended Data Fig. 4."""
    with pd.ExcelWriter(source_path, engine="openpyxl") as writer:
        all_observations[
            ["replicate_x", "replicate_y", "dataset", "pair_label", "pair_index"]
        ].to_excel(writer, sheet_name="all_replicate_pairs", index=False)
        all_statistics[
            ["dataset", "pair_label", "pair_index", "spearman_rho"]
        ].to_excel(writer, sheet_name="all_correlations", index=False)
        filtered_observations[
            ["replicate_x", "replicate_y", "dataset", "pair_label", "pair_index"]
        ].to_excel(writer, sheet_name="filtered_replicate_pairs", index=False)
        filtered_statistics[
            ["dataset", "pair_label", "pair_index", "spearman_rho"]
        ].to_excel(writer, sheet_name="filtered_correlations", index=False)
        stop_observations[["panel", "stop_type", "RNA_level"]].to_excel(
            writer, sheet_name="stop_codon_levels", index=False
        )
        stop_statistics[["panel", "test_stop", "fold_change", "pvalue"]].to_excel(
            writer, sheet_name="stop_codon_tests", index=False
        )


def _load_source_data(source_path):
    """Load plotting data from the Extended Data Fig. 4 workbook."""
    sheets = pd.read_excel(source_path, sheet_name=None)
    return (
        sheets["all_replicate_pairs"],
        sheets["all_correlations"],
        sheets["filtered_replicate_pairs"],
        sheets["filtered_correlations"],
        sheets["stop_codon_levels"],
        sheets["stop_codon_tests"],
    )


def _load_legacy_source_data():
    """Load former FigS5 panel workbooks for the initial migration."""
    all_data = replicate_correlations.load_source_data(LEGACY_SOURCE_DIR / "FigS5a.xlsx")
    filtered_data = replicate_correlations.load_source_data(
        LEGACY_SOURCE_DIR / "FigS5b.xlsx"
    )
    stop_data = stop_codon_levels.load_source_data(LEGACY_SOURCE_DIR / "FigS5c.xlsx")
    return (*all_data, *filtered_data, *stop_data)


def _process_data():
    """Recompute all analyses represented in Extended Data Fig. 4."""
    all_data = replicate_correlations.process_data(min_output_reads=None)
    filtered_data = replicate_correlations.process_data(min_output_reads=10)
    stop_data = stop_codon_levels.process_data()
    return (*all_data, *filtered_data, *stop_data)


def plot_from_tables(all_observations, all_statistics, filtered_observations,
                     filtered_statistics, stop_observations, stop_statistics):
    """Draw the DMS quality-control panels on one aligned canvas."""
    figure = plt.figure(figsize=FIGURE_SIZE)
    outer_grid = figure.add_gridspec(3, 1, height_ratios=(1, 1, 1.05), hspace=0.38)
    all_grid = outer_grid[0].subgridspec(1, 5, wspace=0.25)
    filtered_grid = outer_grid[1].subgridspec(1, 5, wspace=0.25)
    stop_grid = outer_grid[2].subgridspec(1, 3, wspace=0.28)
    all_axes = [figure.add_subplot(all_grid[0, column]) for column in range(5)]
    filtered_axes = [figure.add_subplot(filtered_grid[0, column]) for column in range(5)]
    stop_axes = [figure.add_subplot(stop_grid[0, column]) for column in range(3)]

    replicate_correlations.plot_on_axes(
        all_observations,
        all_statistics,
        all_axes,
        panel_labels=tuple("abcde"),
    )
    replicate_correlations.plot_on_axes(
        filtered_observations,
        filtered_statistics,
        filtered_axes,
        panel_labels=tuple("fghij"),
    )
    stop_codon_levels.plot_on_axes(
        stop_observations,
        stop_statistics,
        stop_axes,
        panel_labels=("k", "l", "m"),
    )
    figure.subplots_adjust(left=0.05, right=0.99, bottom=0.06, top=0.98)
    return figure


def main(figure_label=None, figure_number=None, regenerate=False):
    """Generate Extended Data Fig. 4 and its plotting-only source workbook."""
    paths = get_paths(SCRIPT_NAME, figure_label, figure_number, ".xlsx")
    legacy_paths = [
        LEGACY_SOURCE_DIR / "FigS5a.xlsx",
        LEGACY_SOURCE_DIR / "FigS5b.xlsx",
        LEGACY_SOURCE_DIR / "FigS5c.xlsx",
    ]
    if paths.source_data.exists() and not regenerate:
        data = _load_source_data(paths.source_data)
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
    logger.success(f"Extended Data Fig. 4 saved to {paths.figure_png}")


if __name__ == "__main__":
    main()
