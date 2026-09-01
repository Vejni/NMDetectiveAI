"""Create Extended Data Fig. 3 from model-selection and indel analyses."""

import matplotlib.pyplot as plt
import pandas as pd
from loguru import logger

from NMD.config import MANUSCRIPT_SUPPLEMENTARY_FIGURES_DIR
from NMD.manuscript.output import get_paths
from NMD.manuscript.supplementary import hyperparameter_sweep, indel_sensitivity

SCRIPT_NAME = "extended_data_e3"
DPI = 300
FIGURE_SIZE = (15, 9)
LEGACY_SOURCE_DIR = MANUSCRIPT_SUPPLEMENTARY_FIGURES_DIR / "source_data" / "FigS4"


def _save_source_data(sweep, metrics, frame_metrics, artificial, source_path):
    """Save only values required to redraw Extended Data Fig. 3."""
    with pd.ExcelWriter(source_path, engine="openpyxl") as writer:
        sweep.to_excel(writer, sheet_name="hyperparameter_sweep", index=False)
        metrics[["subset", "spearman"]].to_excel(
            writer, sheet_name="indel_class_metrics", index=False
        )
        frame_metrics[["subset", "n", "spearman"]].to_excel(
            writer, sheet_name="frame_metrics", index=False
        )
        artificial[["construct", "prediction"]].to_excel(
            writer, sheet_name="artificial_indels", index=False
        )


def _load_source_data(source_path):
    """Load plotting data from the Extended Data Fig. 3 workbook."""
    sheets = pd.read_excel(source_path, sheet_name=None)
    return (
        sheets["hyperparameter_sweep"],
        sheets["indel_class_metrics"],
        sheets["frame_metrics"],
        sheets["artificial_indels"],
    )


def _load_legacy_source_data():
    """Load the former FigS4 panel files for the initial migration."""
    sweep = hyperparameter_sweep.load_source_data(LEGACY_SOURCE_DIR / "FigS4a.csv")
    metrics, frame_metrics, artificial = indel_sensitivity.load_source_data(
        LEGACY_SOURCE_DIR / "FigS4b.xlsx"
    )
    return sweep, metrics, frame_metrics, artificial


def _process_data():
    """Recompute all analyses represented in Extended Data Fig. 3."""
    sweep = hyperparameter_sweep.process_data()
    metrics, frame_metrics, artificial = indel_sensitivity.process_data()
    return sweep, metrics, frame_metrics, artificial


def plot_from_tables(sweep, metrics, frame_metrics, artificial):
    """Draw all four named panels on one aligned canvas."""
    figure = plt.figure(figsize=FIGURE_SIZE)
    grid = figure.add_gridspec(2, 3, height_ratios=(1.15, 1), hspace=0.38, wspace=0.3)
    sweep_axis = figure.add_subplot(grid[0, :])
    indel_axes = [figure.add_subplot(grid[1, column]) for column in range(3)]

    hyperparameter_sweep.plot_on_axis(
        sweep, sweep_axis, title="a  Hyperparameter search results"
    )
    indel_sensitivity.plot_on_axes(
        metrics, frame_metrics, artificial, indel_axes, panel_labels=("b", "c", "d")
    )
    figure.subplots_adjust(left=0.07, right=0.98, bottom=0.1, top=0.96)
    return figure


def main(figure_label=None, figure_number=None, regenerate=False):
    """Generate Extended Data Fig. 3 and its plotting-only source workbook."""
    paths = get_paths(SCRIPT_NAME, figure_label, figure_number, ".xlsx")
    if paths.source_data.exists() and not regenerate:
        data = _load_source_data(paths.source_data)
    elif not regenerate and all(
        path.exists()
        for path in (LEGACY_SOURCE_DIR / "FigS4a.csv", LEGACY_SOURCE_DIR / "FigS4b.xlsx")
    ):
        data = _load_legacy_source_data()
        _save_source_data(*data, paths.source_data)
    else:
        data = _process_data()
        _save_source_data(*data, paths.source_data)

    figure = plot_from_tables(*data)
    figure.savefig(paths.figure_png, dpi=DPI, bbox_inches="tight")
    figure.savefig(paths.figure_pdf, bbox_inches="tight")
    plt.close(figure)
    logger.success(f"Extended Data Fig. 3 saved to {paths.figure_png}")


if __name__ == "__main__":
    main()
