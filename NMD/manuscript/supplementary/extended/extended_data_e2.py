"""Create Extended Data Fig. 2 from NMD-efficiency robustness analyses."""

import matplotlib.pyplot as plt
import pandas as pd
from loguru import logger

from NMD.config import MANUSCRIPT_SUPPLEMENTARY_FIGURES_DIR
from NMD.manuscript.output import get_paths
from NMD.manuscript.supplementary import (
    NMDeff_distributions,
    expression_nmd_efficiency,
    splicing_confounding,
)

SCRIPT_NAME = "extended_data_e2"
DPI = 300
FIGURE_SIZE = (16, 16)
LEGACY_SOURCE_DIR = MANUSCRIPT_SUPPLEMENTARY_FIGURES_DIR / "source_data" / "FigS3"
NMD_COLUMNS = [
    "dataset",
    "NMDeff",
    "NMDeff_Norm",
    "Last_Exon",
    "Penultimate_Exon",
    "Start_Prox",
    "Long_Exon",
]


def _save_source_data(nmd_data, pangolin_summary, pangolin_data, expression_data,
                      source_path):
    """Save only values required to redraw Extended Data Fig. 2."""
    with pd.ExcelWriter(source_path, engine="openpyxl") as writer:
        for dataset, data in nmd_data.groupby("dataset", sort=False):
            data[NMD_COLUMNS].to_excel(
                writer, sheet_name=f"NMD_{dataset}"[:31], index=False
            )
        pangolin_data[["dataset", "abs_pangolin_score", "NMDeff"]].to_excel(
            writer, sheet_name="splicing_observations", index=False
        )
        pangolin_summary[
            ["dataset", "spearman_rho_all", "spearman_pvalue_all"]
        ].to_excel(writer, sheet_name="splicing_statistics", index=False)
        expression_data[
            ["source", "expression_bin", "NMDeff", "NMDeff_Norm", "prediction"]
        ].to_excel(writer, sheet_name="expression", index=False)


def _load_source_data(source_path):
    """Load plotting data from the Extended Data Fig. 2 workbook."""
    sheets = pd.read_excel(source_path, sheet_name=None)
    nmd_data = pd.concat(
        [table for name, table in sheets.items() if name.startswith("NMD_")],
        ignore_index=True,
    )
    expression = sheets["expression"]
    expression["expression_bin"] = pd.Categorical(
        expression["expression_bin"],
        categories=expression_nmd_efficiency.EXPRESSION_LABELS,
        ordered=True,
    )
    return (
        nmd_data,
        sheets["splicing_statistics"],
        sheets["splicing_observations"],
        expression,
    )


def _load_legacy_source_data():
    """Load former FigS3 panel files for the initial migration."""
    nmd_data = NMDeff_distributions.load_source_data(LEGACY_SOURCE_DIR / "FigS3a.xlsx")
    _, pangolin_summary, pangolin_data = splicing_confounding.load_source_data(
        LEGACY_SOURCE_DIR / "FigS3b.xlsx"
    )
    expression = expression_nmd_efficiency.load_source_data(
        LEGACY_SOURCE_DIR / "FigS3c.csv"
    )
    return nmd_data, pangolin_summary, pangolin_data, expression


def _process_data():
    """Recompute all analyses represented in Extended Data Fig. 2."""
    nmd_data = NMDeff_distributions.process_data()
    _, pangolin_summary, pangolin_data = splicing_confounding.process_data()
    expression = expression_nmd_efficiency.process_data()
    return nmd_data, pangolin_summary, pangolin_data, expression


def plot_from_tables(nmd_data, pangolin_summary, pangolin_data, expression):
    """Draw all NMD-efficiency robustness panels on one aligned canvas."""
    figure = plt.figure(figsize=FIGURE_SIZE)
    nmd_figure, splicing_figure, expression_figure = figure.subfigures(
        3, 1, height_ratios=(2.8, 1, 1), hspace=0.02
    )
    NMDeff_distributions.plot_nmd_analysis(
        nmd_data,
        NMDeff_distributions.VALUE_COL,
        container=nmd_figure,
        panel_labels=tuple("abcdefghi"),
    )
    splicing_confounding.plot_from_table(
        pangolin_data,
        pangolin_summary,
        container=splicing_figure,
        panel_labels=tuple("jkl"),
    )
    expression_nmd_efficiency.plot_from_table(
        expression, container=expression_figure, panel_labels=tuple("mno")
    )
    return figure


def main(figure_label=None, figure_number=None, regenerate=False):
    """Generate Extended Data Fig. 2 and its plotting-only source workbook."""
    paths = get_paths(SCRIPT_NAME, figure_label, figure_number, ".xlsx")
    legacy_paths = [
        LEGACY_SOURCE_DIR / "FigS3a.xlsx",
        LEGACY_SOURCE_DIR / "FigS3b.xlsx",
        LEGACY_SOURCE_DIR / "FigS3c.csv",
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
    logger.success(f"Extended Data Fig. 2 saved to {paths.figure_png}")


if __name__ == "__main__":
    main()
