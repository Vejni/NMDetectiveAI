"""Create Extended Data Fig. 10 from gnomAD inheritance analyses."""

import matplotlib.pyplot as plt
import pandas as pd
from loguru import logger

from NMD.config import MANUSCRIPT_SUPPLEMENTARY_FIGURES_DIR
from NMD.manuscript.output import get_paths
from NMD.manuscript.supplementary import gnomad_inheritance_analysis

SCRIPT_NAME = "extended_data_e10"
DPI = 300
LEGACY_SOURCE = (
    MANUSCRIPT_SUPPLEMENTARY_FIGURES_DIR / "source_data" / "FigS17" / "FigS17.xlsx"
)
GENE_COLUMNS = ["n_variants", "log_odds_t1", "log_odds_t2", "inheritance_category"]
CLINGEN_COLUMNS = ["NMDetective_AI", "clingen_annotation"]
def _save_source_data(inheritance_data, source_path):
    """Save only values required to redraw Extended Data Fig. 10."""
    gene_data, robust_counts, statistical_tests, clingen_data = inheritance_data
    with pd.ExcelWriter(source_path, engine="openpyxl") as writer:
        gene_data[GENE_COLUMNS].to_excel(writer, sheet_name="gene_annotations", index=False)
        robust_counts.to_excel(writer, sheet_name="robust_direction", index=False)
        statistical_tests[["comparison", "p_value"]].to_excel(
            writer, sheet_name="statistical_tests", index=False
        )
        clingen_data[CLINGEN_COLUMNS].to_excel(
            writer, sheet_name="clingen_annotations", index=False
        )


def _load_source_data(source_path):
    """Load plotting data from an Extended Data Fig. 10 workbook."""
    sheets = pd.read_excel(source_path, sheet_name=None)
    return _load_inheritance_source_data(sheets)


def _load_inheritance_source_data(sheets):
    """Load the four inheritance plotting tables from workbook sheets."""
    return (
        sheets["gene_annotations"],
        sheets["robust_direction"],
        sheets["statistical_tests"],
        sheets["clingen_annotations"],
    )


def _load_legacy_source_data():
    """Load the former FigS17 plotting workbook."""
    return (
        pd.read_excel(LEGACY_SOURCE, sheet_name="Gene_Annotations"),
        pd.read_excel(LEGACY_SOURCE, sheet_name="Robust_Direction"),
        pd.read_excel(LEGACY_SOURCE, sheet_name="Statistical_Tests"),
        pd.read_excel(LEGACY_SOURCE, sheet_name="ClinGen_Annotations"),
    )


def main(figure_label=None, figure_number=None, regenerate=False):
    """Generate Extended Data Fig. 10 and its plotting-only source workbook."""
    paths = get_paths(SCRIPT_NAME, figure_label, figure_number, ".xlsx")
    canonical_sheets = {
        "gene_annotations",
        "robust_direction",
        "statistical_tests",
        "clingen_annotations",
    }
    if paths.source_data.exists() and not regenerate:
        inheritance_data = _load_source_data(paths.source_data)
        if set(pd.ExcelFile(paths.source_data).sheet_names) != canonical_sheets:
            _save_source_data(inheritance_data, paths.source_data)
    elif not regenerate and LEGACY_SOURCE.exists():
        inheritance_data = _load_legacy_source_data()
        _save_source_data(inheritance_data, paths.source_data)
    else:
        inheritance_data = gnomad_inheritance_analysis.process_data(regenerate=True)
        _save_source_data(inheritance_data, paths.source_data)

    figure = gnomad_inheritance_analysis.plot_from_table(
        *inheritance_data, show_title=False
    )
    figure.savefig(paths.figure_png, dpi=DPI, bbox_inches="tight")
    figure.savefig(paths.figure_pdf, bbox_inches="tight")
    plt.close(figure)
    logger.success(f"Extended Data Fig. 10 saved to {paths.figure_png}")


if __name__ == "__main__":
    main()