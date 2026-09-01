"""Create Extended Data Fig. 5 from penultimate-exon analyses."""

import matplotlib.pyplot as plt
import pandas as pd
from loguru import logger

from NMD.config import MANUSCRIPT_SUPPLEMENTARY_FIGURES_DIR
from NMD.manuscript.output import get_paths
from NMD.manuscript.supplementary import DMS_PE_raw, penultimate_exon_genome_wide

SCRIPT_NAME = "extended_data_e5"
DPI = 300
FIGURE_SIZE = (16, 16)
LEGACY_SOURCE_DIR = MANUSCRIPT_SUPPLEMENTARY_FIGURES_DIR / "source_data"


def _save_source_data(dms, fits, brca2, tp53, source_path):
    """Save only values required to redraw Extended Data Fig. 5."""
    fit_columns = [
        "gene_name", "a", "d", "c", "c_absolute", "b", "r2",
        "x_min", "x_max",
    ]
    with pd.ExcelWriter(source_path, engine="openpyxl") as writer:
        dms.to_excel(writer, sheet_name="penultimate_exon_dms", index=False)
        fits[fit_columns].to_excel(writer, sheet_name="four_pl_fits", index=False)
        brca2.to_excel(writer, sheet_name="example_BRCA2", index=False)
        tp53.to_excel(writer, sheet_name="example_TP53", index=False)


def _load_source_data(source_path):
    """Load plotting data from the Extended Data Fig. 5 workbook."""
    sheets = pd.read_excel(source_path, sheet_name=None)
    return (
        sheets["penultimate_exon_dms"],
        sheets["four_pl_fits"],
        sheets["example_BRCA2"],
        sheets["example_TP53"],
    )


def _load_legacy_source_data():
    """Load former FigS6 and FigS7 source files for initial migration."""
    dms = DMS_PE_raw.load_source_data(
        LEGACY_SOURCE_DIR / "FigS6" / "FigS6.csv"
    )
    sheets = pd.read_excel(
        LEGACY_SOURCE_DIR / "FigS7" / "FigS7.xlsx", sheet_name=None
    )
    return dms, sheets["fit_parameters"], sheets["Example_BRCA2"], sheets["Example_TP53"]


def _process_data():
    """Recompute all analyses represented in Extended Data Fig. 5."""
    dms = DMS_PE_raw.process_data()
    fits = penultimate_exon_genome_wide.process_genome_wide_predictions()
    genome = penultimate_exon_genome_wide.Genome(
        penultimate_exon_genome_wide.GENCODE_VERSION
    )
    examples = []
    for gene_name in penultimate_exon_genome_wide.EXAMPLE_GENES:
        positions, predictions, _, _ = (
            penultimate_exon_genome_wide.load_example_penultimate_data(
                gene_name, genome, fits
            )
        )
        examples.append(pd.DataFrame({
            "position_from_junction": positions,
            "nmd_efficiency": predictions,
        }))
    return dms, fits, *examples


def plot_from_tables(dms, fits, brca2, tp53):
    """Draw penultimate-exon DMS and genome-wide analyses on one canvas."""
    figure = plt.figure(figsize=FIGURE_SIZE)
    dms_figure, genome_figure = figure.subfigures(
        2, 1, height_ratios=(0.8, 2.4), hspace=0.03
    )
    DMS_PE_raw.plot_from_table(
        dms, container=dms_figure, panel_labels=("a", "b")
    )
    penultimate_exon_genome_wide.plot_from_tables(
        fits,
        {"BRCA2": brca2, "TP53": tp53},
        container=genome_figure,
        panel_labels=tuple("cdefgh"),
    )
    return figure


def main(figure_label=None, figure_number=None, regenerate=False):
    """Generate Extended Data Fig. 5 and its plotting-only source workbook."""
    paths = get_paths(SCRIPT_NAME, figure_label, figure_number, ".xlsx")
    legacy_paths = [
        LEGACY_SOURCE_DIR / "FigS6" / "FigS6.csv",
        LEGACY_SOURCE_DIR / "FigS7" / "FigS7.xlsx",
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
    logger.success(f"Extended Data Fig. 5 saved to {paths.figure_png}")


if __name__ == "__main__":
    main()