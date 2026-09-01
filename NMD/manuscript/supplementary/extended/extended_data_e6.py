"""Create Extended Data Fig. 6 from long-exon analyses."""

import matplotlib.pyplot as plt
import pandas as pd
from loguru import logger

from NMD.config import MANUSCRIPT_SUPPLEMENTARY_FIGURES_DIR
from NMD.manuscript.output import get_paths
from NMD.manuscript.supplementary import (
    DMS_LE_exon_length,
    DMS_LE_raw,
    long_exon_DMS_PTC_comparison_full as ptc_comparison,
)

SCRIPT_NAME = "extended_data_e6"
DPI = 450
FIGURE_SIZE = (20, 27)
LEGACY_SOURCE_DIR = MANUSCRIPT_SUPPLEMENTARY_FIGURES_DIR / "source_data"
COMPARISON_LENGTHS = (
    "125-250bps", "1000bps", "1500bps", "3000bps", "3426bps",
)


def _filter_comparison_data(dms, tcga, predictions):
    """Keep only observations used by the five retained comparison panels."""
    dms_lengths = ("125bps", "250bps", "1000bps", "1500bps", "3000bps", "3426bps")
    dms = dms.loc[dms["exon_length"].isin(dms_lengths), [
        "exon_length", "PTC_EJC_dist", "NMDeff",
    ]].copy()
    predictions = predictions.loc[
        predictions["exon_length"].isin(dms_lengths),
        ["exon_length", "PTC_EJC_dist", "NMDeff_Predicted"],
    ].copy()
    ranges = [ptc_comparison.SUBLIB_RANGES[length_name]
              for length_name in COMPARISON_LENGTHS]
    tcga_mask = pd.Series(False, index=tcga.index)
    for minimum, maximum in ranges:
        tcga_mask |= tcga["PTC_CDS_exon_length"].between(minimum, maximum)
    tcga = tcga.loc[tcga_mask, [
        "PTC_CDS_exon_length", "PTC_EJC_dist", "NMDeff",
    ]].copy()
    return dms, tcga, predictions


def _save_source_data(raw_dms, comparison_dms, tcga, predictions, source_path):
    """Save only values required to redraw Extended Data Fig. 6."""
    with pd.ExcelWriter(source_path, engine="openpyxl") as writer:
        raw_dms.to_excel(writer, sheet_name="raw_long_exon_dms", index=False)
        comparison_dms.to_excel(writer, sheet_name="comparison_dms", index=False)
        tcga.to_excel(writer, sheet_name="comparison_tcga", index=False)
        predictions.to_excel(writer, sheet_name="comparison_ai", index=False)


def _load_source_data(source_path):
    """Load plotting data from the Extended Data Fig. 6 workbook."""
    sheets = pd.read_excel(source_path, sheet_name=None)
    return (
        sheets["raw_long_exon_dms"],
        sheets["comparison_dms"],
        sheets["comparison_tcga"],
        sheets["comparison_ai"],
    )


def _load_legacy_source_data():
    """Load former FigS8-FigS10 source files for initial migration."""
    raw_dms = DMS_LE_raw.load_source_data(
        LEGACY_SOURCE_DIR / "FigS8" / "FigS8.csv"
    )
    comparison_data = ptc_comparison.load_source_data(
        LEGACY_SOURCE_DIR / "FigS10" / "FigS10.xlsx"
    )
    return raw_dms, *_filter_comparison_data(*comparison_data)


def _process_data():
    """Recompute all analyses represented in Extended Data Fig. 6."""
    raw_dms = DMS_LE_raw.process_data()
    comparison_dms, tcga = ptc_comparison.process_data()
    predictions = ptc_comparison.load_and_predict_all_positions()
    return raw_dms, *_filter_comparison_data(comparison_dms, tcga, predictions)


def _fixed_ptc_data(raw_dms):
    """Derive the fixed-PTC plotting subset from the shared raw DMS table."""
    data = raw_dms.loc[
        raw_dms["PTC"].isin(DMS_LE_exon_length.PTC_POSITIONS),
        ["exon_length", "stop_type", "PTC", "fitness", "sigma"],
    ].copy()
    data["exon_length_index"] = data["exon_length"].map({
        exon_length: index
        for index, exon_length in enumerate(DMS_LE_exon_length.EXON_LENGTHS, 1)
    })
    return data


def plot_from_tables(raw_dms, comparison_dms, tcga, predictions):
    """Draw all long-exon analyses on one aligned canvas."""
    figure = plt.figure(figsize=FIGURE_SIZE)
    raw_figure, fixed_figure, comparison_figure = figure.subfigures(
        3, 1, height_ratios=(1.3, 0.85, 1), hspace=0.03
    )
    raw_figure.suptitle(
        "a  RNA levels across long-exon libraries",
        x=0.01, ha="left", fontsize=18, fontweight="bold",
    )
    fixed_figure.suptitle(
        "b  Exon-length effects at fixed PTC positions",
        x=0.01, ha="left", fontsize=18, fontweight="bold",
    )
    comparison_figure.suptitle(
        "c  DMS, genomic, and NMDetective-AI comparisons",
        x=0.01, ha="left", fontsize=18, fontweight="bold",
    )
    DMS_LE_raw.plot_from_table(raw_dms, container=raw_figure)
    DMS_LE_exon_length.plot_from_table(
        _fixed_ptc_data(raw_dms), container=fixed_figure, show_legend=False
    )
    ptc_comparison.plot_combined_figure(
        comparison_dms,
        tcga,
        predictions,
        container=comparison_figure,
        selected_exon_lengths=COMPARISON_LENGTHS,
        legend_fontsize=16,
    )
    return figure


def main(figure_label=None, figure_number=None, regenerate=False):
    """Generate Extended Data Fig. 6 and its plotting-only source workbook."""
    paths = get_paths(SCRIPT_NAME, figure_label, figure_number, ".xlsx")
    legacy_paths = [
        LEGACY_SOURCE_DIR / "FigS8" / "FigS8.csv",
        LEGACY_SOURCE_DIR / "FigS10" / "FigS10.xlsx",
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
    logger.success(f"Extended Data Fig. 6 saved to {paths.figure_png}")


if __name__ == "__main__":
    main()