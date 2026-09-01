"""Create Extended Data Fig. 10 from the NMDetective-B+ summary."""

import json

import matplotlib.pyplot as plt
import pandas as pd
from loguru import logger

from NMD.config import MANUSCRIPT_SUPPLEMENTARY_FIGURES_DIR
from NMD.manuscript.output import get_paths
from NMD.manuscript.supplementary import nmdetective_b_plus_summary

SCRIPT_NAME = "extended_data_e10"
DPI = 300
LEGACY_SOURCE = (
    MANUSCRIPT_SUPPLEMENTARY_FIGURES_DIR / "source_data" / "FigS18" / "FigS18.xlsx"
)
PREDICTION_COLUMNS = [
    "split", "NMDeff_Norm", "nmdetective_b_plus_leaf",
    "gencode_v26_distance_from_translation_start_nt",
    "gencode_v26_distance_to_final_exon_exon_junction_nt",
    "gencode_v26_containing_transcript_exon_length_nt",
    "gencode_v26_distance_to_exon_5prime_end_nt",
]


def _parameter_dict(table):
    """Restore nested fitted parameters from their plotting table."""
    parameters = {}
    for row in table.itertuples(index=False):
        value = row.value
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                pass
        if row.group == "model":
            parameters[row.parameter] = value
        else:
            parameters.setdefault(row.group, {})[row.parameter] = value
    return parameters


def _save_source_data(data, source_path):
    """Save only values required to redraw Extended Data Fig. 10."""
    predictions, parameters, genomic, dms, rule_ablation, smooth_gain = data
    prediction_table = pd.concat(
        [table.assign(split=split) for split, table in predictions.items()],
        ignore_index=True,
    )
    with pd.ExcelWriter(source_path, engine="openpyxl") as writer:
        prediction_table[PREDICTION_COLUMNS].to_excel(
            writer, sheet_name="genomic_predictions", index=False
        )
        nmdetective_b_plus_summary.parameter_table(parameters).to_excel(
            writer, sheet_name="fitted_parameters", index=False
        )
        genomic.to_excel(writer, sheet_name="genomic_performance", index=False)
        dms.to_excel(writer, sheet_name="dms_performance", index=False)
        rule_ablation.to_excel(writer, sheet_name="rule_ablation", index=False)
        smooth_gain.to_excel(writer, sheet_name="smooth_leaf_gain", index=False)


def _load_source_data(source_path):
    """Load plotting data from an Extended Data Fig. 10 workbook."""
    sheets = pd.read_excel(source_path, sheet_name=None)
    prediction_table = sheets["genomic_predictions"]
    predictions = {
        split: prediction_table[prediction_table["split"].eq(split)].copy()
        for split in ("train", "validation", "test_GTex")
    }
    return (
        predictions,
        _parameter_dict(sheets["fitted_parameters"]),
        sheets["genomic_performance"],
        sheets["dms_performance"],
        sheets["rule_ablation"],
        sheets["smooth_leaf_gain"],
    )


def _load_legacy_source_data():
    """Load and reduce the former FigS18 plotting workbook."""
    return _load_source_data(LEGACY_SOURCE)


def main(figure_label=None, figure_number=None, regenerate=False):
    """Generate Extended Data Fig. 10 and its plotting-only source workbook."""
    paths = get_paths(SCRIPT_NAME, figure_label, figure_number, ".xlsx")
    if paths.source_data.exists() and not regenerate:
        data = _load_source_data(paths.source_data)
    elif LEGACY_SOURCE.exists() and not regenerate:
        data = _load_legacy_source_data()
        _save_source_data(data, paths.source_data)
    else:
        raise FileNotFoundError(
            "Regenerate FigS18 analysis outputs before rebuilding Extended Data Fig. 10"
        )

    figure = nmdetective_b_plus_summary.plot_summary(*data)
    figure.savefig(paths.figure_png, dpi=DPI, bbox_inches="tight")
    figure.savefig(paths.figure_pdf, bbox_inches="tight")
    plt.close(figure)
    logger.success(f"Extended Data Fig. 10 saved to {paths.figure_png}")


if __name__ == "__main__":
    main()