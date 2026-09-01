"""Create Extended Data Fig. 8 from gnomAD sensitivity analyses."""

import matplotlib.pyplot as plt
import pandas as pd
from loguru import logger

from NMD.config import MANUSCRIPT_EXTENDED_DIR, MANUSCRIPT_SUPPLEMENTARY_FIGURES_DIR
from NMD.manuscript.output import get_paths
from NMD.manuscript.supplementary import (
    gnomad_rule_ai_disagreements,
    intermediate_class_sensitivity,
)

SCRIPT_NAME = "extended_data_e8"
DPI = 300
FIGURE_SIZE = (18, 18)
LEGACY_SOURCE_DIR = MANUSCRIPT_SUPPLEMENTARY_FIGURES_DIR / "source_data"
RULE_AI_SOURCE = MANUSCRIPT_EXTENDED_DIR / "source_data" / "FigE9.xlsx"
POLICY_COLUMNS = [
    "gene_symbol", "n_variants", "log_odds_t1", "ci_lower_t1", "ci_upper_t1",
    "log_odds_t2", "ci_lower_t2", "ci_upper_t2", "loeuf_decile",
]


def _save_source_data(
    policy_tables, cohort_scores, parameters, rule_ai_data, source_path
):
    """Save only values required to redraw Extended Data Fig. 8."""
    with pd.ExcelWriter(source_path, engine="openpyxl") as writer:
        for policy, data in policy_tables.items():
            data[POLICY_COLUMNS].to_excel(writer, sheet_name=policy, index=False)
        cohort_scores[["NMDetectiveAI_prediction", "frequency"]].to_excel(
            writer, sheet_name="cohort_scores", index=False
        )
        parameters.to_excel(writer, sheet_name="gmm_parameters", index=False)
        scores, summary, thresholds = rule_ai_data
        scores[["comparison_group", "NMDetectiveAI_prediction"]].to_excel(
            writer, sheet_name="rule_ai_scores", index=False
        )
        summary[["comparison_group", "count", "median_score"]].to_excel(
            writer, sheet_name="rule_ai_summary", index=False
        )
        pd.DataFrame({"lower_boundary": thresholds}).to_excel(
            writer, sheet_name="rule_ai_thresholds", index=False
        )


def _load_source_data(source_path):
    """Load plotting data from the Extended Data Fig. 8 workbook."""
    sheets = pd.read_excel(source_path, sheet_name=None)
    policies = {
        policy: sheets[policy]
        for policy, _ in intermediate_class_sensitivity.POLICIES
    }
    rule_ai_data = (
        sheets["rule_ai_scores"],
        sheets["rule_ai_summary"],
        tuple(sheets["rule_ai_thresholds"]["lower_boundary"].dropna()),
    )
    return (
        policies,
        sheets["cohort_scores"],
        sheets["gmm_parameters"],
        rule_ai_data,
    )


def _load_legacy_source_data():
    """Load former FigS15 and FigS16 plotting workbooks."""
    policy_path = LEGACY_SOURCE_DIR / "FigS15" / "FigS15.xlsx"
    policy_tables = {
        policy: pd.read_excel(policy_path, sheet_name=policy)
        for policy, _ in intermediate_class_sensitivity.POLICIES
    }
    cohort_path = LEGACY_SOURCE_DIR / "FigS16" / "FigS16.xlsx"
    cohort_scores = pd.read_excel(cohort_path, sheet_name="Cohort_Scores")
    parameters = pd.read_excel(cohort_path, sheet_name="GMM_Parameters")
    return policy_tables, cohort_scores, parameters


def _load_rule_ai_source_data(source_path):
    """Load rule/AI plotting tables from supplementary or Extended Data data."""
    sheets = pd.read_excel(source_path, sheet_name=None)
    if "rule_ai_scores" in sheets:
        return (
            sheets["rule_ai_scores"],
            sheets["rule_ai_summary"],
            tuple(sheets["rule_ai_thresholds"]["lower_boundary"].dropna()),
        )
    return gnomad_rule_ai_disagreements._load_rule_ai_source_data(source_path)


def plot_from_tables(policy_tables, cohort_scores, parameters, rule_ai_data):
    """Draw intermediate-call sensitivity and cohort score panels."""
    figure = plt.figure(figsize=FIGURE_SIZE)
    cohort_figure, rule_figure, policy_figure = figure.subfigures(
        3, 1, height_ratios=(0.72, 0.72, 1.35), hspace=0.03
    )
    thresholds = tuple(parameters["lower_boundary"].dropna().tolist())
    gnomad_rule_ai_disagreements.plot_cohort_distributions(
        cohort_scores, parameters, thresholds,
        container=cohort_figure, panel_labels=("a", "b"),
    )
    gnomad_rule_ai_disagreements.plot_rule_ai_panels(
        *rule_ai_data, container=rule_figure, panel_labels=("c", "d")
    )
    intermediate_class_sensitivity.plot_from_tables(
        policy_tables, container=policy_figure, panel_labels=("e", "f")
    )
    return figure


def main(figure_label=None, figure_number=None, regenerate=False):
    """Generate Extended Data Fig. 8 and its plotting-only source workbook."""
    paths = get_paths(SCRIPT_NAME, figure_label, figure_number, ".xlsx")
    legacy_paths = [
        LEGACY_SOURCE_DIR / "FigS15" / "FigS15.xlsx",
        LEGACY_SOURCE_DIR / "FigS16" / "FigS16.xlsx",
    ]
    required_sheets = {
        "rule_ai_scores", "rule_ai_summary", "rule_ai_thresholds"
    }
    source_sheets = (
        pd.read_excel(paths.source_data, sheet_name=None)
        if paths.source_data.exists() and not regenerate
        else {}
    )
    if (
        required_sheets.issubset(source_sheets)
        and list(source_sheets["cohort_scores"].columns)
        == ["NMDetectiveAI_prediction", "frequency"]
    ):
        data = _load_source_data(paths.source_data)
    elif paths.source_data.exists() and not regenerate:
        policy_tables = {
            policy: source_sheets[policy]
            for policy, _ in intermediate_class_sensitivity.POLICIES
        }
        rule_ai_data = (
            source_sheets["rule_ai_scores"],
            source_sheets["rule_ai_summary"],
            tuple(source_sheets["rule_ai_thresholds"]["lower_boundary"].dropna()),
        )
        data = (
            policy_tables,
            source_sheets["cohort_scores"],
            source_sheets["gmm_parameters"],
            rule_ai_data,
        )
        _save_source_data(*data, paths.source_data)
    elif not regenerate and all(path.exists() for path in legacy_paths):
        legacy_data = _load_legacy_source_data()
        rule_ai_data = _load_rule_ai_source_data(RULE_AI_SOURCE)
        data = (*legacy_data, rule_ai_data)
        _save_source_data(*data, paths.source_data)
    else:
        policy_tables = intermediate_class_sensitivity.load_policy_tables()
        cohort_scores, _, _, thresholds = (
            gnomad_rule_ai_disagreements.process_data(regenerate=True)
        )
        parameters = gnomad_rule_ai_disagreements.gmm_parameter_table(thresholds)
        _, scores, summary, rule_thresholds = (
            gnomad_rule_ai_disagreements.process_data(regenerate=True)
        )
        data = (
            policy_tables,
            cohort_scores,
            parameters,
            (scores, summary, rule_thresholds),
        )
        _save_source_data(*data, paths.source_data)

    figure = plot_from_tables(*data)
    figure.savefig(paths.figure_png, dpi=DPI, bbox_inches="tight")
    figure.savefig(paths.figure_pdf, bbox_inches="tight")
    plt.close(figure)
    logger.success(f"Extended Data Fig. 8 saved to {paths.figure_png}")


if __name__ == "__main__":
    main()