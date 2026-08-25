"""FigS16: NMDetective-AI scores for rule-concordant and discordant PTCs."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from loguru import logger
from scipy import stats

from NMD.analysis.gnomad_classification import (
    AI_CATEGORIES,
    apply_gmm_classification,
    filter_transcript_eligibility,
    gmm_parameter_table,
    load_classified_rare_ptcs,
)
from NMD.config import EVADING_2_TRIGGERING_COLOUR_GRAD, MANUSCRIPT_TABLES_DIR
from NMD.manuscript.output import get_paths
from NMD.manuscript.selection.gnomad_rarity_and_constrain import COMMON_PTC_FILE


SCRIPT_NAME = "gnomad_rule_ai_disagreements"
SUPPLEMENTARY_TABLE = MANUSCRIPT_TABLES_DIR / "gnomad_rule_ai_disagreements.xlsx"
DPI = 300
FIGURE_SIZE = (14, 18)
GROUP_ORDER = (
    "Rule triggering / AI triggering",
    "Rule triggering / AI evading",
    "Rule evading / AI evading",
    "Rule evading / AI triggering",
)
GROUP_COLORS = {
    "Rule triggering / AI triggering": EVADING_2_TRIGGERING_COLOUR_GRAD[4],
    "Rule triggering / AI evading": EVADING_2_TRIGGERING_COLOUR_GRAD[0],
    "Rule evading / AI evading": EVADING_2_TRIGGERING_COLOUR_GRAD[0],
    "Rule evading / AI triggering": EVADING_2_TRIGGERING_COLOUR_GRAD[4],
}


def process_data(source_data_path=None, regenerate=True):
    """Build rare/common score distributions and rule/AI comparison groups."""
    if not regenerate and source_data_path is not None and source_data_path.exists():
        required_sheets = {
            "Cohort_Scores",
            "Variant_Scores",
            "Group_Summary",
            "GMM_Parameters",
        }
        workbook = pd.ExcelFile(source_data_path)
        if required_sheets.issubset(workbook.sheet_names):
            cohort_scores = pd.read_excel(source_data_path, sheet_name="Cohort_Scores")
            scores = pd.read_excel(source_data_path, sheet_name="Variant_Scores")
            summary = pd.read_excel(source_data_path, sheet_name="Group_Summary")
            parameters = pd.read_excel(source_data_path, sheet_name="GMM_Parameters")
            thresholds = tuple(parameters["lower_boundary"].dropna().tolist())
            return cohort_scores, scores, summary, thresholds
        logger.info("Cached Fig. S16 workbook predates the combined figure; regenerating")

    variants, classification, exclusion_summary = load_classified_rare_ptcs()
    cohort_scores = variants[
        ["NMDetectiveAI_prediction", "ai_category"]
    ].copy()
    cohort_scores["frequency"] = "Rare"

    common = pd.read_csv(COMMON_PTC_FILE, sep="\t")
    common = common[common["NMDetectiveAI_status"].eq("processed")].copy()
    common, common_exclusion_summary = filter_transcript_eligibility(common)
    common = apply_gmm_classification(common, classification)
    common_scores = common[["NMDetectiveAI_prediction", "ai_category"]].copy()
    common_scores["frequency"] = "Common"
    cohort_scores = pd.concat([cohort_scores, common_scores], ignore_index=True)

    variants["comparison_group"] = np.select(
        [
            (variants["rule_status"] == "Triggering")
            & (variants["ai_category"] == "Triggering"),
            (variants["rule_status"] == "Triggering")
            & (variants["ai_category"] == "Evading"),
            (variants["rule_status"] == "Evading")
            & (variants["ai_category"] == "Evading"),
            (variants["rule_status"] == "Evading")
            & (variants["ai_category"] == "Triggering"),
        ],
        GROUP_ORDER,
        default="AI intermediate",
    )
    variants["assigned_component_posterior"] = np.select(
        [
            variants["ai_category"] == "Evading",
            variants["ai_category"] == "Triggering",
        ],
        [variants["evading_posterior"], variants["triggering_posterior"]],
        default=np.nan,
    )
    variants["is_penultimate_coding_exon"] = (
        variants["ptc_exon_idx"] == variants["num_cds_exons"] - 2
    )
    variants["near_forward_rule_boundary"] = (
        (
            variants["is_penultimate_coding_exon"]
            & variants["distance_from_last_ejc"].between(56, 100)
        )
        | variants["ptc_cds_position"].between(151, 250)
        | variants["ptc_exon_length"].between(300, 400)
    )
    variants["near_reverse_rule_boundary"] = (
        (
            variants["rule_category"].eq("55-nt rule")
            & variants["distance_from_last_ejc"].between(31, 55)
        )
        | (
            variants["rule_category"].eq("Start-proximal")
            & variants["ptc_cds_position"].between(101, 150)
        )
        | (
            variants["rule_category"].eq("Long exon")
            & variants["ptc_exon_length"].between(401, 500)
        )
    )

    scores = variants[variants["comparison_group"] != "AI intermediate"][
        [
            "comparison_group",
            "NMDetectiveAI_prediction",
            "assigned_component_posterior",
        ]
    ].copy()
    summary_rows = []
    for group in GROUP_ORDER:
        group_scores = scores[scores["comparison_group"] == group]
        summary_rows.append(
            {
                "comparison_group": group,
                "count": len(group_scores),
                "median_score": group_scores["NMDetectiveAI_prediction"].median(),
                "q25_score": group_scores["NMDetectiveAI_prediction"].quantile(0.25),
                "q75_score": group_scores["NMDetectiveAI_prediction"].quantile(0.75),
                "posterior_ge_0.80": (group_scores["assigned_component_posterior"] >= 0.80).sum(),
                "posterior_ge_0.90": (group_scores["assigned_component_posterior"] >= 0.90).sum(),
                "posterior_ge_0.95": (group_scores["assigned_component_posterior"] >= 0.95).sum(),
            }
        )
    summary = pd.DataFrame(summary_rows)

    disagreement_mask = (
        (
            variants["rule_status"].eq("Triggering")
            & variants["ai_category"].eq("Evading")
        )
        | (
            variants["rule_status"].eq("Evading")
            & variants["ai_category"].eq("Triggering")
        )
    )
    disagreements = variants[disagreement_mask].copy()
    disagreements["near_relevant_rule_boundary"] = np.where(
        disagreements["rule_status"].eq("Triggering"),
        disagreements["near_forward_rule_boundary"],
        disagreements["near_reverse_rule_boundary"],
    )
    disagreements["within_3nt_downstream_junction"] = (
        disagreements["distance_to_downstream_junction"] <= 3
    )
    disagreements["within_55nt_downstream_junction"] = (
        disagreements["distance_to_downstream_junction"] <= 55
    )
    disagreements["posterior_ge_0.90_nonboundary"] = (
        (disagreements["assigned_component_posterior"] >= 0.90)
        & ~disagreements["near_relevant_rule_boundary"]
    )
    reclassified = disagreements[
        disagreements["comparison_group"].eq("Rule triggering / AI evading")
    ].copy()
    confident_reclassified = reclassified[
        reclassified["posterior_ge_0.90_nonboundary"]
    ].copy()
    other_rule_triggering = variants[
        variants["rule_status"].eq("Triggering")
        & ~variants.index.isin(confident_reclassified.index)
    ].copy()
    other_rule_triggering["within_3nt_downstream_junction"] = (
        other_rule_triggering["distance_to_downstream_junction"] <= 3
    )
    other_rule_triggering["within_55nt_downstream_junction"] = (
        other_rule_triggering["distance_to_downstream_junction"] <= 55
    )

    reclassification_summary_rows = [
        {
            "metric": "Rule triggering / AI evading variants",
            "focal_count": len(reclassified),
        },
        {
            "metric": "Penultimate coding exon outside final 55 nt",
            "focal_count": int((
                reclassified["is_penultimate_coding_exon"]
                & reclassified["distance_from_last_ejc"].gt(55)
            ).sum()),
        },
        {
            "metric": "Near a forward positional-rule boundary",
            "focal_count": int(reclassified["near_relevant_rule_boundary"].sum()),
            "focal_percentage": 100 * reclassified["near_relevant_rule_boundary"].mean(),
        },
        {
            "metric": "Nonboundary high-confidence reclassifications",
            "focal_count": len(confident_reclassified),
            "focal_percentage": 100 * len(confident_reclassified) / len(reclassified),
            "score_ceiling": confident_reclassified["NMDetectiveAI_prediction"].max(),
            "minimum_evading_posterior": confident_reclassified[
                "evading_posterior"
            ].min(),
        },
    ]
    for feature, label in (
        ("within_55nt_downstream_junction", "Within 55 nt of downstream junction"),
        ("within_3nt_downstream_junction", "Within 3 nt of downstream junction"),
    ):
        contingency_table = [
            [
                int(confident_reclassified[feature].sum()),
                int((~confident_reclassified[feature]).sum()),
            ],
            [
                int(other_rule_triggering[feature].sum()),
                int((~other_rule_triggering[feature]).sum()),
            ],
        ]
        odds_ratio, p_value = stats.fisher_exact(contingency_table)
        confidence_interval = stats.contingency.odds_ratio(
            contingency_table,
            kind="conditional",
        ).confidence_interval()
        reclassification_summary_rows.append(
            {
                "metric": label,
                "focal_count": contingency_table[0][0],
                "focal_total": len(confident_reclassified),
                "focal_percentage": 100 * confident_reclassified[feature].mean(),
                "reference_count": contingency_table[1][0],
                "reference_total": len(other_rule_triggering),
                "reference_percentage": 100 * other_rule_triggering[feature].mean(),
                "odds_ratio": odds_ratio,
                "ci_95_lower": confidence_interval.low,
                "ci_95_upper": confidence_interval.high,
                "fisher_p_value": p_value,
            }
        )
    reclassification_summary = pd.DataFrame(reclassification_summary_rows)
    disagreement_columns = [
        "chr",
        "pos",
        "rsid",
        "ref",
        "alt",
        "gene_id",
        "gene_symbol",
        "transcript_id",
        "AC",
        "AF",
        "AN",
        "comparison_group",
        "rule_category",
        "rule_status",
        "ai_category",
        "NMDetectiveAI_prediction",
        "assigned_component_posterior",
        "evading_posterior",
        "intermediate_posterior",
        "triggering_posterior",
        "ptc_cds_position",
        "ptc_exon_idx",
        "num_cds_exons",
        "ptc_exon_length",
        "position_in_exon",
        "distance_to_downstream_junction",
        "distance_from_last_ejc",
        "is_penultimate_coding_exon",
        "near_relevant_rule_boundary",
        "within_3nt_downstream_junction",
        "within_55nt_downstream_junction",
        "posterior_ge_0.90_nonboundary",
    ]
    disagreements = disagreements[disagreement_columns].sort_values(
        ["comparison_group", "assigned_component_posterior"],
        ascending=[True, False],
    )

    if source_data_path is not None:
        source_data_path.parent.mkdir(parents=True, exist_ok=True)
        with pd.ExcelWriter(source_data_path, engine="openpyxl") as writer:
            cohort_scores.to_excel(writer, sheet_name="Cohort_Scores", index=False)
            scores.to_excel(writer, sheet_name="Variant_Scores", index=False)
            summary.to_excel(writer, sheet_name="Group_Summary", index=False)
            gmm_parameter_table(classification).to_excel(
                writer,
                sheet_name="GMM_Parameters",
                index=False,
            )
            exclusion_summary.to_excel(
                writer,
                sheet_name="Rare_Eligibility",
                index=False,
            )
            common_exclusion_summary.to_excel(
                writer,
                sheet_name="Common_Eligibility",
                index=False,
            )
        logger.info(f"Results saved to {source_data_path}")

        with pd.ExcelWriter(SUPPLEMENTARY_TABLE, engine="openpyxl") as writer:
            disagreements.to_excel(writer, sheet_name="Disagreements", index=False)
            reclassification_summary.to_excel(
                writer,
                sheet_name="Reclassification_Summary",
                index=False,
            )
            summary.to_excel(writer, sheet_name="Group_Summary", index=False)
            gmm_parameter_table(classification).to_excel(
                writer,
                sheet_name="GMM_Parameters",
                index=False,
            )
            exclusion_summary.to_excel(
                writer,
                sheet_name="Transcript_Eligibility",
                index=False,
            )
        logger.info(f"Supplementary table saved to {SUPPLEMENTARY_TABLE}")

    return cohort_scores, scores, summary, classification.thresholds


def _plot_cohort_distribution(axis, cohort_scores, parameters, thresholds, frequency):
    """Plot one cohort against the rare-fitted GMM components."""
    predictions = cohort_scores.loc[
        cohort_scores["frequency"].eq(frequency), "NMDetectiveAI_prediction"
    ].to_numpy()
    x_values = np.linspace(predictions.min(), predictions.max(), 1000)
    component_densities = []
    for row in parameters.itertuples(index=False):
        component_densities.append(
            row.weight
            * stats.norm.pdf(x_values, row.mean, row.standard_deviation)
        )
    colors = [
        EVADING_2_TRIGGERING_COLOUR_GRAD[0],
        "#bdbdbd",
        EVADING_2_TRIGGERING_COLOUR_GRAD[4],
    ]

    axis.hist(predictions, bins=100, density=True, color="#d9d9d9", alpha=0.65)
    axis.plot(x_values, np.sum(component_densities, axis=0), color="black", linewidth=2, label="Rare-fitted mixture")
    for density, category, color in zip(component_densities, AI_CATEGORIES, colors):
        axis.plot(x_values, density, linestyle="--", color=color, linewidth=1.8, label=category)
    for threshold, color in zip(
        thresholds,
        [EVADING_2_TRIGGERING_COLOUR_GRAD[0], EVADING_2_TRIGGERING_COLOUR_GRAD[4]],
    ):
        axis.axvline(threshold, color=color, linestyle=":", linewidth=1.8)
    axis.set_title(f"{frequency} PTCs (n={len(predictions):,})", fontsize=13, fontweight="bold")
    axis.set_ylabel("Density", fontsize=11, fontweight="bold")
    axis.legend(frameon=False, fontsize=9, ncol=2)


def _plot_cohort_boxplot(axis, cohort_scores, thresholds, frequency):
    """Plot score distributions for the three final AI classes."""
    subset = cohort_scores[cohort_scores["frequency"].eq(frequency)]
    values = [
        subset.loc[subset["ai_category"].eq(category), "NMDetectiveAI_prediction"].to_numpy()
        for category in AI_CATEGORIES
    ]
    colors = [
        EVADING_2_TRIGGERING_COLOUR_GRAD[0],
        "#bdbdbd",
        EVADING_2_TRIGGERING_COLOUR_GRAD[4],
    ]
    boxplot = axis.boxplot(
        values,
        tick_labels=AI_CATEGORIES,
        patch_artist=True,
        widths=0.6,
        showfliers=False,
        medianprops={"color": "black", "linewidth": 1.5},
    )
    for box, color in zip(boxplot["boxes"], colors):
        box.set_facecolor(color)
        box.set_alpha(0.75)
    for threshold, color in zip(
        thresholds,
        [EVADING_2_TRIGGERING_COLOUR_GRAD[0], EVADING_2_TRIGGERING_COLOUR_GRAD[4]],
    ):
        axis.axhline(threshold, color=color, linestyle=":", linewidth=1.8)
    for position, category_values in enumerate(values, start=1):
        axis.text(
            position,
            0.03,
            f"n={len(category_values):,}\n({100 * len(category_values) / len(subset):.1f}%)",
            transform=axis.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=9,
        )
    axis.set_title(f"{frequency} PTC classifications", fontsize=13, fontweight="bold")
    axis.set_ylabel("NMDetective-AI prediction", fontsize=11, fontweight="bold")


def plot_from_table(cohort_scores, scores, summary, parameters, thresholds):
    """Plot final-model cohort distributions and rule/AI score comparisons."""
    fig, axes = plt.subplots(4, 2, figsize=FIGURE_SIZE)
    panel_labels = tuple("abcdefgh")

    _plot_cohort_distribution(axes[0, 0], cohort_scores, parameters, thresholds, "Rare")
    _plot_cohort_boxplot(axes[0, 1], cohort_scores, thresholds, "Rare")
    _plot_cohort_distribution(axes[1, 0], cohort_scores, parameters, thresholds, "Common")
    _plot_cohort_boxplot(axes[1, 1], cohort_scores, thresholds, "Common")

    bins = np.linspace(
        scores["NMDetectiveAI_prediction"].min(),
        scores["NMDetectiveAI_prediction"].max(),
        70,
    )
    evading_threshold, triggering_threshold = thresholds

    for axis, group in zip(axes[2:, :].flat, GROUP_ORDER):
        group_scores = scores.loc[
            scores["comparison_group"] == group,
            "NMDetectiveAI_prediction",
        ]
        group_summary = summary[summary["comparison_group"] == group].iloc[0]
        axis.hist(
            group_scores,
            bins=bins,
            density=True,
            color=GROUP_COLORS[group],
            alpha=0.75,
            edgecolor="none",
        )
        axis.axvline(evading_threshold, color=EVADING_2_TRIGGERING_COLOUR_GRAD[0], linestyle="--", linewidth=1.5)
        axis.axvline(triggering_threshold, color=EVADING_2_TRIGGERING_COLOUR_GRAD[4], linestyle="--", linewidth=1.5)
        axis.set_title(group.replace(" / ", "\n"), fontsize=13, fontweight="bold")
        axis.text(
            0.97,
            0.92,
            f"n={int(group_summary['count']):,}\nmedian={group_summary['median_score']:.2f}",
            transform=axis.transAxes,
            ha="right",
            va="top",
            fontsize=10,
        )
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.tick_params(labelsize=10)

    for axis in axes[2:, 0]:
        axis.set_ylabel("Density", fontsize=11, fontweight="bold")
    for axis in (axes[0, 0], axes[1, 0], *axes[-1, :]):
        axis.set_xlabel("NMDetective-AI prediction", fontsize=11, fontweight="bold")
    for panel_label, axis in zip(panel_labels, axes.flat):
        axis.text(
            -0.10,
            1.06,
            panel_label,
            transform=axis.transAxes,
            fontsize=15,
            fontweight="bold",
            va="top",
        )
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    fig.suptitle(
        "gnomAD PTC score distributions and positional-rule concordance",
        fontsize=17,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.985), h_pad=2.2, w_pad=2.0)
    return fig


def main(
    figure_label: str | None = None,
    figure_number: str | None = None,
    regenerate: bool = True,
):
    """Generate FigS16 rule/AI agreement score distributions."""
    paths = get_paths(
        script_name=SCRIPT_NAME,
        figure_label=figure_label,
        figure_number=figure_number,
        source_data_ext=".xlsx",
    )
    cohort_scores, scores, summary, thresholds = process_data(paths.source_data, regenerate)
    parameters = pd.read_excel(paths.source_data, sheet_name="GMM_Parameters")
    figure = plot_from_table(
        cohort_scores,
        scores,
        summary,
        parameters,
        thresholds,
    )
    figure.savefig(paths.figure_png, dpi=DPI, bbox_inches="tight")
    figure.savefig(paths.figure_pdf, bbox_inches="tight")
    plt.close(figure)
    logger.success("FigS16 rule/AI disagreement distributions complete")


if __name__ == "__main__":
    main()