"""Figure 8d: gnomAD PTC rarity and gene constraint."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from loguru import logger
from scipy.stats import fisher_exact
import statsmodels.api as sm

from NMD.analysis.gnomad_classification import (
    AI_CATEGORIES,
    RULE_CATEGORIES,
    apply_gmm_classification,
    filter_transcript_eligibility,
    gmm_parameter_table,
    load_classified_rare_ptcs,
)
from NMD.config import (
    EVADING_2_TRIGGERING_COLOUR_GRAD,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
)
from NMD.manuscript.output import get_paths


SCRIPT_NAME = "gnomad_rarity_and_constrain"
COMMON_PTC_FILE = (
    PROCESSED_DATA_DIR
    / "gnomad_v4.1"
    / "annotated_common"
    / "gnomad.v4.1.all_chromosomes.common_stopgain_snv.mane.annotated_with_predictions.tsv"
)
CONSTRAINT_FILE = (
    RAW_DATA_DIR
    / "annotations"
    / "supplementary_dataset_11_full_constraint_metrics.tsv"
)
CONSTRAINT_GROUPS = ("LOEUF 0-1", "LOEUF 2-9")
FREQUENCY_GROUPS = ("Rare", "Common")
GROUP_ORDER = (
    ("LOEUF 0-1", "Rare"),
    ("LOEUF 0-1", "Common"),
    ("LOEUF 2-9", "Rare"),
    ("LOEUF 2-9", "Common"),
)
COLORS = {
    "Evading": EVADING_2_TRIGGERING_COLOUR_GRAD[0],
    "Intermediate": "#bdbdbd",
    "Triggering": EVADING_2_TRIGGERING_COLOUR_GRAD[4],
}
DPI = 300


def load_constraint_metrics() -> pd.DataFrame:
    """Load one LOEUF decile annotation per gene, preferring canonical rows."""
    constraint = pd.read_csv(
        CONSTRAINT_FILE,
        sep="\t",
        usecols=["gene", "oe_lof_upper_bin", "canonical"],
    )
    canonical = constraint[constraint["canonical"].eq(True)].drop_duplicates("gene")
    other = constraint[~constraint["gene"].isin(canonical["gene"])].drop_duplicates("gene")
    constraint = pd.concat([canonical, other], ignore_index=True)
    return constraint.rename(
        columns={"gene": "gene_symbol", "oe_lof_upper_bin": "loeuf_decile"}
    )[["gene_symbol", "loeuf_decile"]]


def _add_constraint_group(variants: pd.DataFrame, frequency: str) -> pd.DataFrame:
    """Attach LOEUF strata and a frequency label to classified variants."""
    variants = variants.merge(load_constraint_metrics(), on="gene_symbol", how="left")
    variants["constraint_group"] = np.select(
        [
            variants["loeuf_decile"].isin([0, 1]),
            variants["loeuf_decile"].between(2, 9),
        ],
        CONSTRAINT_GROUPS,
        default="Missing",
    )
    variants["frequency"] = frequency
    return variants


def _composition_table(
    variants: pd.DataFrame,
    category_column: str,
    categories: tuple,
) -> pd.DataFrame:
    """Return complete frequency-by-constraint category counts and percentages."""
    full_index = pd.MultiIndex.from_product(
        [CONSTRAINT_GROUPS, FREQUENCY_GROUPS, categories],
        names=["constraint_group", "frequency", category_column],
    )
    summary = (
        variants.groupby(
            ["constraint_group", "frequency", category_column],
            observed=True,
        )
        .size()
        .reindex(full_index, fill_value=0)
        .rename("count")
        .reset_index()
    )
    summary["total"] = summary.groupby(
        ["constraint_group", "frequency"], observed=True
    )["count"].transform("sum")
    summary["percentage"] = 100 * summary["count"] / summary["total"]
    return summary


def _definitive_tests(variants: pd.DataFrame) -> pd.DataFrame:
    """Compare definitive AI-triggering and AI-evading calls within each stratum."""
    definitive = variants[variants["ai_category"].isin(["Triggering", "Evading"])]
    rows = []
    for constraint_group in CONSTRAINT_GROUPS:
        subset = definitive[definitive["constraint_group"].eq(constraint_group)]
        table = pd.crosstab(subset["frequency"], subset["ai_category"]).reindex(
            index=FREQUENCY_GROUPS,
            columns=["Triggering", "Evading"],
            fill_value=0,
        )
        odds_ratio, p_value = fisher_exact(table.to_numpy())
        rows.append(
            {
                "constraint_group": constraint_group,
                "rare_triggering": table.loc["Rare", "Triggering"],
                "rare_evading": table.loc["Rare", "Evading"],
                "common_triggering": table.loc["Common", "Triggering"],
                "common_evading": table.loc["Common", "Evading"],
                "odds_ratio": odds_ratio,
                "p_value": p_value,
            }
        )
    return pd.DataFrame(rows)


def _interaction_model(variants: pd.DataFrame) -> pd.DataFrame:
    """Fit gene-clustered logistic model of rarity, constraint, and interaction."""
    model_data = variants[
        variants["ai_category"].isin(["Triggering", "Evading"])
        & variants["constraint_group"].isin(CONSTRAINT_GROUPS)
    ].copy()
    model_data["is_rare"] = model_data["frequency"].eq("Rare").astype(int)
    model_data["is_constrained"] = model_data["constraint_group"].eq("LOEUF 0-1").astype(int)
    model_data["interaction"] = model_data["is_rare"] * model_data["is_constrained"]
    model_data["is_triggering"] = model_data["ai_category"].eq("Triggering").astype(int)

    predictors = ["is_rare", "is_constrained", "interaction"]
    design = sm.add_constant(model_data[predictors])
    fit = sm.GLM(
        model_data["is_triggering"],
        design,
        family=sm.families.Binomial(),
    ).fit(cov_type="cluster", cov_kwds={"groups": model_data["gene_symbol"]})
    confidence_intervals = fit.conf_int()
    rows = []
    for term in ["const", *predictors]:
        rows.append(
            {
                "term": term,
                "coefficient": fit.params[term],
                "odds_ratio": np.exp(fit.params[term]),
                "ci_lower": np.exp(confidence_intervals.loc[term, 0]),
                "ci_upper": np.exp(confidence_intervals.loc[term, 1]),
                "p_value": fit.pvalues[term],
                "n_variants": len(model_data),
                "n_genes": model_data["gene_symbol"].nunique(),
            }
        )
    return pd.DataFrame(rows)


def process_data(source_data_path=None, regenerate=True):
    """Classify rare and common PTCs and generate Fig. 8d source tables."""
    if not regenerate and source_data_path is not None and source_data_path.exists():
        logger.info(f"Loading existing results from {source_data_path}")
        composition = pd.read_excel(source_data_path, sheet_name="AI_Composition")
        tests = pd.read_excel(source_data_path, sheet_name="Definitive_Tests")
        return composition, tests

    rare, classification, rare_eligibility = load_classified_rare_ptcs()
    rare = _add_constraint_group(rare, "Rare")

    common = pd.read_csv(COMMON_PTC_FILE, sep="\t")
    common = common[common["NMDetectiveAI_status"].eq("processed")].copy()
    common, common_eligibility = filter_transcript_eligibility(common)
    common = apply_gmm_classification(common, classification)
    common = _add_constraint_group(common, "Common")

    variants = pd.concat([rare, common], ignore_index=True)
    variants = variants[variants["constraint_group"].isin(CONSTRAINT_GROUPS)].copy()
    composition = _composition_table(variants, "ai_category", AI_CATEGORIES)
    composition["evading_threshold"] = classification.thresholds[0]
    composition["triggering_threshold"] = classification.thresholds[1]
    definitive_tests = _definitive_tests(variants)
    interaction_model = _interaction_model(variants)
    rule_sensitivity = _composition_table(variants, "rule_category", RULE_CATEGORIES)

    eligibility = pd.concat(
        [
            rare_eligibility.assign(frequency="Rare"),
            common_eligibility.assign(frequency="Common"),
        ],
        ignore_index=True,
    )
    cohort_summary = (
        variants.groupby(["constraint_group", "frequency"], observed=True)
        .agg(variants=("gene_symbol", "size"), genes=("gene_symbol", "nunique"))
        .reset_index()
    )
    common_frequency_note = pd.DataFrame(
        {
            "metric": [
                "Eligible common variants",
                "Eligible common variants with global AF below 0.001",
            ],
            "value": [len(common), int(common["AF"].lt(0.001).sum())],
            "note": [
                "Common source files require AF >= 0.001 overall or in an included ancestry.",
                "Global AF may be below 0.001 when an ancestry-specific AF meets the source criterion.",
            ],
        }
    )

    if source_data_path is not None:
        with pd.ExcelWriter(source_data_path, engine="openpyxl") as writer:
            composition.to_excel(writer, sheet_name="AI_Composition", index=False)
            definitive_tests.to_excel(writer, sheet_name="Definitive_Tests", index=False)
            interaction_model.to_excel(writer, sheet_name="Interaction_Model", index=False)
            rule_sensitivity.to_excel(writer, sheet_name="Rule_Sensitivity", index=False)
            cohort_summary.to_excel(writer, sheet_name="Cohort_Summary", index=False)
            common_frequency_note.to_excel(writer, sheet_name="Frequency_Definition", index=False)
            gmm_parameter_table(classification).to_excel(
                writer, sheet_name="GMM_Parameters", index=False
            )
            eligibility.to_excel(writer, sheet_name="Transcript_Eligibility", index=False)
        logger.info(f"Source data saved to {source_data_path}")

    return composition, definitive_tests


def plot_from_table(composition: pd.DataFrame, tests: pd.DataFrame):
    """Plot AI-category composition for rare and common PTCs within LOEUF strata."""
    fig, ax = plt.subplots(figsize=(7, 15))
    x_positions = np.array([0, 1, 2.7, 3.7])
    bar_width = 0.72
    bottom = np.zeros(len(GROUP_ORDER))
    evading_threshold = composition["evading_threshold"].iloc[0]
    triggering_threshold = composition["triggering_threshold"].iloc[0]
    legend_labels = {
        "Evading": f"Evading (≤ {evading_threshold:.2f})",
        "Intermediate": f"Intermediate ({evading_threshold:.2f} to {triggering_threshold:.2f})",
        "Triggering": f"Triggering (≥ {triggering_threshold:.2f})",
    }

    totals = []
    for constraint_group, frequency in GROUP_ORDER:
        row = composition[
            composition["constraint_group"].eq(constraint_group)
            & composition["frequency"].eq(frequency)
        ]
        totals.append(int(row["total"].iloc[0]))

    for category in AI_CATEGORIES:
        values = []
        for constraint_group, frequency in GROUP_ORDER:
            row = composition[
                composition["constraint_group"].eq(constraint_group)
                & composition["frequency"].eq(frequency)
                & composition["ai_category"].eq(category)
            ]
            values.append(float(row["percentage"].iloc[0]))
        values = np.asarray(values)
        ax.bar(
            x_positions,
            values,
            bar_width,
            bottom=bottom,
            color=COLORS[category],
            label=legend_labels[category],
        )
        for x_position, start, value in zip(x_positions, bottom, values):
            if value >= 7:
                ax.text(
                    x_position,
                    start + value / 2,
                    f"{value:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=14,
                    color="white" if category == "Triggering" else "black",
                )
        bottom += values

    for pair_index, constraint_group in enumerate(CONSTRAINT_GROUPS):
        x_left, x_right = x_positions[pair_index * 2:pair_index * 2 + 2]
        test = tests[tests["constraint_group"].eq(constraint_group)].iloc[0]
        ax.plot([x_left, x_left, x_right, x_right], [102, 104, 104, 102], color="black", linewidth=1)
        ax.text(
            (x_left + x_right) / 2,
            105,
            f"OR={test['odds_ratio']:.2f}\np={test['p_value']:.2g}",
            ha="center",
            va="bottom",
            fontsize=12,
            color=COLORS["Triggering"],
        )

    labels = [
        f"{frequency}\n(n={total:,})"
        for (_, frequency), total in zip(GROUP_ORDER, totals)
    ]
    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels, fontsize=12, rotation=90, ha="center", va="top")
    ax.text(0.5, -0.13, "More constrained\nLOEUF 0-1", transform=ax.get_xaxis_transform(), ha="center", fontsize=12, fontweight="bold")
    ax.text(3.2, -0.13, "Less constrained\nLOEUF 2-9", transform=ax.get_xaxis_transform(), ha="center", fontsize=12, fontweight="bold")
    ax.axvline(1.85, color="#777777", linewidth=1, linestyle="--")
    ax.set_ylabel("NMDetective-AI classification (%)", fontsize=17, fontweight="bold")
    ax.set_ylim(0, 114)
    ax.set_title(
        "NMD selection by variant frequency\nand gene constraint",
        fontsize=19,
        fontweight="bold",
        y=1.07,
    )
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=3,
        frameon=True,
        fontsize=11,
    )
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout(rect=(0, 0.02, 1, 0.98))
    return fig


def main(figure_label=None, figure_number=None, regenerate=True):
    """Generate Fig. 8d and its source-data workbook."""
    paths = get_paths(
        SCRIPT_NAME,
        figure_label=figure_label,
        figure_number=figure_number,
        source_data_ext=".xlsx",
    )
    composition, tests = process_data(paths.source_data, regenerate=regenerate)
    fig = plot_from_table(composition, tests)
    fig.savefig(paths.figure_png, dpi=DPI, bbox_inches="tight")
    fig.savefig(paths.figure_pdf, bbox_inches="tight")
    plt.close(fig)
    logger.success(f"Saved Fig. 8d to {paths.figure_png}")


if __name__ == "__main__":
    main()