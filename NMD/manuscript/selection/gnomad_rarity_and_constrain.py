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
from NMD.manuscript import figstyle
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
    """Fig. 6d: NMDetective-AI class of rare and common gnomAD PTCs in constrained (LOEUF decile
    0-1) and less constrained (2-9) genes; two-sided Fisher's exact test on triggering vs evading
    counts, rare vs common, within each stratum."""
    fig, ax = figstyle.figure("Fig6", "d")
    x_positions = np.array([0, 1, 2.6, 3.6])
    bar_width = 0.75
    bottom = np.zeros(len(GROUP_ORDER))
    evading_threshold = composition["evading_threshold"].iloc[0]
    triggering_threshold = composition["triggering_threshold"].iloc[0]
    fmt = lambda v: f"{v:.2f}".replace("-", "\u2212")
    legend_labels = {
        "Evading": f"Evading (\u2264 {fmt(evading_threshold)})",
        "Intermediate": f"Intermediate",
        "Triggering": f"Triggering (\u2265 {fmt(triggering_threshold)})",
    }

    def _row(constraint_group, frequency):
        return composition[composition["constraint_group"].eq(constraint_group)
                           & composition["frequency"].eq(frequency)]

    totals = [int(_row(c, f)["total"].iloc[0]) for c, f in GROUP_ORDER]
    for category in AI_CATEGORIES:
        values = np.array([float(_row(c, f).loc[lambda d: d["ai_category"].eq(category), "percentage"].iloc[0])
                           for c, f in GROUP_ORDER])
        ax.bar(x_positions, values, bar_width, bottom=bottom, color=COLORS[category],
               label=legend_labels[category], linewidth=0)
        for x_position, start, value in zip(x_positions, bottom, values):
            if value >= 7:
                ax.text(x_position, start + value / 2, f"{value:.1f}%", ha="center", va="center",
                        fontsize=figstyle.SMALL_PT, color="white" if category == "Triggering" else "black")
        bottom += values

    for pair_index, constraint_group in enumerate(CONSTRAINT_GROUPS):
        x_left, x_right = x_positions[pair_index * 2:pair_index * 2 + 2]
        test = tests[tests["constraint_group"].eq(constraint_group)].iloc[0]
        ax.plot([x_left, x_left, x_right, x_right], [101.5, 103, 103, 101.5], color="black",
                linewidth=figstyle.LINE_PT, clip_on=False)
        ax.text((x_left + x_right) / 2, 104, f"OR = {test['odds_ratio']:.2f}\nP = {figstyle.format_p(test['p_value'])}",
                ha="center", va="bottom", fontsize=figstyle.BASE_PT)

    ax.set_xticks(x_positions, [f"{f}\n(n = {t:,})" for (_, f), t in zip(GROUP_ORDER, totals)])
    for x_mid, label in ((0.5, "LOEUF 0\u20131\n(more constrained)"), (3.1, "LOEUF 2\u20139\n(less constrained)")):
        ax.annotate(label, xy=(x_mid, 0), xycoords=("data", "axes fraction"), xytext=(0, -20),
                    textcoords="offset points", ha="center", va="top", fontsize=figstyle.BASE_PT)
    ax.axvline(1.8, color="#777777", linewidth=figstyle.LINE_PT, linestyle="--")
    ax.set_ylabel("NMDetective-AI class (%)")
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlim(-0.55, 4.15)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="outside upper center", ncol=1, handlelength=1.0)

    figstyle.attach_data(fig, {
        "6d": composition[["constraint_group", "frequency", "ai_category", "count", "total", "percentage"]].rename(
            columns={"constraint_group": "LOEUF decile group", "ai_category": "NMDetective-AI class",
                     "count": "PTCs", "total": "PTCs in group", "percentage": "percent of group"}),
        "6d test": tests.assign(test="two-sided Fisher's exact test").rename(columns={
            "constraint_group": "LOEUF decile group", "odds_ratio": "odds ratio", "p_value": "P"}),
    })
    return fig


def main(figure_label=None, figure_number=None, regenerate=False):
    """Generate Fig. 6d (the source data workbook is only written when regenerate is True)."""
    paths = get_paths(
        SCRIPT_NAME,
        figure_label=figure_label or "Fig6d",
        figure_number=figure_number or "Fig6",
        source_data_ext=".xlsx",
    )
    composition, tests = process_data(paths.source_data, regenerate=regenerate)
    fig = plot_from_table(composition, tests)
    pdf = figstyle.save(fig, "Fig6", "d")
    logger.success(f"Fig. 6d saved: {pdf}")


if __name__ == "__main__":
    main()
