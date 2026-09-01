"""Figure S17: gnomAD disease-gene selection by inheritance."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from loguru import logger
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from scipy.stats import fisher_exact, mannwhitneyu

from NMD.config import MANUSCRIPT_TABLES_DIR, OUT_DIR, RAW_DATA_DIR
from NMD.manuscript.output import get_paths
from NMD.manuscript.selection import gnomad_disease_genes


SCRIPT_NAME = "gnomad_inheritance_analysis"
GENCC_FILE = RAW_DATA_DIR / "annotations" / "gencc_submissions_2026-08-18.tsv"
GENCC_DOWNLOAD_DATE = "2026-08-18"
GENCC_SHA256 = "b55f8798476f797f27f2520248b4d66c5019c299e04d08faa7ba20fa8b66c454"
GENE_STATS_FILE = gnomad_disease_genes.SUPP_TABLE
SUPPLEMENTARY_TABLE = MANUSCRIPT_TABLES_DIR / "gnomad_inheritance_analysis.xlsx"
CLINGEN_FILE = OUT_DIR / "ClinVar" / "ClinGen_PTCs_NMDAI_aenmd.csv"
PRIMARY_EVIDENCE = ("Definitive", "Strong", "Moderate")
SENSITIVITY_EVIDENCE = (*PRIMARY_EVIDENCE, "Supportive")
INHERITANCE_ORDER = ("Dominant-only", "Recessive-only", "Mixed")
INHERITANCE_COLORS = {
    "Dominant-only": "#2778ff",
    "Recessive-only": "#ff9e9d",
    "Mixed": "#2d8b4d",
}
EVADING_COLOR = "#ff9e9d"
TRIGGERING_COLOR = "#022778"
DPI = 300
MAX_PTC_COLOR = 50
MIN_PTC_THRESHOLDS = (10, 15, 20, 25)


def _classify_inheritance(assertions: pd.DataFrame) -> pd.DataFrame:
    """Collapse curated gene-disease assertions to one inheritance class per gene."""
    assertions = assertions.copy()
    assertions["has_dominant"] = assertions["moi_title"].eq("Autosomal dominant")
    assertions["has_recessive"] = assertions["moi_title"].isin(
        ["Autosomal recessive", "X-linked recessive"]
    )
    summary = (
        assertions.groupby("gene_symbol", observed=True)
        .agg(
            has_dominant=("has_dominant", "any"),
            has_recessive=("has_recessive", "any"),
            n_gencc_assertions=("sgc_id", "nunique"),
            gencc_assertion_ids=("sgc_id", lambda values: ";".join(sorted(set(values)))),
            gencc_modes=("moi_title", lambda values: ";".join(sorted(set(values.dropna())))),
            gencc_evidence=("classification_title", lambda values: ";".join(sorted(set(values.dropna())))),
            gencc_submitters=("submitter_title", lambda values: ";".join(sorted(set(values.dropna())))),
        )
        .reset_index()
    )
    summary["inheritance_category"] = np.select(
        [
            summary["has_dominant"] & summary["has_recessive"],
            summary["has_dominant"],
            summary["has_recessive"],
        ],
        ["Mixed", "Dominant-only", "Recessive-only"],
        default="Other/unknown",
    )
    return summary


def load_inheritance_annotations(
    evidence_classes: tuple = PRIMARY_EVIDENCE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load GenCC assertions and derive gene-level inheritance categories."""
    assertions = pd.read_csv(GENCC_FILE, sep="\t")
    assertions = assertions[assertions["classification_title"].isin(evidence_classes)].copy()
    return _classify_inheritance(assertions), assertions


def _build_statistical_tests(gene_data: pd.DataFrame, robust_counts: pd.DataFrame) -> pd.DataFrame:
    """Test dominant-only versus recessive-only log odds and robust direction."""
    rows = []
    for test_column, test_name in [("log_odds_t1", "Test 1"), ("log_odds_t2", "Test 2")]:
        dominant = gene_data.loc[
            gene_data["inheritance_category"].eq("Dominant-only"), test_column
        ].dropna()
        recessive = gene_data.loc[
            gene_data["inheritance_category"].eq("Recessive-only"), test_column
        ].dropna()
        statistic, p_value = mannwhitneyu(dominant, recessive, alternative="two-sided")
        rows.append(
            {
                "comparison": f"{test_name}: dominant-only vs recessive-only",
                "test": "Mann-Whitney U",
                "statistic": statistic,
                "odds_ratio": np.nan,
                "p_value": p_value,
                "dominant_n": len(dominant),
                "dominant_median": dominant.median(),
                "recessive_n": len(recessive),
                "recessive_median": recessive.median(),
            }
        )

    table = (
        robust_counts.pivot(
            index="inheritance_category",
            columns="direction",
            values="count",
        )
        .reindex(
            index=["Dominant-only", "Recessive-only"],
            columns=["Triggering-enriched", "Evading-enriched"],
            fill_value=0,
        )
        .fillna(0)
        .astype(int)
    )
    odds_ratio, p_value = fisher_exact(table.to_numpy())
    rows.append(
        {
            "comparison": "Robust direction: dominant-only vs recessive-only",
            "test": "Fisher exact",
            "statistic": np.nan,
            "odds_ratio": odds_ratio,
            "p_value": p_value,
            "dominant_n": int(table.loc["Dominant-only"].sum()),
            "dominant_median": np.nan,
            "recessive_n": int(table.loc["Recessive-only"].sum()),
            "recessive_median": np.nan,
        }
    )
    return pd.DataFrame(rows)


def process_data(source_data_path=None, regenerate=True):
    """Annotate tested genes, compute inheritance tests, and write source tables."""
    if not regenerate and source_data_path is not None and source_data_path.exists():
        gene_data = pd.read_excel(source_data_path, sheet_name="Gene_Annotations")
        robust_counts = pd.read_excel(source_data_path, sheet_name="Robust_Direction")
        statistical_tests = pd.read_excel(source_data_path, sheet_name="Statistical_Tests")
        clingen_data = pd.read_excel(source_data_path, sheet_name="ClinGen_Annotations")
        return gene_data, robust_counts, statistical_tests, clingen_data

    stats = pd.read_csv(GENE_STATS_FILE)
    inheritance, assertions = load_inheritance_annotations(PRIMARY_EVIDENCE)
    sensitivity, _ = load_inheritance_annotations(SENSITIVITY_EVIDENCE)
    sensitivity = sensitivity[["gene_symbol", "inheritance_category"]].rename(
        columns={"inheritance_category": "sensitivity_inheritance_category"}
    )

    gene_data = stats.merge(inheritance, on="gene_symbol", how="left")
    gene_data = gene_data.merge(sensitivity, on="gene_symbol", how="left")
    gene_data["inheritance_category"] = gene_data["inheritance_category"].fillna("Unclassified")
    gene_data["sensitivity_inheritance_category"] = gene_data[
        "sensitivity_inheritance_category"
    ].fillna("Unclassified")
    gene_data["gencc_download_date"] = GENCC_DOWNLOAD_DATE
    gene_data["gencc_sha256"] = GENCC_SHA256

    robust_mask = (
        gene_data["p_value_fdr_t1"].lt(gnomad_disease_genes.FDR_T1_THRESHOLD)
        & gene_data["p_value_fdr_t2"].lt(gnomad_disease_genes.FDR_T2_THRESHOLD)
        & np.sign(gene_data["log_odds_t1"]).eq(np.sign(gene_data["log_odds_t2"]))
    )
    gene_data["passes_both_fdr_sign_agreement"] = robust_mask
    gene_data["robust_direction"] = np.select(
        [robust_mask & gene_data["log_odds_t1"].gt(0), robust_mask],
        ["Triggering-enriched", "Evading-enriched"],
        default="Not robust",
    )

    full_index = pd.MultiIndex.from_product(
        [INHERITANCE_ORDER, ("Evading-enriched", "Triggering-enriched")],
        names=["inheritance_category", "direction"],
    )
    robust_counts = (
        gene_data[gene_data["passes_both_fdr_sign_agreement"]]
        .groupby(["inheritance_category", "robust_direction"], observed=True)
        .size()
        .reindex(full_index, fill_value=0)
        .rename("count")
        .reset_index()
        .rename(columns={"robust_direction": "direction"})
    )
    robust_counts["category_total"] = robust_counts.groupby(
        "inheritance_category", observed=True
    )["count"].transform("sum")
    robust_counts["percentage"] = np.where(
        robust_counts["category_total"].gt(0),
        100 * robust_counts["count"] / robust_counts["category_total"],
        0,
    )
    statistical_tests = _build_statistical_tests(gene_data, robust_counts)
    clingen_data = load_clingen_annotations()

    tested_assertions = assertions[assertions["gene_symbol"].isin(stats["gene_symbol"])].copy()
    assertion_columns = [
        "sgc_id",
        "version_number",
        "gene_curie",
        "gene_symbol",
        "disease_curie",
        "disease_title",
        "classification_title",
        "moi_curie",
        "moi_title",
        "submitter_title",
        "submitted_as_public_report_url",
        "submitted_run_date",
    ]
    tested_assertions = tested_assertions[assertion_columns]
    sensitivity_summary = (
        gene_data.groupby(
            ["inheritance_category", "sensitivity_inheritance_category"],
            observed=True,
        )
        .size()
        .rename("genes")
        .reset_index()
    )

    def write_workbook(path):
        def _sanitize_for_excel(data: pd.DataFrame) -> pd.DataFrame:
            return data.map(
                lambda value: ILLEGAL_CHARACTERS_RE.sub("", value)
                if isinstance(value, str)
                else value
            )

        path.parent.mkdir(parents=True, exist_ok=True)
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            _sanitize_for_excel(gene_data).to_excel(writer, sheet_name="Gene_Annotations", index=False)
            _sanitize_for_excel(robust_counts).to_excel(writer, sheet_name="Robust_Direction", index=False)
            _sanitize_for_excel(statistical_tests).to_excel(writer, sheet_name="Statistical_Tests", index=False)
            _sanitize_for_excel(clingen_data).to_excel(writer, sheet_name="ClinGen_Annotations", index=False)
            _sanitize_for_excel(tested_assertions).to_excel(writer, sheet_name="GenCC_Assertions", index=False)
            _sanitize_for_excel(sensitivity_summary).to_excel(writer, sheet_name="Sensitivity_Mapping", index=False)

    if source_data_path is not None:
        write_workbook(source_data_path)
    write_workbook(SUPPLEMENTARY_TABLE)
    logger.info(f"Supplementary inheritance table saved to {SUPPLEMENTARY_TABLE}")
    return gene_data, robust_counts, statistical_tests, clingen_data


def plot_from_table(
    gene_data: pd.DataFrame,
    robust_counts: pd.DataFrame,
    statistical_tests: pd.DataFrame,
    clingen_data: pd.DataFrame,
    show_title: bool = True,
    container=None,
    panel_labels: tuple[str, ...] = tuple("abcde"),
):
    """Plot test concordance, inheritance distributions, and robust directions."""
    owns_figure = container is None
    fig = plt.figure(figsize=(14, 17)) if owns_figure else container
    axes = fig.subplots(3, 2)
    ax_correlation, ax_thresholds = axes[0]
    ax_distribution, ax_direction = axes[1]
    ax_clingen = axes[2, 0]
    fig.delaxes(axes[2, 1])

    all_values = pd.concat([gene_data["log_odds_t1"], gene_data["log_odds_t2"]]).dropna()
    padding = 0.05 * (all_values.max() - all_values.min())
    limits = (all_values.min() - padding, all_values.max() + padding)
    scatter = ax_correlation.scatter(
        gene_data["log_odds_t1"],
        gene_data["log_odds_t2"],
        c=gene_data["n_variants"].clip(upper=MAX_PTC_COLOR),
        cmap="viridis",
        s=35,
        alpha=0.75,
        edgecolor="black",
        linewidth=0.35,
    )
    ax_correlation.plot(limits, limits, color="#777777", linestyle="--", linewidth=1.2)
    correlation = np.corrcoef(gene_data["log_odds_t1"], gene_data["log_odds_t2"])[0, 1]
    ax_correlation.text(
        0.97,
        0.03,
        f"Pearson r={correlation:.3f}\nn={len(gene_data)}",
        transform=ax_correlation.transAxes,
        ha="right",
        va="bottom",
        fontsize=11,
        fontweight="bold",
        bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none"},
    )
    colorbar = fig.colorbar(scatter, ax=ax_correlation, pad=0.02)
    colorbar.set_label("PTCs per gene (capped at 50)", fontsize=10)
    ax_correlation.set_xlim(limits)
    ax_correlation.set_ylim(limits)
    ax_correlation.set_xlabel("ln(odds ratio) (Test 1)", fontsize=12, fontweight="bold")
    ax_correlation.set_ylabel("ln(odds ratio) (Test 2)", fontsize=12, fontweight="bold")
    ax_correlation.set_title(f"{panel_labels[0]}  Concordance of gene-level tests", fontsize=13, fontweight="bold", loc="left")
    ax_correlation.grid(alpha=0.2, linestyle=":")

    threshold_correlations = []
    threshold_counts = []
    for minimum_ptcs in MIN_PTC_THRESHOLDS:
        subset = gene_data[gene_data["n_variants"].ge(minimum_ptcs)]
        threshold_correlations.append(
            np.corrcoef(subset["log_odds_t1"], subset["log_odds_t2"])[0, 1]
        )
        threshold_counts.append(len(subset))
    bars = ax_thresholds.bar(
        np.arange(len(MIN_PTC_THRESHOLDS)),
        threshold_correlations,
        color="#4f8fc5",
        edgecolor="black",
        alpha=0.85,
    )
    for bar, count in zip(bars, threshold_counts):
        ax_thresholds.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.025,
            f"n={count}",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    ax_thresholds.set_xticks(
        np.arange(len(MIN_PTC_THRESHOLDS)),
        [f"≥{value}" for value in MIN_PTC_THRESHOLDS],
    )
    ax_thresholds.set_ylim(0, 1.0)
    ax_thresholds.set_xlabel("Minimum PTCs per gene", fontsize=12, fontweight="bold")
    ax_thresholds.set_ylabel("Pearson r", fontsize=12, fontweight="bold")
    ax_thresholds.set_title(f"{panel_labels[1]}  Concordance by variant count", fontsize=13, fontweight="bold", loc="left")
    ax_thresholds.grid(axis="y", alpha=0.2, linestyle=":")

    rng = np.random.default_rng(42)
    centers = np.arange(len(INHERITANCE_ORDER))
    offsets = {"Test 1": -0.19, "Test 2": 0.19}
    test_columns = {"Test 1": "log_odds_t1", "Test 2": "log_odds_t2"}

    for inheritance_index, inheritance in enumerate(INHERITANCE_ORDER):
        subset = gene_data[gene_data["inheritance_category"].eq(inheritance)]
        for test_name, column in test_columns.items():
            values = subset[column].dropna().to_numpy()
            position = inheritance_index + offsets[test_name]
            box = ax_distribution.boxplot(
                values,
                positions=[position],
                widths=0.30,
                patch_artist=True,
                showfliers=False,
                medianprops={"color": "black", "linewidth": 1.5},
            )
            box["boxes"][0].set_facecolor(INHERITANCE_COLORS[inheritance])
            box["boxes"][0].set_alpha(0.55 if test_name == "Test 1" else 0.25)
            if test_name == "Test 2":
                box["boxes"][0].set_hatch("//")
            jitter = rng.uniform(-0.07, 0.07, size=len(values))
            ax_distribution.scatter(
                position + jitter,
                values,
                s=9,
                alpha=0.22,
                color=INHERITANCE_COLORS[inheritance],
                edgecolors="none",
            )

    test_lookup = statistical_tests.set_index("comparison")
    p_t1 = test_lookup.loc["Test 1: dominant-only vs recessive-only", "p_value"]
    p_t2 = test_lookup.loc["Test 2: dominant-only vs recessive-only", "p_value"]
    ax_distribution.axhline(0, color="#777777", linewidth=1, linestyle="--")
    ax_distribution.set_xticks(centers)
    ax_distribution.set_xticklabels(
        [
            f"{category}\n(n={gene_data['inheritance_category'].eq(category).sum()})"
            for category in INHERITANCE_ORDER
        ],
        fontsize=11,
    )
    ax_distribution.set_ylabel("log OR (NMD triggering vs NMD evading)", fontsize=12, fontweight="bold")
    ax_distribution.set_title(
        f"{panel_labels[2]}  Selection statistics by inheritance\nAD vs AR: Test 1 p={p_t1:.2g}; Test 2 p={p_t2:.2g}",
        fontsize=13,
        fontweight="bold",
        loc="left",
    )
    ax_distribution.legend(
        handles=[
            Patch(facecolor="#777777", alpha=0.55, label="Test 1"),
            Patch(facecolor="#777777", alpha=0.25, hatch="//", label="Test 2"),
        ],
        frameon=False,
        loc="upper right",
    )
    ax_distribution.grid(axis="y", alpha=0.2)

    pivot = (
        robust_counts.pivot(
            index="inheritance_category", columns="direction", values="count"
        )
        .reindex(index=INHERITANCE_ORDER, fill_value=0)
        .fillna(0)
    )
    evading = pivot["Evading-enriched"].to_numpy()
    triggering = pivot["Triggering-enriched"].to_numpy()
    ax_direction.bar(centers, evading, color=EVADING_COLOR, label="Evading-enriched")
    ax_direction.bar(
        centers,
        triggering,
        bottom=evading,
        color=TRIGGERING_COLOR,
        label="Triggering-enriched",
    )
    for index, (evading_count, triggering_count) in enumerate(zip(evading, triggering)):
        if evading_count:
            ax_direction.text(index, evading_count / 2, str(int(evading_count)), ha="center", va="center")
        if triggering_count:
            ax_direction.text(
                index,
                evading_count + triggering_count / 2,
                str(int(triggering_count)),
                ha="center",
                va="center",
                color="white",
            )
    fisher_p = test_lookup.loc[
        "Robust direction: dominant-only vs recessive-only", "p_value"
    ]
    ax_direction.set_xticks(centers)
    ax_direction.set_xticklabels(INHERITANCE_ORDER, rotation=20, ha="right", fontsize=11)
    ax_direction.set_ylabel("Genes passing both FDR filters", fontsize=12, fontweight="bold")
    ax_direction.set_title(
        f"{panel_labels[3]}  Robust enrichment direction\nAD vs AR Fisher p={fisher_p:.2g}",
        fontsize=13,
        fontweight="bold",
        loc="left",
    )
    ax_direction.legend(frameon=False, fontsize=10)
    ax_direction.grid(axis="y", alpha=0.2)

    _plot_clingen_annotations_axis(ax_clingen, clingen_data, panel_labels[4])

    for axis in (ax_correlation, ax_thresholds, ax_distribution, ax_direction, ax_clingen):
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    if show_title:
        fig.suptitle(
            "Gene-level NMD selection, inheritance, and ClinGen annotations",
            fontsize=16,
            fontweight="bold",
            y=0.995,
        )
    top = 0.975 if show_title else 1
    if owns_figure:
        fig.tight_layout(rect=(0, 0, 1, top), h_pad=2.5, w_pad=2.0)
    else:
        fig.subplots_adjust(
            left=0.07, right=0.98, bottom=0.05, top=top,
            hspace=0.42, wspace=0.25,
        )
    return fig


def load_clingen_annotations() -> pd.DataFrame:
    """Load ClinGen PTC annotations with available NMDetective-AI scores."""
    data = pd.read_csv(CLINGEN_FILE)
    required_columns = {"escape_canonical", "NMDetective_AI"}
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(
            f"ClinGen data missing required columns: {sorted(missing_columns)}"
        )
    data = data.dropna(subset=["escape_canonical", "NMDetective_AI"]).copy()
    data["clingen_annotation"] = np.where(
        data["escape_canonical"].astype(str).str.lower().eq("true"),
        "Escaping",
        "Triggering",
    )
    return data


def _plot_clingen_annotations_axis(
    axis, data: pd.DataFrame, panel_label: str = "e"
) -> None:
    """Plot NMDetective-AI scores by ClinGen NMD annotation on an axis."""
    categories = ("Triggering", "Escaping")
    values = [
        data.loc[data["clingen_annotation"].eq(category), "NMDetective_AI"].to_numpy()
        for category in categories
    ]
    violin = axis.violinplot(values, positions=(0, 1), showmedians=False)
    for body in violin["bodies"]:
        body.set_facecolor(EVADING_COLOR)
        body.set_edgecolor("black")
        body.set_alpha(0.8)
    for key in ("cbars", "cmins", "cmaxes"):
        violin[key].set_color("black")
        violin[key].set_linewidth(0.7)

    rng = np.random.default_rng(42)
    for position, group_values in enumerate(values):
        jitter = rng.uniform(-0.1, 0.1, size=len(group_values))
        axis.scatter(
            position + jitter,
            group_values,
            alpha=0.1,
            color="black",
            edgecolors="none",
            s=12,
        )

    axis.axhline(0.4, color="black", linestyle="--", linewidth=0.6)
    axis.axhline(-0.33, color="black", linestyle="--", linewidth=0.6)
    axis.set_xticks((0, 1), categories)
    axis.set_xlabel("ClinGen annotation", fontsize=16)
    axis.set_ylabel("NMDetective-AI", fontsize=16)
    axis.set_title(f"{panel_label}  ClinGen NMD annotations", fontsize=13, fontweight="bold", loc="left")
    axis.tick_params(labelsize=12)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def main(figure_label=None, figure_number=None, regenerate=True):
    """Generate Fig. S17 and its source and supplementary tables."""
    paths = get_paths(
        SCRIPT_NAME,
        figure_label=figure_label,
        figure_number=figure_number,
        source_data_ext=".xlsx",
    )
    gene_data, robust_counts, statistical_tests, clingen_data = process_data(
        paths.source_data,
        regenerate=regenerate,
    )
    fig = plot_from_table(gene_data, robust_counts, statistical_tests, clingen_data)
    fig.savefig(paths.figure_png, dpi=DPI, bbox_inches="tight")
    fig.savefig(paths.figure_pdf, bbox_inches="tight")
    plt.close(fig)
    logger.success(f"Saved Fig. S17 to {paths.figure_png}")


if __name__ == "__main__":
    main()