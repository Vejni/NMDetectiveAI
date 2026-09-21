"""Fig. S15: sensitivity of gene-level selection results to intermediate calls."""

from pathlib import Path

import matplotlib.colorbar as mcolorbar
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger

from NMD.manuscript.output import get_paths


SCRIPT_NAME = "intermediate_class_sensitivity"
REVIEW_DIR = Path(__file__).resolve().parents[3] / "reviews" / "gnomad"
POLICIES = (
    (
        "evading_plus_intermediate",
        "a  Gene-level selection when intermediate calls are NMD-evading",
    ),
    (
        "triggering_plus_intermediate",
        "b  Gene-level selection when intermediate calls are NMD-triggering",
    ),
)
POLICY_COLUMN_SUFFIXES = {
    "evading_plus_intermediate": "intermediate_as_evading",
    "triggering_plus_intermediate": "intermediate_as_triggering",
}
POLICY_STATISTIC_COLUMNS = (
    "log_odds_t1",
    "ci_lower_t1",
    "ci_upper_t1",
    "log_odds_t2",
    "ci_lower_t2",
    "ci_upper_t2",
)
DPI = 300


def load_policy_tables() -> dict[str, pd.DataFrame]:
    """Load the precomputed review tables for the two alternate call policies."""
    tables = {}
    for policy, _ in POLICIES:
        table_path = REVIEW_DIR / f"fig6e_{policy}_plotted_genes.csv"
        data = pd.read_csv(table_path)
        required_columns = {
            "gene_symbol",
            "log_odds_t1",
            "ci_lower_t1",
            "ci_upper_t1",
            "log_odds_t2",
            "ci_lower_t2",
            "ci_upper_t2",
            "loeuf_decile",
        }
        missing_columns = required_columns.difference(data.columns)
        if missing_columns:
            raise ValueError(
                f"{table_path} missing required columns: {sorted(missing_columns)}"
            )
        tables[policy] = data.sort_values("log_odds_t1").reset_index(drop=True)
    return tables


def add_policy_statistics(table: pd.DataFrame) -> pd.DataFrame:
    """Append all-gene alternate intermediate-call statistics to Table S10 data."""
    augmented = table.copy()
    table_genes = set(table["gene_symbol"])

    for policy, _ in POLICIES:
        statistics_path = REVIEW_DIR / f"fig6e_{policy}_gene_statistics.csv"
        statistics = pd.read_csv(statistics_path)
        required_columns = {"gene_symbol", *POLICY_STATISTIC_COLUMNS}
        missing_columns = required_columns.difference(statistics.columns)
        if missing_columns:
            raise ValueError(
                f"{statistics_path} missing required columns: "
                f"{sorted(missing_columns)}"
            )
        missing_genes = table_genes.difference(statistics["gene_symbol"])
        if missing_genes:
            raise ValueError(
                f"{statistics_path} missing Table S10 genes: {sorted(missing_genes)}"
            )

        suffix = POLICY_COLUMN_SUFFIXES[policy]
        renamed = statistics[["gene_symbol", *POLICY_STATISTIC_COLUMNS]].rename(
            columns={column: f"{column}_{suffix}" for column in POLICY_STATISTIC_COLUMNS}
        )
        augmented = augmented.merge(
            renamed, on="gene_symbol", how="left", validate="one_to_one"
        )

    return augmented


def _plot_policy(axis, data: pd.DataFrame, title: str) -> None:
    """Draw a paired Test 1/Test 2 lollipop plot for one call policy."""
    color_map = mcolors.LinearSegmentedColormap.from_list(
        "loeuf", ["#ff9e9d", "#022778"]
    )
    for index, row in data.iterrows():
        color = (
            color_map(row["loeuf_decile"] / 9)
            if pd.notna(row["loeuf_decile"])
            else "#808080"
        )
        for value, lower, upper, offset, alpha, marker in (
            (
                row["log_odds_t1"],
                row["ci_lower_t1"],
                row["ci_upper_t1"],
                0.15,
                0.9,
                "o",
            ),
            (
                row["log_odds_t2"],
                row["ci_lower_t2"],
                row["ci_upper_t2"],
                -0.15,
                0.5,
                "s",
            ),
        ):
            axis.errorbar(
                value,
                index + offset,
                xerr=[[max(0, value - lower)], [max(0, upper - value)]],
                fmt=marker,
                markersize=4.5,
                color=color,
                ecolor=color,
                elinewidth=1.2,
                capsize=2.5,
                alpha=alpha,
            )
    n_evading = int(data["log_odds_t1"].lt(0).sum())
    axis.axhline(n_evading - 0.5, color="#777777", linestyle="--", linewidth=0.8)
    axis.axvline(0, color="#777777", linestyle="--", linewidth=0.8)
    axis.set_yticks(np.arange(len(data)))
    axis.set_yticklabels(
        [
            f"{row.gene_symbol} (#PTCs={int(row.n_variants)})"
            for row in data.itertuples()
        ],
        fontsize=9,
    )
    axis.set_xlabel("ln(odds ratio) (NMD triggering vs NMD evading)", fontsize=11)
    axis.set_title(title, fontsize=12, fontweight="bold", loc="left")
    axis.grid(axis="x", alpha=0.25, linestyle=":")
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def plot_from_tables(
    tables: dict[str, pd.DataFrame], container=None, panel_labels=("a", "b")
):
    """Plot alternate intermediate-call policies as paired lollipop panels."""
    owns_figure = container is None
    figure = plt.figure(figsize=(16, 9)) if owns_figure else container
    axes = figure.subplots(1, 2, sharey=False)
    for axis, (policy, title), panel_label in zip(axes, POLICIES, panel_labels):
        _plot_policy(axis, tables[policy], f"{panel_label}  {title[3:]}")

    legend_handles = [
        plt.Line2D([], [], color="#555555", marker="o", linestyle="None", label="Test 1"),
        plt.Line2D([], [], color="#555555", marker="s", linestyle="None", alpha=0.5, label="Test 2"),
    ]
    figure.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, -0.01),
    )
    colorbar_axis = figure.add_axes([0.92, 0.2, 0.015, 0.25])
    colorbar = mcolorbar.ColorbarBase(
        colorbar_axis,
        cmap=mcolors.LinearSegmentedColormap.from_list(
            "loeuf", ["#ff9e9d", "#022778"]
        ),
        norm=mcolors.Normalize(vmin=0, vmax=9),
        orientation="vertical",
    )
    colorbar.set_label("LOEUF decile", fontsize=10)
    if owns_figure:
        figure.tight_layout(rect=(0, 0.04, 0.9, 1))
    else:
        figure.subplots_adjust(left=0.11, right=0.9, bottom=0.12, top=0.96, wspace=0.42)
    return figure


def main(figure_label=None, figure_number=None, regenerate=False):
    """Generate Fig. S15 from the two precomputed intermediate-call analyses."""
    paths = get_paths(
        SCRIPT_NAME,
        figure_label=figure_label,
        figure_number=figure_number,
        source_data_ext=".xlsx",
    )
    if not regenerate and paths.source_data.exists():
        tables = {
            policy: pd.read_excel(paths.source_data, sheet_name=policy)
            for policy, _ in POLICIES
        }
    else:
        tables = load_policy_tables()
        with pd.ExcelWriter(paths.source_data, engine="openpyxl") as writer:
            for policy, data in tables.items():
                data.to_excel(writer, sheet_name=policy, index=False)
    figure = plot_from_tables(tables)
    figure.savefig(paths.figure_png, dpi=DPI, bbox_inches="tight")
    figure.savefig(paths.figure_pdf, bbox_inches="tight")
    plt.close(figure)
    logger.success(f"Saved Fig. S15 to {paths.figure_png}")


if __name__ == "__main__":
    main()
