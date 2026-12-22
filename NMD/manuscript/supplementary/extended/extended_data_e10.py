"""Create Extended Data Fig. 10 from gnomAD inheritance analyses."""

import matplotlib.pyplot as plt
import numpy as np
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


FINAL_FIGURE = "FigE10"
INHERITANCE = gnomad_inheritance_analysis.INHERITANCE_ORDER
INHERITANCE_COLORS = gnomad_inheritance_analysis.INHERITANCE_COLORS
EVADING_COLOR = gnomad_inheritance_analysis.EVADING_COLOR
TRIGGERING_COLOR = gnomad_inheritance_analysis.TRIGGERING_COLOR
LOG_OR_LABEL = "ln OR, NMD-triggering vs NMD-evading PTCs"


def _u_statistics(genes):
    """U statistics of the two-sided Mann-Whitney tests behind the submitted P values (dominant vs recessive)."""
    from scipy.stats import mannwhitneyu

    out = {}
    for column in ("log_odds_t1", "log_odds_t2"):
        dominant = genes.loc[genes["inheritance_category"].eq("Dominant-only"), column].dropna()
        recessive = genes.loc[genes["inheritance_category"].eq("Recessive-only"), column].dropna()
        out[column] = mannwhitneyu(dominant, recessive, alternative="two-sided").statistic
    return out


def _fisher_odds_ratio(robust):
    """Odds ratio of the two-sided Fisher exact test behind the submitted P (triggering vs evading counts)."""
    from scipy.stats import fisher_exact

    table = robust.pivot(index="inheritance_category", columns="direction", values="count").reindex(
        index=["Dominant-only", "Recessive-only"], columns=["Triggering-enriched", "Evading-enriched"]).fillna(0)
    return fisher_exact(table.to_numpy().astype(int)).statistic


def _panel_a(genes):
    from NMD.manuscript import figstyle

    fig, ax = figstyle.figure(FINAL_FIGURE, "a")
    values = pd.concat([genes["log_odds_t1"], genes["log_odds_t2"]])
    pad = 0.05 * (values.max() - values.min())
    limits = (values.min() - pad, values.max() + pad)
    colour = genes["n_variants"].clip(upper=gnomad_inheritance_analysis.MAX_PTC_COLOR)
    points = ax.scatter(genes["log_odds_t1"], genes["log_odds_t2"], c=colour, cmap="viridis", s=4,
                        alpha=0.8, edgecolors="black", linewidths=0.15)
    ax.plot(limits, limits, color="0.45", linestyle=(0, (3, 2)), linewidth=0.6)
    r = np.corrcoef(genes["log_odds_t1"], genes["log_odds_t2"])[0, 1]
    ax.text(0.97, 0.03, f"Pearson r = {r:.2f}\nn = {len(genes)} genes", transform=ax.transAxes,
            ha="right", va="bottom")
    ax.set_xlim(limits)
    ax.set_ylim(limits)
    ax.set_aspect("equal")
    ax.set_xlabel("Test 1 ln OR")
    ax.set_ylabel("Test 2 ln OR")
    cbar = fig.colorbar(points, ax=ax, pad=0.03, aspect=22, ticks=[10, 20, 30, 40, 50])
    cbar.solids.set_rasterized(False)
    cbar.outline.set_linewidth(0.4)
    cbar.ax.set_yticklabels(["10", "20", "30", "40", "≥50"])
    cbar.set_label("PTCs per gene", labelpad=1)
    cbar.ax.yaxis.set_label_position("left")
    figstyle.attach_data(fig, {
        "a genes": genes[["n_variants", "log_odds_t1", "log_odds_t2"]].rename(columns={
            "n_variants": "PTCs", "log_odds_t1": "Test 1 ln OR", "log_odds_t2": "Test 2 ln OR"}),
        "a Pearson r": pd.DataFrame({"n genes": [len(genes)], "Pearson r": [r]}),
    })
    return fig


def _panel_b(genes):
    from NMD.manuscript import figstyle

    fig, ax = figstyle.figure(FINAL_FIGURE, "b")
    rows = []
    for minimum in gnomad_inheritance_analysis.MIN_PTC_THRESHOLDS:
        subset = genes.loc[genes["n_variants"].ge(minimum)]
        rows.append({"minimum PTCs per gene": minimum, "n genes": len(subset),
                     "Pearson r": np.corrcoef(subset["log_odds_t1"], subset["log_odds_t2"])[0, 1]})
    table = pd.DataFrame(rows)
    x = np.arange(len(table))
    ax.bar(x, table["Pearson r"], color="#4f8fc5", width=0.65)
    for xi, (r, n) in enumerate(zip(table["Pearson r"], table["n genes"])):
        ax.text(xi, r + 0.015, f"{r:.2f}\nn = {n}", ha="center", va="bottom", linespacing=1.1)
    ax.set_xticks(x, [f"≥{m}" for m in table["minimum PTCs per gene"]])
    ax.set_ylim(0, 0.75)
    ax.set_xlabel("Minimum PTCs per gene")
    ax.set_ylabel("Pearson r, Test 1 vs Test 2")
    figstyle.attach_data(fig, {"b Pearson r by PTC count": table})
    return fig


def _panel_c(genes, tests):
    from matplotlib.patches import Patch
    from NMD.manuscript import figstyle
    from NMD.manuscript.supplementary.extended.extended_data_e7 import BOX_STYLE

    fig, ax = figstyle.figure(FINAL_FIGURE, "c")
    rng = np.random.default_rng(42)
    for index, category in enumerate(INHERITANCE):
        subset = genes.loc[genes["inheritance_category"].eq(category)]
        for column, offset, test in (("log_odds_t1", -0.19, 1), ("log_odds_t2", 0.19, 2)):
            values = subset[column].dropna().to_numpy()
            box = ax.boxplot([values], positions=[index + offset], widths=0.3, **BOX_STYLE)
            patch = box["boxes"][0]
            patch.set_facecolor(INHERITANCE_COLORS[category])
            patch.set_alpha(0.6 if test == 1 else 0.25)
            if test == 2:
                patch.set_hatch("/////")
            ax.scatter(index + offset + rng.uniform(-0.07, 0.07, len(values)), values, s=1, alpha=0.35,
                       color=INHERITANCE_COLORS[category], linewidths=0, zorder=3)
    ax.axhline(0, color="0.45", linestyle=(0, (3, 2)), linewidth=0.5)
    n = genes["inheritance_category"].value_counts()
    ax.set_xticks(range(len(INHERITANCE)), [f"{c}\n(n = {n[c]})" for c in INHERITANCE])
    ax.set_ylabel(LOG_OR_LABEL)
    lookup = tests.set_index("comparison")["p_value"]
    u = _u_statistics(genes)
    ax.set_title(f"Dominant- vs recessive-only:\nTest 1 U = {u['log_odds_t1']:,.0f}, P = {lookup.iloc[0]:.2f}; "
                 f"Test 2 U = {u['log_odds_t2']:,.0f}, P = {lookup.iloc[1]:.2f}", loc="left",
                 fontsize=figstyle.SMALL_PT)
    ax.legend(handles=[Patch(facecolor="0.5", alpha=0.6, label="Test 1"),
                       Patch(facecolor="0.5", alpha=0.25, hatch="/////", label="Test 2")],
              loc="lower left", ncol=1, handlelength=1.2)
    plotted = genes.loc[genes["inheritance_category"].isin(INHERITANCE)]
    figstyle.attach_data(fig, {
        "c genes": plotted[["inheritance_category", "n_variants", "log_odds_t1", "log_odds_t2"]].rename(columns={
            "n_variants": "PTCs", "log_odds_t1": "Test 1 ln OR", "log_odds_t2": "Test 2 ln OR"}),
        "c tests": tests.loc[tests["comparison"].str.startswith("Test")].assign(
            test="two-sided Mann-Whitney U", U=[u["log_odds_t1"], u["log_odds_t2"]]),
    })
    return fig


def _panel_d(robust, tests):
    from NMD.manuscript import figstyle

    fig, ax = figstyle.figure(FINAL_FIGURE, "d")
    pivot = robust.pivot(index="inheritance_category", columns="direction", values="count").reindex(
        index=list(INHERITANCE), fill_value=0).fillna(0)
    evading = pivot["Evading-enriched"].to_numpy()
    triggering = pivot["Triggering-enriched"].to_numpy()
    x = np.arange(len(INHERITANCE))
    ax.bar(x, evading, color=EVADING_COLOR, width=0.6, label="NMD-evading enriched")
    ax.bar(x, triggering, bottom=evading, color=TRIGGERING_COLOR, width=0.6, label="NMD-triggering enriched")
    for xi, (e, t) in enumerate(zip(evading, triggering)):
        if e:
            ax.text(xi, e / 2, str(int(e)), ha="center", va="center")
        if t:
            ax.text(xi, e + t / 2, str(int(t)), ha="center", va="center", color="white")
    ax.set_xticks(x, list(INHERITANCE))
    ax.set_ylabel("Genes passing both FDR filters")
    p = tests.set_index("comparison")["p_value"].iloc[2]
    odds_ratio = _fisher_odds_ratio(robust)
    ax.set_title(f"Dominant- vs recessive-only: OR = {odds_ratio:.2f}, P = {p:.2f}", loc="left",
                 fontsize=figstyle.SMALL_PT)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), handlelength=1.2)
    figstyle.attach_data(fig, {
        "d gene counts": robust,
        "d test": tests.loc[tests["comparison"].str.startswith("Robust")].assign(
            test="two-sided Fisher exact", odds_ratio=odds_ratio),
    })
    return fig


def _panel_e(clingen):
    from NMD.manuscript import figstyle

    fig, ax = figstyle.figure(FINAL_FIGURE, "e")
    categories = ("Triggering", "Escaping")
    values = [clingen.loc[clingen["clingen_annotation"].eq(c), "NMDetective_AI"].to_numpy() for c in categories]
    violin = ax.violinplot(values, positions=(0, 1), showmedians=False, widths=0.7)
    for body in violin["bodies"]:
        body.set_facecolor(EVADING_COLOR)
        body.set_edgecolor("black")
        body.set_linewidth(0.4)
        body.set_alpha(0.8)
    for key in ("cbars", "cmins", "cmaxes"):
        violin[key].set_color("black")
        violin[key].set_linewidth(0.5)
    rng = np.random.default_rng(42)
    for position, group in enumerate(values):
        ax.scatter(position + rng.uniform(-0.1, 0.1, len(group)), group, s=1.2, color="black", alpha=0.25,
                   linewidths=0, zorder=3)
    ax.axhline(0.4, color=TRIGGERING_COLOR, linestyle=(0, (1, 1.5)), linewidth=0.8)
    ax.axhline(-0.33, color=EVADING_COLOR, linestyle=(0, (1, 1.5)), linewidth=0.8)
    ax.set_xticks((0, 1), [f"{c}\n(n = {len(v)})" for c, v in zip(categories, values)])
    ax.set_xlim(-0.6, 1.6)
    ax.set_xlabel("ClinGen NMD annotation")
    ax.set_ylabel("NMDetective-AI prediction")
    figstyle.attach_data(fig, {"e ClinGen PTCs": clingen.rename(columns={
        "NMDetective_AI": "NMDetective-AI prediction", "clingen_annotation": "ClinGen NMD annotation"})})
    return fig


def main_final():
    """Extended Data Fig. 10 in journal format from the submitted Source Data workbook."""
    from NMD.config import PROJ_ROOT
    from NMD.manuscript import figstyle

    source = PROJ_ROOT / "manuscript" / "extended" / "source_data" / "FigE10.xlsx"
    genes, robust, tests, clingen = _load_source_data(source)
    figstyle.save(_panel_a(genes), FINAL_FIGURE, "a")
    figstyle.save(_panel_b(genes), FINAL_FIGURE, "b")
    figstyle.save(_panel_c(genes, tests), FINAL_FIGURE, "c")
    figstyle.save(_panel_d(robust, tests), FINAL_FIGURE, "d")
    figstyle.save(_panel_e(clingen), FINAL_FIGURE, "e")


if __name__ == "__main__":
    main()