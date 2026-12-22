"""Create Extended Data Fig. 2 from NMD-efficiency robustness analyses."""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger

from NMD.config import MANUSCRIPT_SUPPLEMENTARY_FIGURES_DIR
from NMD.manuscript.output import get_paths
from NMD.manuscript.supplementary import (
    NMDeff_distributions,
    expression_nmd_efficiency,
    splicing_confounding,
)

SCRIPT_NAME = "extended_data_e2"
DPI = 300
FIGURE_SIZE = (16, 16)
LEGACY_SOURCE_DIR = MANUSCRIPT_SUPPLEMENTARY_FIGURES_DIR / "source_data" / "FigS3"
NMD_COLUMNS = [
    "dataset",
    "NMDeff",
    "NMDeff_Norm",
    "Last_Exon",
    "Penultimate_Exon",
    "Start_Prox",
    "Long_Exon",
]


def _save_source_data(nmd_data, pangolin_summary, pangolin_data, expression_data,
                      source_path):
    """Save only values required to redraw Extended Data Fig. 2."""
    with pd.ExcelWriter(source_path, engine="openpyxl") as writer:
        for dataset, data in nmd_data.groupby("dataset", sort=False):
            data[NMD_COLUMNS].to_excel(
                writer, sheet_name=f"NMD_{dataset}"[:31], index=False
            )
        pangolin_data[["dataset", "abs_pangolin_score", "NMDeff"]].to_excel(
            writer, sheet_name="splicing_observations", index=False
        )
        pangolin_summary[
            ["dataset", "spearman_rho_all", "spearman_pvalue_all"]
        ].to_excel(writer, sheet_name="splicing_statistics", index=False)
        expression_data[
            ["source", "expression_bin", "NMDeff", "NMDeff_Norm", "prediction"]
        ].to_excel(writer, sheet_name="expression", index=False)


def _load_source_data(source_path):
    """Load plotting data from the Extended Data Fig. 2 workbook."""
    sheets = pd.read_excel(source_path, sheet_name=None)
    nmd_data = pd.concat(
        [table for name, table in sheets.items() if name.startswith("NMD_")],
        ignore_index=True,
    )
    expression = sheets["expression"]
    expression["expression_bin"] = pd.Categorical(
        expression["expression_bin"],
        categories=expression_nmd_efficiency.EXPRESSION_LABELS,
        ordered=True,
    )
    return (
        nmd_data,
        sheets["splicing_statistics"],
        sheets["splicing_observations"],
        expression,
    )


def _load_legacy_source_data():
    """Load former FigS3 panel files for the initial migration."""
    nmd_data = NMDeff_distributions.load_source_data(LEGACY_SOURCE_DIR / "FigS3a.xlsx")
    _, pangolin_summary, pangolin_data = splicing_confounding.load_source_data(
        LEGACY_SOURCE_DIR / "FigS3b.xlsx"
    )
    expression = expression_nmd_efficiency.load_source_data(
        LEGACY_SOURCE_DIR / "FigS3c.csv"
    )
    return nmd_data, pangolin_summary, pangolin_data, expression


def _process_data():
    """Recompute all analyses represented in Extended Data Fig. 2."""
    nmd_data = NMDeff_distributions.process_data()
    _, pangolin_summary, pangolin_data = splicing_confounding.process_data()
    expression = expression_nmd_efficiency.process_data()
    return nmd_data, pangolin_summary, pangolin_data, expression


def plot_from_tables(nmd_data, pangolin_summary, pangolin_data, expression):
    """Draw all NMD-efficiency robustness panels on one aligned canvas."""
    figure = plt.figure(figsize=FIGURE_SIZE)
    nmd_figure, splicing_figure, expression_figure = figure.subfigures(
        3, 1, height_ratios=(2.8, 1, 1), hspace=0.02
    )
    NMDeff_distributions.plot_nmd_analysis(
        nmd_data,
        NMDeff_distributions.VALUE_COL,
        container=nmd_figure,
        panel_labels=tuple("abcdefghi"),
    )
    splicing_confounding.plot_from_table(
        pangolin_data,
        pangolin_summary,
        container=splicing_figure,
        panel_labels=tuple("jkl"),
    )
    expression_nmd_efficiency.plot_from_table(
        expression, container=expression_figure, panel_labels=tuple("mno")
    )
    return figure


def main(figure_label=None, figure_number=None, regenerate=False):
    """Generate Extended Data Fig. 2 and its plotting-only source workbook."""
    paths = get_paths(SCRIPT_NAME, figure_label, figure_number, ".xlsx")
    legacy_paths = [
        LEGACY_SOURCE_DIR / "FigS3a.xlsx",
        LEGACY_SOURCE_DIR / "FigS3b.xlsx",
        LEGACY_SOURCE_DIR / "FigS3c.csv",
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
    logger.success(f"Extended Data Fig. 2 saved to {paths.figure_png}")


if __name__ == "__main__":
    main()


# ============================================================================
# FINAL (JOURNAL) FORMAT, redrawn from the submitted Source Data
# ============================================================================

FINAL_FIGURE = "FigE2"
COHORTS = {"somatic_TCGA": "Somatic TCGA", "germline_TCGA": "Germline TCGA", "GTEx": "GTEx"}
EXPRESSION_SOURCES = {"somatic": "somatic_TCGA", "germline": "germline_TCGA", "GTEx": "GTEx"}
# Hierarchical positional-rule groups, as in the submitted panels. `Penultimate_Exon` is the
# 55-nt rule flag (preprocessing: X55_nt), so it is labelled as such.
RULE_GROUPS = [
    ("Last exon", "#ff9e9d"),
    ("55-nt rule", "#ffb3b3"),
    ("Start-\nproximal", "#ffc8c8"),
    ("Long exon", "#ffdddd"),
    ("Rule-\ntriggering", "#022778"),
]
HIST_COLOR = "#c8c8c8"
EVADING_COLOR = "#ff9e9d"
TRIGGERING_COLOR = "#022778"
QUANTITIES = {
    "NMDeff": ("Raw NMD efficiency", "#c8c8c8"),
    "NMDeff_Norm": ("Normalized NMD efficiency", "#7f7f7f"),
    "prediction": ("NMDetective-AI prediction", "#022778"),
}
HEX_MAX = 400  # above the densest hexagon in any cohort (351, somatic TCGA)
BIN_LABELS = {"1-5": "<5", "5-10": "5–10", "10-25": "10–25", "25-50": "25–50", ">=50": "≥50"}


def _rule_group(data):
    """Hierarchical rule group per PTC (last exon > 55-nt > start-proximal > long exon)."""
    group = np.select(
        [data["Last_Exon"].eq(1), data["Penultimate_Exon"].eq(1), data["Start_Prox"].eq(1),
         data["Long_Exon"].eq(1)],
        [name for name, _ in RULE_GROUPS[:4]],
        default=RULE_GROUPS[4][0],
    )
    return pd.Series(group, index=data.index).str.replace("\n", "")


def _kde(values, grid, bw_adjust=0.5):
    """Gaussian KDE as drawn by seaborn (Scott's bandwidth x bw_adjust)."""
    from scipy.stats import gaussian_kde

    kde = gaussian_kde(values)
    kde.set_bandwidth(kde.factor * bw_adjust)
    return kde(grid)


def _density_panel(panel, data, column, xlabel, xlim, ylabel):
    from NMD.manuscript import figstyle

    fig, ax = figstyle.figure(FINAL_FIGURE, panel)
    values = data[column].dropna()
    ax.hist(values, bins=30, density=True, color=HIST_COLOR, linewidth=0)
    grid = np.linspace(*xlim, 400)
    groups = _rule_group(data)
    for name, color in (("Last exon", EVADING_COLOR), ("Rule-triggering", TRIGGERING_COLOR)):
        subset = data.loc[groups.eq(name), column].dropna()
        ax.plot(grid, _kde(subset, grid), color=color, linewidth=1.0)
        ax.axvline(subset.mean(), color=color, linestyle=(0, (3, 2)), linewidth=0.7)
    ax.set_xlim(xlim)
    ax.set_ylim(bottom=0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    return fig


def _box_panel(panel, data, ylim):
    from NMD.manuscript import figstyle

    fig, ax = figstyle.figure(FINAL_FIGURE, panel)
    groups = _rule_group(data)
    series = [data.loc[groups.eq(name.replace("\n", "")), "NMDeff_Norm"].dropna() for name, _ in RULE_GROUPS]
    boxes = ax.boxplot(
        series, widths=0.6, patch_artist=True,
        medianprops={"color": "black", "linewidth": 0.7},
        whiskerprops={"linewidth": 0.5}, capprops={"linewidth": 0.5},
        boxprops={"linewidth": 0.5},
        flierprops={"marker": "o", "markersize": 1.2, "markeredgewidth": 0.3,
                    "markerfacecolor": "none", "markeredgecolor": "0.4"},
    )
    for patch, (_, color) in zip(boxes["boxes"], RULE_GROUPS):
        patch.set_facecolor(color)
    ax.set_xticks(range(1, len(RULE_GROUPS) + 1))
    ax.set_xticklabels([f"{name}\n({len(s):,})" for (name, _), s in zip(RULE_GROUPS, series)], fontsize=5)
    ax.tick_params(axis="x", length=1.5, pad=1)
    ax.set_ylim(ylim)
    ax.set_ylabel("Normalized\nNMD efficiency")
    return fig


def _hexbin_panel(panel, subset, stats, xlim, ylim, ylabel, colorbar):
    from matplotlib.colors import LogNorm
    from NMD.manuscript import figstyle

    fig, ax = figstyle.figure(FINAL_FIGURE, panel)
    hexes = ax.hexbin(subset["abs_pangolin_score"], subset["NMDeff"], gridsize=40, mincnt=1,
                      cmap="Blues", linewidths=0, norm=LogNorm(vmin=1, vmax=HEX_MAX),
                      extent=(*xlim, *ylim))
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel("Absolute Pangolin score")
    ax.set_ylabel(ylabel)
    ax.text(0.97, 0.96,
            f"ρ = {stats['spearman_rho_all']:.3f}\nP = {figstyle.format_p(stats['spearman_pvalue_all'])}\n"
            f"n = {len(subset):,}",
            transform=ax.transAxes, ha="right", va="top", fontsize=figstyle.BASE_PT)
    if colorbar:
        cbar = fig.colorbar(hexes, ax=ax, fraction=0.06, pad=0.02)
        cbar.set_label("PTCs per hexagon")
        cbar.set_ticks([1, 10, 100])
        cbar.set_ticklabels(["1", "10", "100"])
        cbar.ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        cbar.solids.set_rasterized(False)
        cbar.outline.set_linewidth(0.4)
    return fig


def _expression_panel(panel, data, ylim, ylabel):
    from NMD.manuscript import figstyle

    fig, ax = figstyle.figure(FINAL_FIGURE, panel)
    bins = [b for b in expression_nmd_efficiency.EXPRESSION_LABELS if data["expression_bin"].eq(b).any()]
    width = 0.26
    for offset, (column, (_, color)) in zip((-width, 0, width), QUANTITIES.items()):
        series = [data.loc[data["expression_bin"].eq(b), column].dropna() for b in bins]
        positions = np.arange(len(bins)) + offset
        boxes = ax.boxplot(
            series, positions=positions, widths=width * 0.85, patch_artist=True, showfliers=False,
            medianprops={"color": "white" if column == "prediction" else "black", "linewidth": 0.7},
            whiskerprops={"linewidth": 0.5}, capprops={"linewidth": 0.5}, boxprops={"linewidth": 0.5},
        )
        for patch in boxes["boxes"]:
            patch.set_facecolor(color)
        for position, values in zip(positions, series):
            if len(values) <= 10:  # journal: show individual points when n <= 10
                ax.scatter(np.full(len(values), position), values, s=2, color="black",
                           linewidths=0, zorder=3)
    counts = [int(data["expression_bin"].eq(b).sum()) for b in bins]
    ax.set_xticks(np.arange(len(bins)))
    ax.set_xticklabels([f"{BIN_LABELS[b]}\n({n:,})" for b, n in zip(bins, counts)])
    ax.tick_params(axis="x", length=1.5, pad=1)
    ax.set_xlim(-0.6, len(bins) - 0.4)
    ax.set_ylim(ylim)
    ax.axhline(0, color="0.6", linewidth=0.4, zorder=0)
    ax.set_xlabel("Median transcript expression (TPM)")
    ax.set_ylabel(ylabel)
    return fig


def _key_panel(panel, handles, ncol):
    from NMD.manuscript import figstyle

    fig, ax = figstyle.figure(FINAL_FIGURE, panel)
    ax.axis("off")
    ax.legend(handles=handles, loc="center", ncol=ncol, columnspacing=1.5, handlelength=1.6)
    return fig


def main_final():
    """Extended Data Fig. 2 in journal format from the submitted Source Data workbook."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from NMD.config import PROJ_ROOT
    from NMD.manuscript import figstyle

    source = PROJ_ROOT / "manuscript" / "extended" / "source_data" / "FigE2.xlsx"
    nmd, splice_stats, splice_obs, expression = _load_source_data(source)

    def limits(values, pad=0.03):
        low, high = values.min(), values.max()
        return low - (high - low) * pad, high + (high - low) * pad

    raw_lim, norm_lim = limits(nmd["NMDeff"]), limits(nmd["NMDeff_Norm"])
    letters = iter("abcdefghi")
    for cohort, title in COHORTS.items():
        data = nmd.loc[nmd["dataset"].eq(cohort)].reset_index(drop=True)
        sheet = data.drop(columns="dataset").assign(rule_group=_rule_group(data))
        groups = sheet["rule_group"]
        means = pd.DataFrame([
            {"group": name, "n": int(groups.eq(name).sum()),
             "mean raw NMD efficiency": data.loc[groups.eq(name), "NMDeff"].mean(),
             "mean normalized NMD efficiency": data.loc[groups.eq(name), "NMDeff_Norm"].mean()}
            for name in ("Last exon", "Rule-triggering")
        ])
        raw, norm, box = next(letters), next(letters), next(letters)
        fig = _density_panel(raw, data, "NMDeff", "Raw NMD efficiency", raw_lim, f"{title}\ndensity")
        figstyle.attach_data(fig, {f"{raw}{norm}{box} {title}": sheet, f"{raw}{norm} {title} means": means})
        figstyle.save(fig, FINAL_FIGURE, raw)
        figstyle.save(_density_panel(norm, data, "NMDeff_Norm", "Normalized NMD efficiency", norm_lim, "Density"),
                      FINAL_FIGURE, norm)
        figstyle.save(_box_panel(box, data, norm_lim), FINAL_FIGURE, box)

    splice_lim_x = (0, splice_obs["abs_pangolin_score"].max() * 1.02)
    splice_lim_y = limits(splice_obs["NMDeff"])
    for panel, (cohort, title) in zip("jkl", COHORTS.items()):
        subset = splice_obs.loc[splice_obs["dataset"].eq(cohort)]
        stats = splice_stats.loc[splice_stats["dataset"].eq(cohort)].iloc[0]
        fig = _hexbin_panel(panel, subset, stats, splice_lim_x, splice_lim_y,
                            f"{title}\nraw NMD efficiency", colorbar=(panel == "l"))
        figstyle.attach_data(fig, {
            f"{panel} {title}": subset.drop(columns="dataset"),
            f"{panel} {title} Spearman": pd.DataFrame([{
                "n": len(subset), "Spearman rho": stats["spearman_rho_all"],
                "P (two-sided)": stats["spearman_pvalue_all"]}]),
        })
        figstyle.save(fig, FINAL_FIGURE, panel)

    expression_lim = limits(expression[list(QUANTITIES)].quantile([0.0, 1.0]).stack(), pad=0.0)
    whisker_values = []
    for (_, bin_data) in expression.groupby(["source", "expression_bin"], observed=True):
        for column in QUANTITIES:
            q1, q3 = bin_data[column].quantile([0.25, 0.75])
            inside = bin_data[column][bin_data[column].between(q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1))]
            whisker_values += [inside.min(), inside.max()]
    expression_lim = limits(pd.Series(whisker_values), pad=0.04)
    for panel, (source_name, cohort) in zip("mno", EXPRESSION_SOURCES.items()):
        subset = expression.loc[expression["source"].eq(source_name)]
        title = COHORTS[cohort]
        fig = _expression_panel(panel, subset, expression_lim, f"{title}\nNMD efficiency or prediction")
        sheet = subset.drop(columns="source").assign(
            expression_bin=subset["expression_bin"].astype(str).map(BIN_LABELS))
        figstyle.attach_data(fig, {f"{panel} {title}": sheet.rename(columns={
            "expression_bin": "median TPM bin", "NMDeff": "raw NMD efficiency",
            "NMDeff_Norm": "normalized NMD efficiency", "prediction": "NMDetective-AI prediction"})})
        figstyle.save(fig, FINAL_FIGURE, panel)

    figstyle.save(_key_panel("key1", [
        Patch(color=HIST_COLOR, label="All PTCs"),
        Line2D([], [], color=EVADING_COLOR, linewidth=1.0, label="Last exon (NMD-evading)"),
        Line2D([], [], color=TRIGGERING_COLOR, linewidth=1.0, label="Rule-triggering"),
        Line2D([], [], color="0.3", linewidth=0.7, linestyle=(0, (3, 2)), label="Group mean"),
    ], ncol=4), FINAL_FIGURE, "key1")
    figstyle.save(_key_panel("key2", [
        Patch(facecolor=color, edgecolor="black", linewidth=0.5, label=label)
        for label, color in QUANTITIES.values()
    ], ncol=3), FINAL_FIGURE, "key2")
