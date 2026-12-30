"""Create Extended Data Fig. 4 from DMS quality-control analyses."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger

from NMD.config import MANUSCRIPT_SUPPLEMENTARY_FIGURES_DIR
from NMD.manuscript.output import get_paths
from NMD.manuscript.supplementary import (
    DMS_interreplicate_correlations_all as replicate_correlations,
    DMS_stop_codon_levels as stop_codon_levels,
)

SCRIPT_NAME = "extended_data_e4"
DPI = 300
FIGURE_SIZE = (18, 11)
LEGACY_SOURCE_DIR = MANUSCRIPT_SUPPLEMENTARY_FIGURES_DIR / "source_data" / "FigS5"


def _save_source_data(all_observations, all_statistics, filtered_observations,
                      filtered_statistics, stop_observations, stop_statistics,
                      source_path):
    """Save only values required to redraw Extended Data Fig. 4."""
    with pd.ExcelWriter(source_path, engine="openpyxl") as writer:
        all_observations[
            ["replicate_x", "replicate_y", "dataset", "pair_label", "pair_index"]
        ].to_excel(writer, sheet_name="all_replicate_pairs", index=False)
        all_statistics[
            ["dataset", "pair_label", "pair_index", "spearman_rho"]
        ].to_excel(writer, sheet_name="all_correlations", index=False)
        filtered_observations[
            ["replicate_x", "replicate_y", "dataset", "pair_label", "pair_index"]
        ].to_excel(writer, sheet_name="filtered_replicate_pairs", index=False)
        filtered_statistics[
            ["dataset", "pair_label", "pair_index", "spearman_rho"]
        ].to_excel(writer, sheet_name="filtered_correlations", index=False)
        stop_observations[["panel", "stop_type", "RNA_level"]].to_excel(
            writer, sheet_name="stop_codon_levels", index=False
        )
        stop_statistics[["panel", "test_stop", "fold_change", "pvalue"]].to_excel(
            writer, sheet_name="stop_codon_tests", index=False
        )


def _load_source_data(source_path):
    """Load plotting data from the Extended Data Fig. 4 workbook."""
    sheets = pd.read_excel(source_path, sheet_name=None)
    return (
        sheets["all_replicate_pairs"],
        sheets["all_correlations"],
        sheets["filtered_replicate_pairs"],
        sheets["filtered_correlations"],
        sheets["stop_codon_levels"],
        sheets["stop_codon_tests"],
    )


def _load_legacy_source_data():
    """Load former FigS5 panel workbooks for the initial migration."""
    all_data = replicate_correlations.load_source_data(LEGACY_SOURCE_DIR / "FigS5a.xlsx")
    filtered_data = replicate_correlations.load_source_data(
        LEGACY_SOURCE_DIR / "FigS5b.xlsx"
    )
    stop_data = stop_codon_levels.load_source_data(LEGACY_SOURCE_DIR / "FigS5c.xlsx")
    return (*all_data, *filtered_data, *stop_data)


def _process_data():
    """Recompute all analyses represented in Extended Data Fig. 4."""
    all_data = replicate_correlations.process_data(min_output_reads=None)
    filtered_data = replicate_correlations.process_data(min_output_reads=10)
    stop_data = stop_codon_levels.process_data()
    return (*all_data, *filtered_data, *stop_data)


def plot_from_tables(all_observations, all_statistics, filtered_observations,
                     filtered_statistics, stop_observations, stop_statistics):
    """Draw the DMS quality-control panels on one aligned canvas."""
    figure = plt.figure(figsize=FIGURE_SIZE)
    outer_grid = figure.add_gridspec(3, 1, height_ratios=(1, 1, 1.05), hspace=0.38)
    all_grid = outer_grid[0].subgridspec(1, 5, wspace=0.25)
    filtered_grid = outer_grid[1].subgridspec(1, 5, wspace=0.25)
    stop_grid = outer_grid[2].subgridspec(1, 3, wspace=0.28)
    all_axes = [figure.add_subplot(all_grid[0, column]) for column in range(5)]
    filtered_axes = [figure.add_subplot(filtered_grid[0, column]) for column in range(5)]
    stop_axes = [figure.add_subplot(stop_grid[0, column]) for column in range(3)]

    replicate_correlations.plot_on_axes(
        all_observations,
        all_statistics,
        all_axes,
        panel_labels=tuple("abcde"),
    )
    replicate_correlations.plot_on_axes(
        filtered_observations,
        filtered_statistics,
        filtered_axes,
        panel_labels=tuple("fghij"),
    )
    stop_codon_levels.plot_on_axes(
        stop_observations,
        stop_statistics,
        stop_axes,
        panel_labels=("k", "l", "m"),
    )
    figure.subplots_adjust(left=0.05, right=0.99, bottom=0.06, top=0.98)
    return figure


def main(figure_label=None, figure_number=None, regenerate=False):
    """Generate Extended Data Fig. 4 and its plotting-only source workbook."""
    paths = get_paths(SCRIPT_NAME, figure_label, figure_number, ".xlsx")
    legacy_paths = [
        LEGACY_SOURCE_DIR / "FigS5a.xlsx",
        LEGACY_SOURCE_DIR / "FigS5b.xlsx",
        LEGACY_SOURCE_DIR / "FigS5c.xlsx",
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
    logger.success(f"Extended Data Fig. 4 saved to {paths.figure_png}")


if __name__ == "__main__":
    main()


# ============================================================================
# FINAL (JOURNAL) FORMAT, redrawn from the submitted Source Data
# ============================================================================

FINAL_FIGURE = "FigE4"
START_PROX = "Start-proximal DMS\n(103 quality genes)"
LIBRARIES = {
    "ATP7A penultimate exon": "ATP7A penultimate exon",
    "BRCA1 penultimate exon": "BRCA1 penultimate exon",
    "BRCA1 start-proximal": "BRCA1 start-proximal",
    START_PROX: "Start-proximal, 103 genes",
    "Long exon DMS\n(BRCA1)": "BRCA1 long exon",
}
PAIR_COLORS = replicate_correlations.PAIR_COLORS
STOP_COLORS = {**stop_codon_levels.STOP_COLORS, "UGG": "#c8c8c8"}


def _replicate_panel(panel, observations, statistics, library, ylabel, title):
    from NMD.manuscript import figstyle

    fig, ax = figstyle.figure(FINAL_FIGURE, panel)
    data = observations.loc[observations["dataset"].eq(library)]
    stats = statistics.loc[statistics["dataset"].eq(library)].sort_values("pair_index")
    low = min(data["replicate_x"].min(), data["replicate_y"].min())
    high = max(data["replicate_x"].max(), data["replicate_y"].max())
    pad = (high - low) * 0.04
    limits = (low - pad, high + pad)
    for index, pair in data.groupby("pair_index"):
        ax.scatter(pair["replicate_x"], pair["replicate_y"], s=0.6, color=PAIR_COLORS[index],
                   alpha=0.35, linewidths=0, rasterized=False)
    ax.plot(limits, limits, color="black", linestyle=(0, (3, 2)), linewidth=0.5)
    ax.set_xlim(limits)
    ax.set_ylim(limits)
    ax.set_aspect("equal")
    lines = []
    for row in stats.itertuples(index=False):
        n = int(data["pair_index"].eq(row.pair_index).sum())
        lines.append((f"ρ = {row.spearman_rho:.2f} (n = {n:,})", PAIR_COLORS[row.pair_index]))
    for i, (text, color) in enumerate(lines):
        ax.text(0.03, 0.97 - i * 0.1, text, transform=ax.transAxes, ha="left", va="top",
                color=color, fontsize=5,
                bbox={"facecolor": "white", "alpha": 0.75, "linewidth": 0, "pad": 0.3})
    ax.set_xlabel("RNA level, replicate i")
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, fontsize=figstyle.BASE_PT, pad=2)
    return fig


LONG_EXON = "Long exon DMS\n(BRCA1)"


def _long_exon_nine_lengths(all_obs, all_stats, filt_obs, filt_stats, stop_obs, stop_stats):
    """Replace the long-exon rows (panels e, j, m) with values recomputed without the 2,000-nt
    library, which was dropped from the experiment. The other libraries keep the submitted values;
    recomputing from the raw tables reproduces those exactly."""
    def swap(submitted, recomputed, key, columns):
        new = recomputed.loc[recomputed[key].eq(LONG_EXON), columns]
        return pd.concat([submitted.loc[submitted[key].ne(LONG_EXON), columns], new], ignore_index=True)

    obs_cols = ["replicate_x", "replicate_y", "dataset", "pair_label", "pair_index"]
    stat_cols = ["dataset", "pair_label", "pair_index", "spearman_rho"]
    a_obs, a_stats = replicate_correlations.process_data(min_output_reads=None)
    f_obs, f_stats = replicate_correlations.process_data(min_output_reads=10)
    s_obs, s_stats = stop_codon_levels.process_data()
    return (swap(all_obs, a_obs, "dataset", obs_cols), swap(all_stats, a_stats, "dataset", stat_cols),
            swap(filt_obs, f_obs, "dataset", obs_cols), swap(filt_stats, f_stats, "dataset", stat_cols),
            swap(stop_obs, s_obs, "panel", ["panel", "stop_type", "RNA_level"]),
            swap(stop_stats, s_stats, "panel", ["panel", "test_stop", "fold_change", "pvalue"]))


def _mann_whitney_u(data, stop):
    """U statistic of the two-sided Mann-Whitney test of `stop` against UGG (the submitted P values)."""
    from scipy.stats import mannwhitneyu

    return mannwhitneyu(data.loc[data["stop_type"].eq(stop), "RNA_level"],
                        data.loc[data["stop_type"].eq("UGG"), "RNA_level"], alternative="two-sided").statistic


def _stop_panel(panel, observations, statistics, library, ylabel, title):
    from NMD.manuscript import figstyle

    fig, ax = figstyle.figure(FINAL_FIGURE, panel)
    data = observations.loc[observations["panel"].eq(library)]
    order = stop_codon_levels.STOP_ORDER
    series = [data.loc[data["stop_type"].eq(s), "RNA_level"] for s in order]
    boxes = ax.boxplot(series, widths=0.55, patch_artist=True, showfliers=False,
                       medianprops={"color": "white", "linewidth": 0.7},
                       whiskerprops={"linewidth": 0.5}, capprops={"linewidth": 0.5},
                       boxprops={"linewidth": 0.5})
    for patch, stop in zip(boxes["boxes"], order):
        patch.set_facecolor(STOP_COLORS[stop])
    boxes["medians"][0].set_color("black")
    whisker_ends = [line.get_ydata()[1] for line in boxes["whiskers"]]
    low, high = min(whisker_ends), max(whisker_ends)
    span = high - low
    stats = statistics.loc[statistics["panel"].eq(library)].set_index("test_stop")
    for position, stop in enumerate(order[1:], start=2):
        row = stats.loc[stop]
        u = _mann_whitney_u(data, stop)
        ax.text(position, high + span * 0.06,
                f"FC = {row.fold_change:.2f}\nU = {u:,.0f}\nP = "
                + figstyle.format_p(row.pvalue).replace(" $\\times$", "\n$\\times$"),
                ha="center", va="bottom", fontsize=figstyle.BASE_PT)
    ax.set_ylim(low - span * 0.05, high + span * 0.68)
    ax.set_xticks(range(1, len(order) + 1))
    ax.set_xticklabels([f"{s}\n(n = {len(v)})" for s, v in zip(order, series)])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=figstyle.BASE_PT, pad=2)
    return fig


def _key_panel(panel, handles, ncol):
    from NMD.manuscript import figstyle

    fig, ax = figstyle.figure(FINAL_FIGURE, panel)
    ax.axis("off")
    ax.legend(handles=handles, loc="center", ncol=ncol, columnspacing=1.5)
    return fig


ANALYSED_GENES_SOURCE = "Fig4f.csv"  # submitted Fig. 4 Source Data: the 96 analysed genes


def _start_prox_96(min_output_reads=10):
    """Panel i: start-proximal replicate pairs restricted to the 96 analysed genes.

    The submitted panel used the 103 genes flagged good quality; the text and Figs 4-5 use the 96
    that remain after dropping genes with >50% of variants above wild-type fitness.
    """
    from itertools import combinations
    from scipy.stats import spearmanr
    from NMD.config import PROJ_ROOT

    genes = set(pd.read_csv(PROJ_ROOT / "manuscript" / "figures" / "source_data" / "Fig4"
                            / ANALYSED_GENES_SOURCE)["gene"])
    config = next(c for c in replicate_correlations.DATASETS if c["name"] == START_PROX)
    data = replicate_correlations._load_dataset(config)
    data = data.loc[data["gene"].isin(genes)]
    observations, statistics = [], []
    for index, (first, second) in enumerate(combinations(range(3), 2)):
        x, y = config["fitness"][first], config["fitness"][second]
        mask = data[[x, y]].notna().all(axis=1)
        mask &= data[config["counts"][first]].ge(min_output_reads)
        mask &= data[config["counts"][second]].ge(min_output_reads)
        pair = data.loc[mask, [x, y]].rename(columns={x: "replicate_x", y: "replicate_y"})
        label = f"R{first + 1} vs R{second + 1}"
        observations.append(pair.assign(dataset=START_PROX, pair_label=label, pair_index=index))
        statistics.append({"dataset": START_PROX, "pair_label": label, "pair_index": index,
                           "spearman_rho": spearmanr(pair["replicate_x"], pair["replicate_y"])[0]})
    return pd.concat(observations, ignore_index=True), pd.DataFrame(statistics), len(genes)


def main_final():
    """Extended Data Fig. 4 in journal format from the submitted Source Data workbook."""
    from matplotlib.lines import Line2D
    from NMD.config import PROJ_ROOT
    from NMD.manuscript import figstyle

    source = PROJ_ROOT / "manuscript" / "extended" / "source_data" / "FigE4.xlsx"
    all_obs, all_stats, filt_obs, filt_stats, stop_obs, stop_stats = _load_source_data(source)
    all_obs, all_stats, filt_obs, filt_stats, stop_obs, stop_stats = _long_exon_nine_lengths(
        all_obs, all_stats, filt_obs, filt_stats, stop_obs, stop_stats)
    i_obs, i_stats, n_genes = _start_prox_96()
    filt_obs = pd.concat([filt_obs.loc[filt_obs["dataset"].ne(START_PROX)], i_obs], ignore_index=True)
    filt_stats = pd.concat([filt_stats.loc[filt_stats["dataset"].ne(START_PROX)], i_stats], ignore_index=True)

    for row, (letters, observations, statistics, row_label) in enumerate((
        ("abcde", all_obs, all_stats, "All variants"),
        ("fghij", filt_obs, filt_stats, "≥10 output reads"),
    )):
        for column, (panel, (library, title)) in enumerate(zip(letters, LIBRARIES.items())):
            ylabel = f"{row_label}\nRNA level, replicate j" if column == 0 else "RNA level, replicate j"
            if panel == "i":
                title = f"Start-proximal, {n_genes} genes"
            fig = _replicate_panel(panel, observations, statistics, library, ylabel,
                                   title if row == 0 or panel == "i" else None)
            data = observations.loc[observations["dataset"].eq(library)]
            stats = statistics.loc[statistics["dataset"].eq(library)]
            counts = data.groupby("pair_label").size().rename("n").reset_index()
            figstyle.attach_data(fig, {
                f"{panel} {title}"[:31]: data[["pair_label", "replicate_x", "replicate_y"]].rename(
                    columns={"replicate_x": "RNA level, replicate i", "replicate_y": "RNA level, replicate j"}),
                f"{panel} Spearman": stats[["pair_label", "spearman_rho"]].merge(counts, on="pair_label"),
            })
            figstyle.save(fig, FINAL_FIGURE, panel)

    for panel, library in zip("klm", stop_codon_levels.PANEL_SPECS):
        name = library[0]
        title = LIBRARIES[name]
        fig = _stop_panel(panel, stop_obs, stop_stats, name, "RNA level" if panel == "k" else "", title)
        data = stop_obs.loc[stop_obs["panel"].eq(name), ["stop_type", "RNA_level"]]
        tests = stop_stats.loc[stop_stats["panel"].eq(name), ["test_stop", "fold_change", "pvalue"]]
        panel_data = stop_obs.loc[stop_obs["panel"].eq(name)]
        tests = tests.assign(U=[_mann_whitney_u(panel_data, stop) for stop in tests["test_stop"]])
        tests = tests.rename(columns={"test_stop": "PTC vs UGG", "fold_change": "fold change",
                                      "U": "Mann-Whitney U", "pvalue": "P (two-sided Mann-Whitney U)"})
        figstyle.attach_data(fig, {f"{panel} {title}": data, f"{panel} tests": tests})
        figstyle.save(fig, FINAL_FIGURE, panel)

    figstyle.save(_key_panel("key", [
        Line2D([], [], marker="o", markersize=3, linestyle="none", markeredgewidth=0,
               color=PAIR_COLORS[i], label=label)
        for i, label in enumerate(("Replicates 1 vs 2", "1 vs 3", "2 vs 3"))
    ] + [Line2D([], [], color="black", linestyle=(0, (3, 2)), linewidth=0.5, label="Identity")],
        ncol=4), FINAL_FIGURE, "key")
