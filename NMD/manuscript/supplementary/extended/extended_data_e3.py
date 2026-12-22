"""Create Extended Data Fig. 3 from model-selection and indel analyses."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger

from NMD.config import MANUSCRIPT_SUPPLEMENTARY_FIGURES_DIR
from NMD.manuscript.output import get_paths
from NMD.manuscript.supplementary import hyperparameter_sweep, indel_sensitivity

SCRIPT_NAME = "extended_data_e3"
DPI = 300
FIGURE_SIZE = (15, 9)
LEGACY_SOURCE_DIR = MANUSCRIPT_SUPPLEMENTARY_FIGURES_DIR / "source_data" / "FigS4"


def _save_source_data(sweep, metrics, frame_metrics, artificial, source_path):
    """Save only values required to redraw Extended Data Fig. 3."""
    with pd.ExcelWriter(source_path, engine="openpyxl") as writer:
        sweep.to_excel(writer, sheet_name="hyperparameter_sweep", index=False)
        metrics[["subset", "spearman"]].to_excel(
            writer, sheet_name="indel_class_metrics", index=False
        )
        frame_metrics[["subset", "n", "spearman"]].to_excel(
            writer, sheet_name="frame_metrics", index=False
        )
        artificial[["construct", "prediction"]].to_excel(
            writer, sheet_name="artificial_indels", index=False
        )


def _load_source_data(source_path):
    """Load plotting data from the Extended Data Fig. 3 workbook."""
    sheets = pd.read_excel(source_path, sheet_name=None)
    return (
        sheets["hyperparameter_sweep"],
        sheets["indel_class_metrics"],
        sheets["frame_metrics"],
        sheets["artificial_indels"],
    )


def _load_legacy_source_data():
    """Load the former FigS4 panel files for the initial migration."""
    sweep = hyperparameter_sweep.load_source_data(LEGACY_SOURCE_DIR / "FigS4a.csv")
    metrics, frame_metrics, artificial = indel_sensitivity.load_source_data(
        LEGACY_SOURCE_DIR / "FigS4b.xlsx"
    )
    return sweep, metrics, frame_metrics, artificial


def _process_data():
    """Recompute all analyses represented in Extended Data Fig. 3."""
    sweep = hyperparameter_sweep.process_data()
    metrics, frame_metrics, artificial = indel_sensitivity.process_data()
    return sweep, metrics, frame_metrics, artificial


def plot_from_tables(sweep, metrics, frame_metrics, artificial):
    """Draw all four named panels on one aligned canvas."""
    figure = plt.figure(figsize=FIGURE_SIZE)
    grid = figure.add_gridspec(2, 3, height_ratios=(1.15, 1), hspace=0.38, wspace=0.3)
    sweep_axis = figure.add_subplot(grid[0, :])
    indel_axes = [figure.add_subplot(grid[1, column]) for column in range(3)]

    hyperparameter_sweep.plot_on_axis(
        sweep, sweep_axis, title="a  Hyperparameter search results"
    )
    indel_sensitivity.plot_on_axes(
        metrics, frame_metrics, artificial, indel_axes, panel_labels=("b", "c", "d")
    )
    figure.subplots_adjust(left=0.07, right=0.98, bottom=0.1, top=0.96)
    return figure


def main(figure_label=None, figure_number=None, regenerate=False):
    """Generate Extended Data Fig. 3 and its plotting-only source workbook."""
    paths = get_paths(SCRIPT_NAME, figure_label, figure_number, ".xlsx")
    if paths.source_data.exists() and not regenerate:
        data = _load_source_data(paths.source_data)
    elif not regenerate and all(
        path.exists()
        for path in (LEGACY_SOURCE_DIR / "FigS4a.csv", LEGACY_SOURCE_DIR / "FigS4b.xlsx")
    ):
        data = _load_legacy_source_data()
        _save_source_data(*data, paths.source_data)
    else:
        data = _process_data()
        _save_source_data(*data, paths.source_data)

    figure = plot_from_tables(*data)
    figure.savefig(paths.figure_png, dpi=DPI, bbox_inches="tight")
    figure.savefig(paths.figure_pdf, bbox_inches="tight")
    plt.close(figure)
    logger.success(f"Extended Data Fig. 3 saved to {paths.figure_png}")


if __name__ == "__main__":
    main()


# ============================================================================
# FINAL (JOURNAL) FORMAT, redrawn from the submitted Source Data
# ============================================================================

FINAL_FIGURE = "FigE3"
SELECTED_ID = hyperparameter_sweep.SELECTED_ID
# PTCs per subset in panel b (held-out somatic TCGA, chr1 and chr17), counted from the final
# dataset with indel_sensitivity.variant_class; the submitted sheet lacked them.
CLASS_N = {"overall": 774, "SNV": 368, "FS insertions": 119, "FS deletions": 287}
CLASS_LABELS = {"overall": "All", "SNV": "SNVs", "FS insertions": "Frameshift\ninsertions",
                "FS deletions": "Frameshift\ndeletions"}
FRAME_LABELS = {"+1 / -2": "+1 / −2", "-1 / +2": "−1 / +2"}


def _sweep_panel(sweep):
    from matplotlib.lines import Line2D
    from NMD.manuscript import figstyle

    fig, ax = figstyle.figure(FINAL_FIGURE, "a")
    selected = sweep["Index"].eq(SELECTED_ID)
    running = sweep["Best Val Loss"].cummin()
    ax.scatter(sweep.loc[~selected, "Index"], sweep.loc[~selected, "Best Val Loss"], s=9,
               color=hyperparameter_sweep.COLOR_OTHER, linewidths=0, zorder=2)
    ax.plot(sweep["Index"], running, color="0.25", linestyle=(0, (3, 2)), linewidth=0.8, zorder=1)
    ax.scatter(sweep.loc[selected, "Index"], sweep.loc[selected, "Best Val Loss"], s=16,
               color=hyperparameter_sweep.COLOR_SELECTED, linewidths=0, zorder=3)
    ax.set_xlim(0, len(sweep) + 1)
    ax.set_xticks([1, *range(5, len(sweep) + 1, 5)])
    ax.set_xlabel("Configuration (search order)")
    ax.set_ylabel("Best validation loss")
    ax.legend(handles=[
        Line2D([], [], marker="o", markersize=3, linestyle="none", markeredgewidth=0,
               color=hyperparameter_sweep.COLOR_OTHER, label="Other configurations"),
        Line2D([], [], color="0.25", linestyle=(0, (3, 2)), linewidth=0.8, label="Running minimum"),
        Line2D([], [], marker="o", markersize=4, linestyle="none", markeredgewidth=0,
               color=hyperparameter_sweep.COLOR_SELECTED,
               label=f"Final configuration ({SELECTED_ID})"),
    ], loc="upper right")
    running_sheet = sweep.rename(columns={"Index": "configuration", "Best Val Loss": "best validation loss"})
    running_sheet["running minimum"] = running.to_numpy()
    running_sheet["final configuration"] = selected.to_numpy()
    return figstyle.attach_data(fig, {"a": running_sheet})


def _bar_panel(panel, labels, values, counts):
    from NMD.manuscript import figstyle

    fig, ax = figstyle.figure(FINAL_FIGURE, panel)
    x = np.arange(len(values))
    ax.bar(x, values, width=0.65, color=figstyle.AI_COLOR, linewidth=0)
    for xi, value, n in zip(x, values, counts):
        ax.text(xi, value + 0.015, f"{value:.2f}\n(n = {n:,})", ha="center", va="bottom",
                fontsize=figstyle.SMALL_PT)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 0.9)
    ax.set_ylabel("Spearman ρ")
    return fig


def _artificial_panel(artificial):
    from NMD.manuscript import figstyle

    fig, ax = figstyle.figure(FINAL_FIGURE, "d")
    constructs = ["wild type", "3-bp insertion", "3-bp deletion"]
    series = [artificial.loc[artificial["construct"].eq(c), "prediction"] for c in constructs]
    ax.boxplot(series, widths=0.55, showfliers=False, patch_artist=True,
               boxprops={"facecolor": "#e0e0e0", "linewidth": 0.5},
               medianprops={"color": "black", "linewidth": 0.7},
               whiskerprops={"linewidth": 0.5}, capprops={"linewidth": 0.5})
    rng = np.random.default_rng(0)
    for i, values in enumerate(series, start=1):
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(values)), values, s=3,
                   color=figstyle.AI_COLOR, linewidths=0, zorder=3)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels([f"{c[0].upper()}{c[1:]}\n(n = {len(s)})" for c, s in zip(constructs, series)])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("NMDetective-AI prediction")
    return figstyle.attach_data(fig, {"d": artificial})


def main_final():
    """Extended Data Fig. 3 in journal format from the submitted Source Data workbook."""
    from NMD.config import PROJ_ROOT
    from NMD.manuscript import figstyle

    source = PROJ_ROOT / "manuscript" / "extended" / "source_data" / "FigE3.xlsx"
    sweep, metrics, frame_metrics, artificial = _load_source_data(source)
    figstyle.save(_sweep_panel(sweep), FINAL_FIGURE, "a")

    counts = [CLASS_N[s] for s in metrics["subset"]]
    fig = _bar_panel("b", [CLASS_LABELS[s] for s in metrics["subset"]], metrics["spearman"], counts)
    figstyle.attach_data(fig, {"b": metrics.assign(n=counts)[["subset", "n", "spearman"]]})
    figstyle.save(fig, FINAL_FIGURE, "b")

    fig = _bar_panel("c", [FRAME_LABELS[s] for s in frame_metrics["subset"]],
                     frame_metrics["spearman"], frame_metrics["n"])
    figstyle.attach_data(fig, {"c": frame_metrics})
    figstyle.save(fig, FINAL_FIGURE, "c")
    figstyle.save(_artificial_panel(artificial), FINAL_FIGURE, "d")
