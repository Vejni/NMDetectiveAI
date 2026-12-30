"""Compare raw RNA levels of UGG controls and PTCs across DMS experiments."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from NMD.config import RAW_DATA_DIR
from NMD.manuscript.output import get_paths


SCRIPT_NAME = "DMS_stop_codon_levels"
STOP_ORDER = ("UGG", "UAA", "UAG", "UGA")
STOP_COLORS = {"UGG": "#555555", "UAA": "#2ca25f", "UAG": "#333333", "UGA": "#63a9f2"}
DPI = 300
PANEL_SPECS = (
    ("ATP7A penultimate exon", "ATP7A_50nts.csv", "fitness", None),
    ("BRCA1 penultimate exon", "brca1_50nts_sublib3.csv", "fitness", "sublib"),
    ("Long exon DMS\n(BRCA1)", "tmp_LER.csv", "total_fitness", None),
)


# Libraries dropped from the experiment: in tmp_LER.csv sublib 6 is the 2,000-nt exon (0 = 125 nt)
EXCLUDE = {"tmp_LER.csv": ("sublib", 6)}


def _format_pvalue(pvalue):
    """Format a p-value to two significant figures as in the R analysis."""
    return f"{pvalue:.2g}"


def process_data():
    """Load R-converted DMS tables and calculate UGG-versus-PTC statistics."""
    observations = []
    statistics = []
    for panel, filename, fitness_column, filter_column in PANEL_SPECS:
        data = pd.read_csv(RAW_DATA_DIR / "DMS" / filename)
        if filename in EXCLUDE:
            column, value = EXCLUDE[filename]
            data = data.loc[data[column].ne(value)]
        data = data.loc[data["stop_type"].ne("0")].dropna(
            subset=["stop_type", fitness_column]
        ).copy()
        if filter_column is not None:
            data = data.loc[data[filter_column].eq(3)].copy()
        data = data.loc[data["stop_type"].isin(STOP_ORDER)].copy()
        data["panel"] = panel
        data["RNA_level"] = data[fitness_column]
        observations.append(data[["panel", "stop_type", "RNA_level"]])

        controls = data.loc[data["stop_type"].eq("UGG"), fitness_column]
        for stop_type in STOP_ORDER[1:]:
            tested = data.loc[data["stop_type"].eq(stop_type), fitness_column]
            test = mannwhitneyu(controls, tested, alternative="two-sided", method="asymptotic")
            statistics.append(
                {
                    "panel": panel,
                    "control": "UGG",
                    "test_stop": stop_type,
                    "n_control": len(controls),
                    "n_test": len(tested),
                    "fold_change": np.exp(tested.mean() - controls.mean()),
                    "pvalue": test.pvalue,
                }
            )
    return pd.concat(observations, ignore_index=True), pd.DataFrame(statistics)


def save_source_data(observations, statistics, source_path):
    """Save plotted RNA levels and UGG-versus-PTC test results for FigS5c."""
    with pd.ExcelWriter(source_path, engine="openpyxl") as writer:
        observations.to_excel(writer, sheet_name="RNA_levels", index=False)
        statistics.to_excel(writer, sheet_name="UGG_vs_PTC_tests", index=False)


def load_source_data(source_path):
    """Load FigS5c observations and statistical annotations."""
    observations = pd.read_excel(source_path, sheet_name="RNA_levels")
    statistics = pd.read_excel(source_path, sheet_name="UGG_vs_PTC_tests")
    return observations, statistics


def plot_on_axes(observations, statistics, axes, panel_labels=None):
    """Plot RNA levels by stop codon on three existing axes."""
    panels = [spec[0] for spec in PANEL_SPECS]
    for panel_index, (axis, panel) in enumerate(zip(axes, panels)):
        panel_data = observations.loc[observations["panel"].eq(panel)]
        values = [
            panel_data.loc[panel_data["stop_type"].eq(stop_type), "RNA_level"]
            for stop_type in STOP_ORDER
        ]
        boxplot = axis.boxplot(
            values,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "black", "linewidth": 1.2},
        )
        for box, stop_type in zip(boxplot["boxes"], STOP_ORDER):
            box.set_facecolor(STOP_COLORS[stop_type])
            box.set_alpha(0.85)

        panel_statistics = statistics.loc[statistics["panel"].eq(panel)]
        maximum = panel_data["RNA_level"].max()
        minimum = panel_data["RNA_level"].min()
        span = maximum - minimum if maximum > minimum else 1
        annotation_y = maximum + span * 0.08
        for position, result in enumerate(panel_statistics.itertuples(index=False), start=2):
            axis.text(
                position,
                annotation_y,
                f"FC={result.fold_change:.2f}\np={_format_pvalue(result.pvalue)}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        axis.set_xticks(range(1, len(STOP_ORDER) + 1))
        axis.set_xticklabels(STOP_ORDER)
        title = panel.replace("\n", " ")
        if panel_labels is not None:
            title = f"{panel_labels[panel_index]}  {title}"
        axis.set_title(title, fontsize=12, loc="left", fontweight="bold")
        axis.tick_params(labelsize=10)
        axis.set_ylim(minimum - span * 0.05, maximum + span * 0.25)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    axes[0].set_ylabel("RNA levels", fontsize=11)


def plot_from_table(observations, statistics):
    """Plot RNA levels by stop codon with fold-change and p-value annotations."""
    figure, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=False)
    plot_on_axes(observations, statistics, axes)
    figure.tight_layout()
    return figure


def main(figure_label=None, figure_number=None, regenerate=False):
    """Generate FigS5c through the manuscript figure API."""
    paths = get_paths(SCRIPT_NAME, figure_label, figure_number, ".xlsx")
    if paths.is_manuscript_mode and paths.source_data.exists() and not regenerate:
        observations, statistics = load_source_data(paths.source_data)
    else:
        observations, statistics = process_data()
        if paths.is_manuscript_mode:
            save_source_data(observations, statistics, paths.source_data)
    figure = plot_from_table(observations, statistics)
    figure.savefig(paths.figure_png, dpi=DPI, bbox_inches="tight")
    figure.savefig(paths.figure_pdf, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()