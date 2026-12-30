"""Plot all pairwise DMS replicate comparisons before read-count filtering."""

from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from NMD.config import RAW_DATA_DIR
from NMD.manuscript.output import get_paths


SCRIPT_NAME = "DMS_interreplicate_correlations_all"
DMS_DIR = RAW_DATA_DIR / "DMS"
DPI = 300
PAIR_COLORS = ("#fb731d", "#4e79a7", "#59a14f")


DATASETS = (
    {
        "name": "ATP7A penultimate exon",
        "file": "ATP7A_50nts.csv",
        "fitness": ("fitness1_uncorr", "fitness2_uncorr"),
        "counts": ("count_e1_s1", "count_e2_s1"),
        "position": (0, 0),
    },
    {
        "name": "BRCA1 penultimate exon",
        "file": "brca1_50ntss.csv",
        "fitness": ("fitness1_uncorr", "fitness2_uncorr", "fitness3_uncorr"),
        "counts": ("count_e1_s1", "count_e2_s1", "count_e3_s1"),
        "position": (0, 1),
    },
    {
        "name": "BRCA1 start-proximal",
        "file": "BRCA1_SPR.csv",
        "fitness": ("fitness1_uncorr", "fitness2_uncorr", "fitness3_uncorr"),
        "counts": ("count_e1_s1", "count_e2_s1", "count_e3_s1"),
        "position": (0, 2),
    },
    {
        "name": "Start-proximal DMS\n(103 quality genes)",
        "file": "genes_139.csv",
        "fitness": ("fitness1_uncorr", "fitness2_uncorr", "fitness3_uncorr"),
        "counts": ("count_e1_s1", "count_e2_s1", "count_e3_s1"),
        "position": (0, 3),
        "quality_genes_only": True,
    },
    {
        "name": "Long exon DMS\n(BRCA1)",
        "file": "ONT_tbl.csv",
        "fitness": ("fitness_r1", "fitness_r2", "fitness_r3"),
        "counts": ("output1A", "output2A", "output3A"),
        "position": (0, 4),
        # The 2,000-nt library was dropped from the experiment (the nine analysed lengths, as in LE.csv)
        "exclude": {"exon_length": "2000bps"},
    },
)


def _load_dataset(config):
    """Load one DMS library and retain designated quality genes where applicable."""
    data = pd.read_csv(DMS_DIR / config["file"])
    if config.get("quality_genes_only"):
        data = data.loc[data["quality_genes"].eq("good")].copy()
    for column, value in config.get("exclude", {}).items():
        data = data.loc[data[column].ne(value)].copy()
    return data


def process_data(min_output_reads=None):
    """Collect replicate-pair values and correlations for six DMS libraries."""
    observations = []
    statistics = []
    for config in DATASETS:
        data = _load_dataset(config)
        for color_index, (first, second) in enumerate(
            combinations(range(len(config["fitness"])), 2)
        ):
            x_column = config["fitness"][first]
            y_column = config["fitness"][second]
            mask = data[[x_column, y_column]].notna().all(axis=1)
            if min_output_reads is not None:
                mask &= data[config["counts"][first]].ge(min_output_reads)
                mask &= data[config["counts"][second]].ge(min_output_reads)
            pair_data = data.loc[mask, [x_column, y_column]].rename(
                columns={x_column: "replicate_x", y_column: "replicate_y"}
            )
            rho, pvalue = spearmanr(
                pair_data["replicate_x"], pair_data["replicate_y"]
            )
            pair_label = f"R{first + 1} vs R{second + 1}"
            observations.append(
                pair_data.assign(
                    dataset=config["name"],
                    row=config["position"][0],
                    column=config["position"][1],
                    pair_label=pair_label,
                    pair_index=color_index,
                )
            )
            statistics.append(
                {
                    "dataset": config["name"],
                    "row": config["position"][0],
                    "column": config["position"][1],
                    "pair_label": pair_label,
                    "pair_index": color_index,
                    "n_points": len(pair_data),
                    "spearman_rho": rho,
                    "pvalue": pvalue,
                    "minimum_output_reads": min_output_reads,
                }
            )
    return pd.concat(observations, ignore_index=True), pd.DataFrame(statistics)


def save_source_data(observations, statistics, source_path):
    """Save pairwise observations and correlations used in a FigS5 panel."""
    with pd.ExcelWriter(source_path, engine="openpyxl") as writer:
        observations.to_excel(writer, sheet_name="replicate_pairs", index=False)
        statistics.to_excel(writer, sheet_name="correlations", index=False)


def load_source_data(source_path):
    """Load cached pairwise observations and correlations for a FigS5 panel."""
    observations = pd.read_excel(source_path, sheet_name="replicate_pairs")
    statistics = pd.read_excel(source_path, sheet_name="correlations")
    return observations, statistics


def plot_on_axes(observations, statistics, axes, panel_label=None, panel_labels=None):
    """Plot colored pairwise replicate comparisons on five existing axes."""
    for config in DATASETS:
        _, column = config["position"]
        axis = axes[column]
        panel_statistics = statistics.loc[statistics["dataset"].eq(config["name"])]
        panel_observations = observations.loc[
            observations["dataset"].eq(config["name"])
        ]
        lower = panel_observations[["replicate_x", "replicate_y"]].min().min()
        upper = panel_observations[["replicate_x", "replicate_y"]].max().max()
        margin = (upper - lower) * 0.04 if upper > lower else 1
        limits = (lower - margin, upper + margin)
        for result in panel_statistics.sort_values("pair_index").itertuples(index=False):
            pair_data = panel_observations.loc[
                panel_observations["pair_label"].eq(result.pair_label)
            ]
            axis.scatter(
                pair_data["replicate_x"],
                pair_data["replicate_y"],
                s=3,
                alpha=0.18,
                linewidths=0,
                color=PAIR_COLORS[result.pair_index],
                rasterized=True,
                label=f"{result.pair_label} ($\\rho$={result.spearman_rho:.3f})",
            )
        axis.plot(limits, limits, "--", color="black", linewidth=1)
        axis.set_xlim(limits)
        axis.set_ylim(limits)
        axis.set_aspect("equal", adjustable="box")
        title = config["name"]
        if panel_labels is not None:
            title = f"{panel_labels[column]}  {title}"
        elif panel_label is not None and column == 0:
            title = f"{panel_label}  {title}"
        axis.set_title(title, fontsize=12, pad=4, loc="left", fontweight="bold")
        axis.legend(loc="lower right", fontsize=9.5, frameon=True, handletextpad=0.2)
        axis.tick_params(labelsize=9)
        axis.grid(alpha=0.2, linestyle=":")
        axis.set_xlabel("RNA level", fontsize=11)
        if column == 0:
            axis.set_ylabel("RNA level", fontsize=11)
        else:
            axis.tick_params(axis="y", labelleft=False)


def plot_from_table(observations, statistics):
    """Plot colored pairwise replicate comparisons in a five-library row."""
    figure, axes = plt.subplots(1, 5, figsize=(17.5, 3.4), squeeze=False)
    plot_on_axes(observations, statistics, axes[0])
    figure.tight_layout()
    return figure


def generate_panel(figure_label, figure_number, regenerate, min_output_reads, script_name):
    """Generate an all-variants or read-filtered FigS5 interreplicate panel."""
    paths = get_paths(script_name, figure_label, figure_number, ".xlsx")
    if paths.is_manuscript_mode and paths.source_data.exists() and not regenerate:
        observations, statistics = load_source_data(paths.source_data)
    else:
        observations, statistics = process_data(min_output_reads)
        if paths.is_manuscript_mode:
            save_source_data(observations, statistics, paths.source_data)
    figure = plot_from_table(observations, statistics)
    figure.savefig(paths.figure_png, dpi=DPI, bbox_inches="tight")
    figure.savefig(paths.figure_pdf, bbox_inches="tight")
    plt.close(figure)


def main(figure_label=None, figure_number=None, regenerate=False):
    """Generate FigS5b using all non-missing DMS replicate measurements."""
    generate_panel(figure_label, figure_number, regenerate, None, SCRIPT_NAME)


if __name__ == "__main__":
    main()