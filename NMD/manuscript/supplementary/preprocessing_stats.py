"""
Combined preprocessing statistics for all PTC datasets.

This script generates a combined figure showing preprocessing steps for
somatic_TCGA, germline_TCGA, and GTEx datasets with variant counts and
NMD efficiency changes across preprocessing steps.
"""

from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from loguru import logger

from NMD.config import (
    TABLES_DIR,
    CONTRASTING_2_COLOURS
)
from NMD.manuscript.output import get_paths


# ============================================================================
# CONFIGURATION - Define all paths and parameters here
# ============================================================================

# Paths
SOMATIC_STATS_FILE = TABLES_DIR / "data" / "PTC" / "somatic_TCGA_preprocessing_stats.csv"
GERMLINE_STATS_FILE = TABLES_DIR / "data" / "PTC" / "germline_TCGA_preprocessing_stats.csv"
GTEX_STATS_FILE = TABLES_DIR / "data" / "PTC" / "GTEx_preprocessing_stats.csv"
COLLEAGUE_SOURCE_FILE = Path(
    "/g/strcombio/fsupek_home/gpalou/collabs/Marcell/"
    "FigS1_source_data/FigS1_source_data_ALL_COHORTS.txt"
)
SCRIPT_NAME = "preprocessing_stats"

# Plot aesthetics
COLOR_SNV = CONTRASTING_2_COLOURS[1]  # '#022778' - dark blue
COLOR_INDEL = CONTRASTING_2_COLOURS[0]  # '#ff9e9d' - light pink

FIGURE_SIZE = (20, 16)
DPI = 300
SOURCE_DATA_COLUMNS = ["step", "source", "n_total", "n_snvs", "n_indels"]
SOURCE_DATA_COLUMNS += ["evading_all_median", "triggering_all_median"]
SOURCE_DATA_COLUMNS += [
    f"{prefix}_{statistic}"
    for prefix in (
        "evading_snv",
        "evading_indel",
        "triggering_snv",
        "triggering_indel",
    )
    for statistic in ("mean", "ci_lower", "ci_upper")
]


# ============================================================================
# DATA PROCESSING
# ============================================================================

def _combine_preprocessing_phases(current, colleague):
    """Join upstream filtering summaries to the current preprocessing trace."""
    upstream = pd.DataFrame(
        {
            "step": colleague["Description"].str.replace(
                r"^\d+\)\s*", "", regex=True
            ),
            "source": "Upstream filtering",
            "n_total": colleague["Rows"],
            "evading_all_median": colleague["Median_Evad"],
            "triggering_all_median": colleague["Median_Trig"],
        }
    )
    downstream = current.copy()
    downstream.insert(1, "source", "Current preprocessing")
    downstream.insert(2, "n_total", downstream["n_snvs"] + downstream["n_indels"])

    if int(upstream.iloc[-1]["n_total"]) != int(downstream.iloc[0]["n_total"]):
        raise ValueError("Upstream and current preprocessing counts do not meet")
    for column in downstream.columns:
        if column not in upstream:
            upstream[column] = np.nan
    for column in upstream.columns:
        if column not in downstream:
            downstream[column] = np.nan
    combined = pd.concat(
        [upstream, downstream.iloc[1:]], ignore_index=True, sort=False
    )
    handoff = len(upstream) - 1
    for column in downstream.columns:
        value = downstream.iloc[0][column]
        if column not in {"step", "source", "n_total"} and pd.notna(value):
            combined.loc[handoff, column] = value
    return combined[SOURCE_DATA_COLUMNS]


def process_data():
    """Load and combine upstream and current preprocessing statistics."""
    
    logger.info("Starting data processing...")
    
    # Load datasets
    logger.info(f"Loading somatic TCGA stats from {SOMATIC_STATS_FILE}")
    somatic_stats = pd.read_csv(SOMATIC_STATS_FILE)
    somatic_stats['dataset'] = 'somatic_TCGA'
    logger.info(f"Loaded {len(somatic_stats)} preprocessing steps")
    
    logger.info(f"Loading germline TCGA stats from {GERMLINE_STATS_FILE}")
    germline_stats = pd.read_csv(GERMLINE_STATS_FILE)
    germline_stats['dataset'] = 'germline_TCGA'
    logger.info(f"Loaded {len(germline_stats)} preprocessing steps")
    
    logger.info(f"Loading GTEx stats from {GTEX_STATS_FILE}")
    gtex_stats = pd.read_csv(GTEX_STATS_FILE)
    gtex_stats['dataset'] = 'GTEx'
    logger.info(f"Loaded {len(gtex_stats)} preprocessing steps")
    
    colleague = pd.read_csv(COLLEAGUE_SOURCE_FILE, sep="\t", na_values="NA")
    cohort_names = {
        "somatic_TCGA": "somatic_TCGA",
        "germline_TCGA": "germline_TCGA",
        "GTEx": "germline_GTEx",
    }
    current = {
        "somatic_TCGA": somatic_stats,
        "germline_TCGA": germline_stats,
        "GTEx": gtex_stats,
    }
    return {
        dataset: _combine_preprocessing_phases(
            table,
            colleague.loc[colleague["Cohort"].eq(cohort_names[dataset])].copy(),
        )
        for dataset, table in current.items()
    }


def save_source_data(datasets_dict, source_path):
    """Save final-dataset preprocessing statistics in publication source-data form."""
    with pd.ExcelWriter(source_path, engine="openpyxl") as writer:
        for dataset, data in datasets_dict.items():
            data[SOURCE_DATA_COLUMNS].to_excel(writer, sheet_name=dataset, index=False)
    logger.info(f"Saved source data to {source_path}")


def load_source_data(source_path):
    """Load preprocessing statistics from the publication source-data workbook."""
    return pd.read_excel(source_path, sheet_name=None, engine="openpyxl")


# ============================================================================
# PLOTTING
# ============================================================================

def _step_labels(steps):
    """Return compact labels while retaining every recorded preprocessing action."""
    replacements = {
        "Missing Values Imputed and Rule Labels Added": "Missing values +\nrule labels",
        "Cancer Genes Excluded": "Cancer genes\nexcluded",
        "Purity/Ploidy Joined+Filtered": "Purity/ploidy\njoined",
        "Mappability Filtered": "Mappability\nfiltered",
        "Expression/CV Filtered (lenient)": "Expression/CV\nlenient",
        "Expression/CV Filtered (strict val chrs)": "Expression/CV\nstrict holdout",
        "Splice Site Filtered": "Splice-site\nfiltered",
        "Removed Somatic Overlaps": "Somatic overlaps\nremoved",
        "UTR Sequences and Stop Codons Added": "UTR/stop codons\nannotated",
        "Transcript Length Filtered": "Transcript length\nfiltered",
        "Regression Corrected": "Regression\ncorrected",
        "Threshold Filtered 4.0": "Threshold\nfiltered",
        "FS Corrected": "Frameshifts\ncorrected",
        "Original Dataset": "Original\ndataset",
        "SNV/Indel burden ratios": "SNV/indel\nburden ratios",
        "TSL-MANE score <= 3": "TSL-MANE\nscore <= 3",
        "NMD Mixed Class (UTR structure)": "Mixed class\n(UTR structure)",
        "Best Transcript per PTC (TSL-MANE score = 1)": "Best transcript\nper PTC",
        "NMD Mixed Class (c./n.c SNV)": "Mixed class\n(c./n.c. SNV)",
        "MNV Rescue": "MNV rescue",
        "No downstream PTC (Indels)": "No downstream\nPTC (indels)",
        "Truncating Germline Overlap": "Truncating germline\noverlap",
        "Coeff. of Variation > 0.5": "Coefficient of\nvariation > 0.5",
        "Single Exon Genes": "Single-exon\ngenes",
        "Heterozygous Variants": "Heterozygous\nvariants",
        "Low Expression (<5 TPM)": "Low expression\n(<5 TPM)",
        "Low VAF (< 0.2)": "Low VAF\n(<0.2)",
        "Somatic CNA Overlap": "Somatic CNA\noverlap",
        "Final ASE Set (Remove NAs in NMDeff)": "Final ASE set",
    }
    return [replacements.get(step, step) for step in steps]


def plot_combined_preprocessing_steps(datasets_dict):
    """Overlay retained counts and NMD efficiency with a pipeline-axis break."""
    dataset_order = ["somatic_TCGA", "germline_TCGA", "GTEx"]
    datasets = [(name, datasets_dict[name]) for name in dataset_order]
    dataset_titles = {
        "somatic_TCGA": "Somatic TCGA",
        "germline_TCGA": "Germline TCGA",
        "GTEx": "GTEx",
    }
    figure = plt.figure(figsize=FIGURE_SIZE)
    outer_grid = figure.add_gridspec(len(datasets), 1, hspace=0.8)
    figure.subplots_adjust(left=0.07, right=0.93, top=0.96, bottom=0.08)
    trajectory_colors = {"evading": COLOR_INDEL, "triggering": COLOR_SNV}
    for row, (dataset_name, data) in enumerate(datasets):
        handoff = data.index[data["source"].eq("Upstream filtering")][-1]
        upstream = data.iloc[: handoff + 1].copy()
        downstream = data.iloc[handoff:].copy()
        panel_grid = outer_grid[row].subgridspec(
            1,
            2,
            width_ratios=(len(upstream), len(downstream)),
            wspace=0.08,
        )
        count_axes = [
            figure.add_subplot(panel_grid[0, 0]),
            figure.add_subplot(panel_grid[0, 1]),
        ]
        efficiency_axes = [axis.twinx() for axis in count_axes]

        for phase, count_axis, efficiency_axis, phase_data in zip(
            ("Upstream filtering", "Final dataset preprocessing"),
            count_axes,
            efficiency_axes,
            (upstream, downstream),
        ):
            positions = np.arange(len(phase_data))
            unsplit = phase_data["n_snvs"].isna()
            count_axis.bar(
                positions[unsplit],
                phase_data.loc[unsplit, "n_total"],
                color=COLOR_SNV,
                alpha=0.45,
            )
            count_axis.bar(
                positions[~unsplit],
                phase_data.loc[~unsplit, "n_snvs"],
                color=COLOR_SNV,
                alpha=0.8,
            )
            count_axis.bar(
                positions[~unsplit],
                phase_data.loc[~unsplit, "n_indels"],
                bottom=phase_data.loc[~unsplit, "n_snvs"],
                color=COLOR_INDEL,
                alpha=0.8,
            )
            for classification in ("evading", "triggering"):
                color = trajectory_colors[classification]
                if phase == "Upstream filtering":
                    efficiency_axis.plot(
                        positions,
                        phase_data[f"{classification}_all_median"],
                        color=color,
                        marker="D",
                        markersize=4,
                        linewidth=1.8,
                    )
                else:
                    for variant_type, marker_face in (
                        ("snv", color),
                        ("indel", "white"),
                    ):
                        prefix = f"{classification}_{variant_type}"
                        efficiency_axis.plot(
                            positions,
                            phase_data[f"{prefix}_mean"],
                            color=color,
                            marker="o",
                            markerfacecolor=marker_face,
                            markeredgecolor=color,
                            markersize=5,
                            linewidth=1.8,
                        )
                        efficiency_axis.fill_between(
                            positions,
                            phase_data[f"{prefix}_ci_lower"],
                            phase_data[f"{prefix}_ci_upper"],
                            color=color,
                            alpha=0.12,
                        )
            efficiency_axis.axhline(
                0, color="black", linestyle="--", linewidth=0.8
            )
            count_axis.set_xticks(positions)
            count_axis.set_xticklabels(
                _step_labels(phase_data["step"]),
                rotation=48,
                ha="right",
                fontsize=7,
            )
            count_axis.set_title(phase, fontsize=10, pad=5)
            count_axis.grid(axis="y", alpha=0.3)
            count_axis.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
            count_axis.margins(x=0.015)

        count_axes[0].set_ylabel("Variants retained")
        efficiency_axes[1].set_ylabel("NMD efficiency")
        efficiency_limits = [axis.get_ylim() for axis in efficiency_axes]
        shared_limits = (
            min(limits[0] for limits in efficiency_limits),
            max(limits[1] for limits in efficiency_limits),
        )
        for efficiency_axis in efficiency_axes:
            efficiency_axis.set_ylim(shared_limits)
        efficiency_axes[0].tick_params(right=False, labelright=False)
        efficiency_axes[0].spines["right"].set_visible(False)
        count_axes[1].tick_params(axis="y", labelsize=8, pad=2)

        diagonal_size = 0.012
        for y_position in (0, 1):
            count_axes[0].plot(
                (1 - diagonal_size, 1 + diagonal_size),
                (y_position - diagonal_size, y_position + diagonal_size),
                transform=count_axes[0].transAxes,
                color="black",
                clip_on=False,
            )
            count_axes[1].plot(
                (-diagonal_size, diagonal_size),
                (y_position - diagonal_size, y_position + diagonal_size),
                transform=count_axes[1].transAxes,
                color="black",
                clip_on=False,
            )
        figure.text(
            count_axes[0].get_position().x0,
            count_axes[0].get_position().y1 + 0.025,
            f"{chr(ord('a') + row)}  {dataset_titles[dataset_name]} variant retention and NMD efficiency during preprocessing",
            ha="left",
            va="bottom",
            fontweight="bold",
            fontsize=12,
        )

        legend_handles = [
            Line2D([], [], color=COLOR_INDEL, marker="o", label="NMD-evading"),
            Line2D([], [], color=COLOR_SNV, marker="o", label="NMD-triggering"),
            Line2D([], [], color="0.3", marker="D", linestyle="none", label="All variants, median"),
            Line2D([], [], color="0.3", marker="o", markerfacecolor="0.3", linestyle="none", label="SNVs, mean"),
            Line2D([], [], color="0.3", marker="o", markerfacecolor="white", linestyle="none", label="Indels, mean"),
        ]
        efficiency_axes[1].legend(
            handles=legend_handles,
            loc="upper right",
            frameon=True,
            fontsize=8,
            ncol=2,
        )

    return figure


def plot_from_tables(datasets_dict, paths):
    """Generate plots from processed data."""
    logger.info("Generating plots...")
    
    fig = plot_combined_preprocessing_steps(datasets_dict)
    
    # Save figure
    fig.savefig(paths.figure_png, dpi=DPI, bbox_inches='tight')
    fig.savefig(paths.figure_pdf, bbox_inches='tight')
    logger.info(f"Saved figure to {paths.figure_png}")
    logger.info(f"Saved PDF to {paths.figure_pdf}")
    
    plt.close(fig)


# ============================================================================
# MAIN FUNCTION
# ============================================================================

def main(figure_label=None, figure_number=None, regenerate=False):
    """Generate Extended Data Fig. 1 from final-dataset preprocessing statistics."""
    logger.info("=" * 80)
    logger.info("Preprocessing Statistics Analysis")
    logger.info("=" * 80)
    
    paths = get_paths(
        SCRIPT_NAME,
        figure_label=figure_label,
        figure_number=figure_number,
        source_data_ext=".xlsx",
    )
    if not regenerate and paths.source_data.exists():
        datasets_dict = load_source_data(paths.source_data)
    else:
        required_files = [
            SOMATIC_STATS_FILE,
            GERMLINE_STATS_FILE,
            GTEX_STATS_FILE,
            COLLEAGUE_SOURCE_FILE,
        ]
        missing_files = [path for path in required_files if not path.exists()]
        if missing_files:
            raise FileNotFoundError(f"Missing preprocessing statistics: {missing_files}")
        datasets_dict = process_data()
        save_source_data(datasets_dict, paths.source_data)
    plot_from_tables(datasets_dict, paths)
    
    logger.success("Preprocessing statistics analysis complete!")


if __name__ == "__main__":
    main()
