"""
Combined preprocessing statistics for all PTC datasets.

This script generates a combined figure showing preprocessing steps for
somatic_TCGA, germline_TCGA, and GTEx datasets with variant counts and
NMD efficiency changes across preprocessing steps.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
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
SCRIPT_NAME = "preprocessing_stats"

# Plot aesthetics
COLOR_SNV = CONTRASTING_2_COLOURS[1]  # '#022778' - dark blue
COLOR_INDEL = CONTRASTING_2_COLOURS[0]  # '#ff9e9d' - light pink

FIGURE_SIZE = (18, 13)
DPI = 300
SOURCE_DATA_COLUMNS = [
    "step",
    "n_snvs",
    "n_indels",
    *[
        f"{prefix}_{statistic}"
        for prefix in (
            "last_exon_snv",
            "last_exon_indel",
            "triggering_snv",
            "triggering_indel",
        )
        for statistic in ("mean", "ci_lower", "ci_upper")
    ],
]


# ============================================================================
# DATA PROCESSING
# ============================================================================

def process_data():
    """Load and combine preprocessing statistics. Returns DataFrame for plotting."""
    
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
    
    return {
        'somatic_TCGA': somatic_stats,
        'germline_TCGA': germline_stats,
        'GTEx': gtex_stats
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
    }
    return [replacements.get(step, step) for step in steps]


def plot_combined_preprocessing_steps(datasets_dict):
    """Plot count and NMD-efficiency trajectories for each final PTC cohort."""
    dataset_order = ["somatic_TCGA", "germline_TCGA", "GTEx"]
    datasets = [(name, datasets_dict[name]) for name in dataset_order]
    dataset_titles = {
        "somatic_TCGA": "Somatic TCGA",
        "germline_TCGA": "Germline TCGA",
        "GTEx": "GTEx",
    }
    figure, axes = plt.subplots(len(datasets), 2, figsize=FIGURE_SIZE, squeeze=False)
    line_specs = [
        ("last_exon_snv", "Last-exon SNVs", COLOR_SNV, "o-"),
        ("last_exon_indel", "Last-exon indels", COLOR_INDEL, "o--"),
        ("triggering_snv", "NMD-triggering SNVs", "#2d8b4d", "s-"),
        ("triggering_indel", "NMD-triggering indels", "#8c564b", "s--"),
    ]
    for row, (dataset_name, data) in enumerate(datasets):
        count_axis, efficiency_axis = axes[row]
        positions = np.arange(len(data))
        labels = _step_labels(data["step"])
        count_axis.bar(positions, data["n_snvs"], color=COLOR_SNV, label="SNVs")
        if data["n_indels"].fillna(0).gt(0).any():
            count_axis.bar(
                positions,
                data["n_indels"],
                bottom=data["n_snvs"],
                color=COLOR_INDEL,
                label="Indels",
            )
        count_axis.set_title(
            f"{chr(ord('a') + row * 2)}  {dataset_titles[dataset_name]} variants retained during preprocessing",
            loc="left",
            fontweight="bold",
        )
        count_axis.set_ylabel("Variants")
        count_axis.grid(axis="y", alpha=0.3)
        count_axis.legend(loc="upper right", frameon=True)

        for prefix, label, color, style in line_specs:
            if data[f"{prefix}_mean"].notna().sum() == 0:
                continue
            efficiency_axis.plot(
                positions, data[f"{prefix}_mean"], style, color=color, label=label,
                linewidth=1.8, markersize=4,
            )
            efficiency_axis.fill_between(
                positions,
                data[f"{prefix}_ci_lower"],
                data[f"{prefix}_ci_upper"],
                color=color,
                alpha=0.12,
            )
        efficiency_axis.axhline(0, color="black", linestyle="--", linewidth=0.8)
        efficiency_axis.set_title(
            f"{chr(ord('b') + row * 2)}  Mean NMD efficiency during {dataset_titles[dataset_name]} preprocessing",
            loc="left",
            fontweight="bold",
        )
        efficiency_axis.set_ylabel("Mean NMD efficiency")
        efficiency_axis.grid(axis="y", alpha=0.3)
        efficiency_axis.legend(loc="upper right", frameon=True, fontsize=8)

        for axis in (count_axis, efficiency_axis):
            axis.set_xticks(positions)
            axis.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
            axis.margins(x=0.01)

    figure.tight_layout(h_pad=2.2, w_pad=2.5)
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
        required_files = [SOMATIC_STATS_FILE, GERMLINE_STATS_FILE, GTEX_STATS_FILE]
        missing_files = [path for path in required_files if not path.exists()]
        if missing_files:
            raise FileNotFoundError(f"Missing preprocessing statistics: {missing_files}")
        datasets_dict = process_data()
        save_source_data(datasets_dict, paths.source_data)
    plot_from_tables(datasets_dict, paths)
    
    logger.success("Preprocessing statistics analysis complete!")


if __name__ == "__main__":
    main()
