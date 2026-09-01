"""
NMDeff distributions across datasets.

This script generates distribution plots showing NMDeff (normalized NMD efficiency)
across three datasets (somatic_TCGA, germline_TCGA, GTEx) with multiple visualizations:
1. Overall distribution with NMD-triggering vs evading groups
2. Boxplots by NMD rule groups
3. Gene-level mean distributions
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from loguru import logger

from NMD.config import (
    INTERIM_DATA_DIR,
    CONTRASTING_2_COLOURS
)
from NMD.manuscript.output import get_paths


# ============================================================================
# CONFIGURATION - Define all paths and parameters here
# ============================================================================

# Paths
SOMATIC_TCGA_FILE = INTERIM_DATA_DIR / "PTC" / "somatic_TCGA.csv"
GERMLINE_TCGA_FILE = INTERIM_DATA_DIR / "PTC" / "germline_TCGA.csv"
GTEX_FILE = INTERIM_DATA_DIR / "PTC" / "GTEx.csv"
SCRIPT_NAME = "NMDeff_distributions"

# Analysis parameters
VALUE_COL = "NMDeff_Norm"  # Column to analyze

# Plot aesthetics
COLOR_TRIGGERING = CONTRASTING_2_COLOURS[1]  # '#022778' - dark blue
COLOR_EVADING = CONTRASTING_2_COLOURS[0]     # '#ff9e9d' - light pink
COLOR_HISTOGRAM = '#555555'                   # Gray for histogram background
EVADING_GRADIENT = ['#ff9e9d', '#ffb3b3', '#ffc8c8', '#ffdddd']  # Light to lighter pink

FIGURE_SIZE = (16, 12)
DPI = 300


# ============================================================================
# DATA PROCESSING
# ============================================================================

def process_data():
    """Load and combine datasets. Returns DataFrame for plotting."""
    
    logger.info("Starting data processing...")
    
    # Load datasets
    logger.info(f"Loading somatic TCGA from {SOMATIC_TCGA_FILE}")
    somatic_TCGA = pd.read_csv(SOMATIC_TCGA_FILE)
    logger.info(f"Loaded {len(somatic_TCGA)} somatic PTCs")
    
    logger.info(f"Loading germline TCGA from {GERMLINE_TCGA_FILE}")
    germline_TCGA = pd.read_csv(GERMLINE_TCGA_FILE)
    logger.info(f"Loaded {len(germline_TCGA)} germline TCGA PTCs")
    
    logger.info(f"Loading GTEx from {GTEX_FILE}")
    GTEx = pd.read_csv(GTEX_FILE)
    logger.info(f"Loaded {len(GTEx)} GTEx PTCs")
    
    # Add dataset labels
    somatic_TCGA["dataset"] = "somatic_TCGA"
    germline_TCGA["dataset"] = "germline_TCGA"
    GTEx["dataset"] = "GTEx"
    
    somatic_TCGA["germline_vs_somatic"] = "somatic"
    germline_TCGA["germline_vs_somatic"] = "germline"
    GTEx["germline_vs_somatic"] = "germline"
    
    # Combine datasets
    df = pd.concat([somatic_TCGA, germline_TCGA, GTEx], ignore_index=True)
    logger.info(f"Combined dataset: {len(df)} total PTCs")
    
    return df


def save_source_data(df, source_path):
    """Save the final processed NMD-efficiency values used in FigS3."""
    columns = [
        "dataset", "NMDeff", "NMDeff_Norm", "Last_Exon", "Penultimate_Exon",
        "Start_Prox", "Long_Exon",
    ]
    with pd.ExcelWriter(source_path, engine="openpyxl") as writer:
        for dataset, data in df.groupby("dataset", sort=False):
            data.loc[:, columns].to_excel(writer, sheet_name=dataset, index=False)
    logger.info(f"Saved source data to {source_path}")


def load_source_data(source_path):
    """Load the FigS3 source-data workbook."""
    return pd.concat(
        pd.read_excel(source_path, sheet_name=None, engine="openpyxl").values(),
        ignore_index=True,
    )


# ============================================================================
# PLOTTING
# ============================================================================

def plot_nmd_analysis(df, col, container=None, panel_label=None, panel_labels=None):
    """
    Create comprehensive NMD analysis plots for different datasets.
    
    Args:
        df: DataFrame containing NMD data with 'dataset' column
        col: Column name to analyze (e.g., 'NMDeff_Norm')
    """
    # Define the datasets
    datasets = sorted(df['dataset'].unique(), reverse=True)  # Reverse for desired order
    
    # Calculate global x-axis limits for normalized column
    col_data = df[col].dropna()
    x_min, x_max = col_data.min(), col_data.max()
    x_margin = (x_max - x_min) * 0.05
    x_limits_norm = (x_min - x_margin, x_max + x_margin)
    
    # Calculate global x-axis limits for non-normalized NMDeff
    nmdeff_data = df['NMDeff'].dropna()
    nmdeff_min, nmdeff_max = nmdeff_data.min(), nmdeff_data.max()
    nmdeff_margin = (nmdeff_max - nmdeff_min) * 0.05
    x_limits_nmdeff = (nmdeff_min - nmdeff_margin, nmdeff_max + nmdeff_margin)
    
    # Calculate global y-axis limits for boxplots
    all_boxplot_data = []
    for dataset in datasets:
        dataset_df = df[df['dataset'] == dataset]
        all_boxplot_data.extend(dataset_df[col].dropna().values)
    
    if all_boxplot_data:
        y_min, y_max = min(all_boxplot_data), max(all_boxplot_data)
        y_margin = (y_max - y_min) * 0.05
        y_limits = (y_min - y_margin, y_max + y_margin)
    else:
        y_limits = None
    
    # Create figure
    owns_figure = container is None
    fig = plt.figure(figsize=FIGURE_SIZE) if owns_figure else container
    axes = fig.subplots(len(datasets), 3)
    labels = iter(panel_labels) if panel_labels is not None else None
    
    # Ensure axes is 2D even with single dataset
    if len(datasets) == 1:
        axes = axes.reshape(1, -1)
    
    # Plot for each dataset
    for i, dataset in enumerate(datasets):
        dataset_df = df[df['dataset'] == dataset]
        
        # Define NMD groups
        evading_mask = dataset_df["Last_Exon"] == 1
        triggering_mask = (
            (dataset_df["Last_Exon"] == 0) & 
            (dataset_df["Penultimate_Exon"] == 0) & 
            (dataset_df["Start_Prox"] == 0) & 
            (dataset_df["Long_Exon"] == 0)
        )
        
        evading_group = dataset_df[evading_mask]
        triggering_group = dataset_df[triggering_mask]
        
        # ====================================================================
        # Column 0: NMDeff (non-normalized) distribution with KDE
        # ====================================================================
        ax_nmdeff = axes[i, 0]
        
        # Histogram for all data
        ax_nmdeff.hist(
            dataset_df['NMDeff'].dropna(), 
            bins=30, 
            alpha=0.3,
            color=COLOR_HISTOGRAM, 
            density=True, 
            label='All variants'
        )
        
        # KDE for triggering group
        if len(triggering_group) > 0:
            sns.kdeplot(
                data=triggering_group, 
                x='NMDeff', 
                ax=ax_nmdeff,
                label='NMD-triggering (no evading rule)',
                color=COLOR_TRIGGERING,
                bw_adjust=0.5, 
                linewidth=3
            )
            triggering_mean = triggering_group['NMDeff'].mean()
            ax_nmdeff.axvline(
                x=triggering_mean, 
                color=COLOR_TRIGGERING,
                linestyle='--', 
                alpha=0.8, 
                linewidth=2
            )
        
        # KDE for evading group
        if len(evading_group) > 0:
            sns.kdeplot(
                data=evading_group, 
                x='NMDeff', 
                ax=ax_nmdeff,
                label='Last Exon (NMD-evading)', 
                color=COLOR_EVADING,
                bw_adjust=0.5, 
                linewidth=3
            )
            evading_mean = evading_group['NMDeff'].mean()
            ax_nmdeff.axvline(
                x=evading_mean, 
                color=COLOR_EVADING,
                linestyle='--', 
                alpha=0.8, 
                linewidth=2
            )
        
        dataset_title = dataset.replace('_', ' ')
        raw_title = f"{dataset_title}: raw efficiency"
        if labels is not None:
            raw_title = f"{next(labels)}  {raw_title}"
        elif panel_label is not None and i == 0:
            raw_title = f"{panel_label}  {raw_title}"
        ax_nmdeff.set_title(raw_title, loc="left", fontweight="bold")
        ax_nmdeff.set_xlabel('Raw NMD efficiency')
        ax_nmdeff.set_ylabel('Density')
        ax_nmdeff.grid(True, alpha=0.3)
        ax_nmdeff.set_xlim(x_limits_nmdeff)
        ax_nmdeff.tick_params(labelsize=9)
        
        # ====================================================================
        # Column 1: NMDeff_Norm distribution with KDE
        # ====================================================================
        ax_dist = axes[i, 1]
        
        # Histogram for all data
        ax_dist.hist(
            dataset_df[col].dropna(), 
            bins=30, 
            alpha=0.3,
            color=COLOR_HISTOGRAM, 
            density=True, 
            label='All variants'
        )
        
        # KDE for triggering group
        if len(triggering_group) > 0:
            sns.kdeplot(
                data=triggering_group, 
                x=col, 
                ax=ax_dist,
                label='NMD-triggering (no evading rule)',
                color=COLOR_TRIGGERING,
                bw_adjust=0.5, 
                linewidth=3
            )
            triggering_mean = triggering_group[col].mean()
            ax_dist.axvline(
                x=triggering_mean, 
                color=COLOR_TRIGGERING,
                linestyle='--', 
                alpha=0.8, 
                linewidth=2
            )
        
        # KDE for evading group
        if len(evading_group) > 0:
            sns.kdeplot(
                data=evading_group, 
                x=col, 
                ax=ax_dist,
                label='Last Exon (NMD-evading)', 
                color=COLOR_EVADING,
                bw_adjust=0.5, 
                linewidth=3
            )
            evading_mean = evading_group[col].mean()
            ax_dist.axvline(
                x=evading_mean, 
                color=COLOR_EVADING,
                linestyle='--', 
                alpha=0.8, 
                linewidth=2
            )
        
        normalized_title = f"{dataset_title}: normalized efficiency"
        if labels is not None:
            normalized_title = f"{next(labels)}  {normalized_title}"
        ax_dist.set_title(normalized_title, loc="left", fontweight="bold")
        ax_dist.set_xlabel('Normalized NMD efficiency')
        ax_dist.set_ylabel('Density')
        ax_dist.grid(True, alpha=0.3)
        ax_dist.set_xlim(x_limits_norm)
        ax_dist.tick_params(labelsize=9)
        
        # ====================================================================
        # Column 2: Boxplot by NMD rule groups
        # ====================================================================
        ax_box = axes[i, 2]
        
        # Define all rule groups
        last_exon = dataset_df[dataset_df["Last_Exon"] == 1]
        penultimate_exon = dataset_df[
            (dataset_df["Last_Exon"] == 0) & 
            (dataset_df["Penultimate_Exon"] == 1)
        ]
        start_prox = dataset_df[
            (dataset_df["Last_Exon"] == 0) & 
            (dataset_df["Penultimate_Exon"] == 0) & 
            (dataset_df["Start_Prox"] == 1)
        ]
        long_exon = dataset_df[
            (dataset_df["Last_Exon"] == 0) & 
            (dataset_df["Penultimate_Exon"] == 0) & 
            (dataset_df["Start_Prox"] == 0) & 
            (dataset_df["Long_Exon"] == 1)
        ]
        nmd_triggering = dataset_df[
            (dataset_df["Last_Exon"] == 0) & 
            (dataset_df["Penultimate_Exon"] == 0) & 
            (dataset_df["Start_Prox"] == 0) & 
            (dataset_df["Long_Exon"] == 0)
        ]
        
        groups_data = [
            last_exon[col].dropna(),
            penultimate_exon[col].dropna(),
            start_prox[col].dropna(),
            long_exon[col].dropna(),
            nmd_triggering[col].dropna()
        ]
        
        group_labels = [
            'Last Exon',
            'Penultimate\nExon',
            'Start\nProximal',
            'Long Exon',
            'NMD\nTriggering'
        ]
        colors = EVADING_GRADIENT + [COLOR_TRIGGERING]
        
        bp = ax_box.boxplot(
            groups_data, 
            labels=group_labels, 
            patch_artist=True
        )
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        rules_title = f"{dataset_title}: positional-rule groups"
        if labels is not None:
            rules_title = f"{next(labels)}  {rules_title}"
        ax_box.set_title(rules_title, loc="left", fontweight="bold")
        ax_box.set_ylabel('Normalized NMD efficiency')
        ax_box.tick_params(axis='x', rotation=30, labelsize=8)
        ax_box.tick_params(axis='y', labelsize=9)
        ax_box.grid(True, alpha=0.3)
        
        if y_limits:
            ax_box.set_ylim(y_limits)
        
    legend_handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        legend_handles,
        legend_labels,
        loc='upper center',
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 1.01),
    )
    if owns_figure:
        fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2.0, w_pad=2.0)
    else:
        fig.subplots_adjust(left=0.06, right=0.98, bottom=0.03, top=0.94, hspace=0.38, wspace=0.24)
    return fig


def plot_from_table(df, paths):
    """Generate plots from processed data."""
    logger.info("Generating plots...")
    
    fig = plot_nmd_analysis(df, VALUE_COL)
    
    # Save figure
    fig.savefig(paths.figure_png, dpi=DPI)
    fig.savefig(paths.figure_pdf)
    logger.info(f"Saved figure to {paths.figure_png}")
    logger.info(f"Saved PDF to {paths.figure_pdf}")
    
    plt.close(fig)


# ============================================================================
# MAIN FUNCTION
# ============================================================================

def main(figure_label=None, figure_number=None, regenerate=False):
    """Generate FigS3 from the final no-TPM PTC datasets."""
    logger.info("=" * 80)
    logger.info("NMDeff Distributions Analysis")
    logger.info("=" * 80)
    
    paths = get_paths(
        SCRIPT_NAME,
        figure_label=figure_label,
        figure_number=figure_number,
        source_data_ext=".xlsx",
    )
    if not regenerate and paths.source_data.exists():
        df = load_source_data(paths.source_data)
    else:
        df = process_data()
        save_source_data(df, paths.source_data)
    plot_from_table(df, paths)
    
    logger.success("NMDeff distributions analysis complete!")


if __name__ == "__main__":
    main()
