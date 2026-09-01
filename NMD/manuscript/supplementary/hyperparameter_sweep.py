"""
Hyperparameter sweep results visualization.

This script generates a line plot showing validation loss across different
hyperparameter configurations, highlighting the selected NMDetectiveAI model.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from loguru import logger

from NMD.config import (
    TABLES_DIR,
    FIGURES_DIR,
    CONTRASTING_2_COLOURS
)
from NMD.manuscript.output import get_paths


# ============================================================================
# CONFIGURATION - Define all paths and parameters here
# ============================================================================

# Paths
INPUT_TABLE = TABLES_DIR / "manuscript" / "supplementary" / "wandb_export_2026-08-13T16_25_01.790+02_00.csv"
OUTPUT_FIGURE = FIGURES_DIR / "manuscript" / "supplementary" / "hyperparameter_sweep.png"
OUTPUT_FIGURE_PDF = FIGURES_DIR / "manuscript" / "supplementary" / "hyperparameter_sweep.pdf"
SCRIPT_NAME = "hyperparameter_sweep"
PLOT_TITLE = "Hyperparameter search results"

# Plot parameters
SELECTED_ID = 11  # NMDetectiveAI configuration
COLOR_SELECTED = CONTRASTING_2_COLOURS[1]  # Dark blue
COLOR_OTHER = CONTRASTING_2_COLOURS[0]
FIGURE_SIZE = (10, 6)
DPI = 300


# ============================================================================
# DATA PROCESSING
# ============================================================================

def process_data():
    """Load and prepare sweep data for plotting."""
    
    logger.info("Starting data processing...")
    
    # Load sweep results
    logger.info(f"Loading sweep results from {INPUT_TABLE}")
    export = pd.read_csv(INPUT_TABLE)
    if "Best Val Loss" not in export.columns:
        raise ValueError("W&B export must contain a 'Best Val Loss' column")

    # W&B exports runs in sweep order but do not include the numeric
    # configuration index expected by the figure.
    df = pd.DataFrame({
        "Index": range(1, len(export) + 1),
        "Best Val Loss": export["Best Val Loss"].astype(float),
    })
    logger.info(f"Loaded {len(df)} hyperparameter configurations")
    
    return df


def save_source_data(df, source_path):
    """Save the sweep results used to generate FigS4."""
    df.to_csv(source_path, index=False)
    logger.info(f"Saved source data to {source_path}")


def load_source_data(source_path):
    """Load FigS4 source data."""
    return pd.read_csv(source_path)


# ============================================================================
# PLOTTING
# ============================================================================

def plot_on_axis(df, ax, title=PLOT_TITLE):
    """Plot sweep results on an existing axis."""
    # Get column names
    id_col = df.columns[0]  # "Index"
    loss_col = df.columns[1]  # "Best Val Loss"
    
    # Calculate running minimum
    running_min = df[loss_col].cummin()
    
    # Plot all points as scatter
    ax.scatter(df[id_col], df[loss_col], 
               color=COLOR_OTHER, s=60, alpha=0.6, 
               label='Other configurations', zorder=2)
    
    # Plot running minimum line
    ax.plot(df[id_col], running_min,
            color='black', linewidth=2, linestyle='--',
            alpha=0.7, label='Running minimum', zorder=3)
    
    # Highlight selected configuration
    selected_row = df[df[id_col] == SELECTED_ID]
    if not selected_row.empty:
        ax.scatter(selected_row[id_col], selected_row[loss_col],
                   color=COLOR_SELECTED, s=200, marker='o',
                   edgecolors='white', linewidths=2,
                   label='Final configuration', zorder=5)
        
        # Add annotation with increased y offset
        ax.annotate('Final configuration',
                   xy=(selected_row[id_col].values[0], selected_row[loss_col].values[0]),
                   xytext=(10, 30), textcoords='offset points',
                   fontsize=14, fontweight='bold',
                   color=COLOR_SELECTED,
                   bbox=dict(boxstyle='round,pad=0.5', facecolor='white', 
                            edgecolor=COLOR_SELECTED, linewidth=2),
                   arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0',
                                 color=COLOR_SELECTED, linewidth=2))
        
        logger.info(f"Selected configuration (ID={SELECTED_ID}): "
                   f"Val Loss = {selected_row[loss_col].values[0]:.6f}")
    
    # Formatting
    ax.set_xlabel('Configuration ID', fontsize=14, fontweight='bold')
    ax.set_ylabel('Best Validation Loss', fontsize=14, fontweight='bold')
    ax.tick_params(labelsize=12)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(fontsize=12, frameon=True, fancybox=True, shadow=True)
    
    # Set x-axis to show integer ticks
    ax.set_xticks(range(1, len(df) + 1, 5))
    
    ax.set_title(title, fontsize=16, fontweight='bold', loc="left")


def plot_from_table(df, paths):
    """Generate scatter plot with running minimum from processed data."""
    logger.info("Generating plot...")
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    plot_on_axis(df, ax)
    fig.tight_layout()
    
    fig.savefig(paths.figure_png, dpi=DPI)
    fig.savefig(paths.figure_pdf)
    logger.info(f"Saved figure to {paths.figure_png}")
    logger.info(f"Saved PDF to {paths.figure_pdf}")
    
    plt.close(fig)


# ============================================================================
# MAIN FUNCTION
# ============================================================================

def main(figure_label=None, figure_number=None, regenerate=False):
    """Generate FigS4 from the hyperparameter sweep results."""
    logger.info("=" * 80)
    logger.info("Hyperparameter Sweep Visualization")
    logger.info("=" * 80)
    
    paths = get_paths(
        SCRIPT_NAME,
        figure_label=figure_label,
        figure_number=figure_number,
        source_data_ext=".csv",
    )
    if paths.is_manuscript_mode and paths.source_data.exists() and not regenerate:
        df = load_source_data(paths.source_data)
        logger.info(f"Loaded source data from {paths.source_data}")
    else:
        df = process_data()
        if paths.is_manuscript_mode:
            save_source_data(df, paths.source_data)
    
    # Generate plot
    plot_from_table(df, paths)
    
    logger.success("Hyperparameter sweep visualization complete!")


if __name__ == "__main__":
    main()
