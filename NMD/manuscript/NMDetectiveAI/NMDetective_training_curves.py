"""
Training curves plot for NMDetectiveAI model.

This script generates training and validation loss curves, along with
validation correlation curves for three model variants:
- NMDetectiveAI (astral-sweep-11)
- PTC_LP (pretrained low parameters)
- PTC_from_random (random initialization)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from loguru import logger

from NMD.config import (
    INTERIM_DATA_DIR,
    CONTRASTING_3_COLOURS,
)
from NMD.manuscript.output import get_paths

# ============================================================================
# CONFIGURATION - Define all paths and parameters here
# ============================================================================

# Script identity (used for default standalone output filenames)
SCRIPT_NAME = "NMDetective_training_curves"

# Data paths
DATA_FILE = INTERIM_DATA_DIR / "training" / "wandb_export_2026-08-18T09_05_18.136+02_00.csv"

# Smoothing parameter (sigma for gaussian filter)
SMOOTHING_SIGMA = 1.0  # Adjust to control smoothness of curves

# Plot aesthetics
COLORS = {
    'nmdetective_ai': CONTRASTING_3_COLOURS[2],  # '#022778' - dark blue
    'ptc_lp': CONTRASTING_3_COLOURS[0],  # '#ff9e9d' - pink/red
    'ptc_random': CONTRASTING_3_COLOURS[1],  # '#2d8b4d' - green
}

ALPHA = 0.8
LINE_WIDTH = 2.5
FIGURE_SIZE = (8, 5)
DPI = 300

# Font sizes
AXIS_LABEL_FONTSIZE = 16
LEGEND_FONTSIZE = 12
ANNOTATION_FONTSIZE = 10
TICK_FONTSIZE = 14

# Labels for legend
LABELS = {
    'nmdetective_ai': 'NMDetective-AI',
    'ptc_lp': 'Orthrus probing only',
    'ptc_random': 'Mamba no pretraining'
}

# Training parameters
PROBING_RUN_NAME = "PTC_LP - val_correlation"
RANDOM_RUN_NAME = "PTC_from_random - val_correlation"


# ============================================================================
# DATA PROCESSING
# ============================================================================

def _get_production_correlation_column(df: pd.DataFrame) -> str:
    """Return the production-model validation-correlation column in a W&B export."""
    candidates = [
        column
        for column in df.columns
        if column.endswith(" - val_correlation")
        and column not in {PROBING_RUN_NAME, RANDOM_RUN_NAME}
    ]
    if len(candidates) != 1:
        raise ValueError(
            "Expected one production validation-correlation column, found "
            f"{candidates}."
        )
    return candidates[0]


def _first_sustained_crossing(
    df: pd.DataFrame,
    reference_value: float,
) -> int | None:
    """Return the first step after which the random model stays above a reference."""
    above_reference = df["ptc_random_val_correlation_smooth"] >= reference_value
    for index in df.index[above_reference]:
        if above_reference.loc[index:].all():
            return int(df.loc[index, "step"])
    return None


def process_data():
    """Load and process training data."""
    
    logger.info(f"Loading data from {DATA_FILE}")
    df = pd.read_csv(DATA_FILE)
    logger.info(f"Loaded {len(df)} training steps")
    
    production_column = _get_production_correlation_column(df)
    
    # Extract relevant columns and rename for clarity
    df_processed = pd.DataFrame({
        'step': df['Step'],
        # NMDetectiveAI
        'nmdetective_ai_val_correlation': df[production_column],
        # PTC_LP
        'ptc_lp_val_correlation': df[PROBING_RUN_NAME],
        # PTC_from_random
        'ptc_random_val_correlation': df[RANDOM_RUN_NAME],
    })
    
    logger.info(f"Applying Gaussian smoothing with sigma={SMOOTHING_SIGMA}")
    for col, smooth_col in [
        ('nmdetective_ai_val_correlation', 'nmdetective_ai_val_correlation_smooth'),
        ('ptc_lp_val_correlation', 'ptc_lp_val_correlation_smooth'),
        ('ptc_random_val_correlation', 'ptc_random_val_correlation_smooth'),
    ]:
        if df_processed[col].notna().sum() > 0:
            mask = df_processed[col].notna()
            smoothed = df_processed[col].copy()
            if mask.sum() > SMOOTHING_SIGMA:
                smoothed[mask] = gaussian_filter1d(
                    df_processed.loc[mask, col], sigma=SMOOTHING_SIGMA
                )
            df_processed[smooth_col] = smoothed
        else:
            df_processed[smooth_col] = df_processed[col]
    
    logger.info(f"Data processing complete. {len(df_processed)} steps ready for plotting")

    # select only necessary columns for plotting
    df_processed = df_processed[[
        'step',
        'nmdetective_ai_val_correlation_smooth',
        'ptc_lp_val_correlation_smooth',
        'ptc_random_val_correlation_smooth'
    ]]
    
    probing_endpoint = df_processed['ptc_lp_val_correlation_smooth'].dropna().iloc[-1]
    crossing_step = _first_sustained_crossing(df_processed, probing_endpoint)
    df_processed['probing_endpoint'] = probing_endpoint
    df_processed['random_reaches_probing_step'] = crossing_step
    return df_processed


# ============================================================================
# PLOTTING
# ============================================================================

def plot_from_table(df_plot):
    """Generate training curves plot from processed data."""
    
    logger.info("Creating training curves plot...")
    
    fig, ax = plt.subplots(figsize=FIGURE_SIZE, dpi=DPI)

    # Plot only validation correlation curves (single y-axis)
    # NMDetectiveAI validation correlation
    mask_ai = ~df_plot['nmdetective_ai_val_correlation_smooth'].isna()
    ax.plot(
        df_plot.loc[mask_ai, 'step'],
        df_plot.loc[mask_ai, 'nmdetective_ai_val_correlation_smooth'],
        color=COLORS['nmdetective_ai'],
        alpha=ALPHA,
        linewidth=LINE_WIDTH,
        label=f'{LABELS["nmdetective_ai"]}',
        linestyle='-'
    )

    # PTC_LP validation correlation
    mask_lp = ~df_plot['ptc_lp_val_correlation_smooth'].isna()
    ax.plot(
        df_plot.loc[mask_lp, 'step'],
        df_plot.loc[mask_lp, 'ptc_lp_val_correlation_smooth'],
        color=COLORS['ptc_lp'],
        alpha=ALPHA,
        linewidth=LINE_WIDTH,
        label=f'{LABELS["ptc_lp"]}',
        linestyle='--'
    )

    # PTC_from_random validation correlation
    mask_random = ~df_plot['ptc_random_val_correlation_smooth'].isna()
    ax.plot(
        df_plot.loc[mask_random, 'step'],
        df_plot.loc[mask_random, 'ptc_random_val_correlation_smooth'],
        color=COLORS['ptc_random'],
        alpha=ALPHA,
        linewidth=LINE_WIDTH,
        label=f'{LABELS["ptc_random"]}',
        linestyle=':'
    )

    probing_endpoint = df_plot['probing_endpoint'].dropna().iloc[0]
    crossing_steps = df_plot['random_reaches_probing_step'].dropna()
    max_step = df_plot['step'].max()
    probing_final_step = df_plot.loc[mask_lp, 'step'].max()
    production_endpoint = (
        df_plot['nmdetective_ai_val_correlation_smooth'].dropna().iloc[-1]
    )
    production_final_step = df_plot.loc[mask_ai, 'step'].max()
    ax.hlines(
        production_endpoint,
        production_final_step,
        max_step,
        color=COLORS['nmdetective_ai'],
        alpha=0.4,
        linewidth=1.5,
        linestyle='-',
        zorder=1,
    )
    ax.hlines(
        probing_endpoint,
        probing_final_step,
        max_step,
        color=COLORS['ptc_lp'],
        alpha=0.45,
        linewidth=1.5,
        linestyle='--',
        zorder=1,
    )

    if not crossing_steps.empty:
        crossing_step = crossing_steps.iloc[0]
        ax.scatter(
            crossing_step,
            probing_endpoint,
            color=COLORS['ptc_random'],
            edgecolor='white',
            linewidth=0.8,
            s=55,
            zorder=4,
        )
        ax.annotate(
            f'Random initialization reaches\nprobing-only performance (step {crossing_step:.0f})',
            xy=(crossing_step, probing_endpoint),
            xytext=(max_step * 0.53, probing_endpoint + 0.08),
            arrowprops={'arrowstyle': '-', 'color': 'gray', 'linewidth': 1},
            fontsize=ANNOTATION_FONTSIZE,
            color='gray',
            verticalalignment='top',
        )

    # Formatting
    ax.set_xlabel('Training step', fontsize=AXIS_LABEL_FONTSIZE, fontweight='bold')
    ax.set_ylabel('Validation correlation', fontsize=AXIS_LABEL_FONTSIZE, fontweight='bold')

    ax.legend(loc='lower right', frameon=True, framealpha=0.9, fontsize=LEGEND_FONTSIZE)
    ax.grid(True, alpha=0.3, linestyle=':', zorder=0)
    ax.spines['top'].set_visible(False)
    ax.set_xlim(0, max_step)
    ax.tick_params(axis='both', which='major', labelsize=TICK_FONTSIZE)
    plt.tight_layout()
    return fig


# ============================================================================
# MAIN FUNCTION
# ============================================================================

def main(
    figure_label: str | None = None,
    figure_number: str | None = None,
    regenerate: bool = True,
):
    """Generate the training-curves figure.

    Args:
        figure_label: Panel label (e.g. "Fig2a") when called from the
            manuscript app.  *None* → standalone mode.
        figure_number: Figure number (e.g. "Fig2") when called from the
            manuscript app.
        regenerate: If *False* and source data already exists, skip the
            data-processing step and plot directly from the saved table.
    """
    paths = get_paths(
        script_name=SCRIPT_NAME,
        figure_label=figure_label,
        figure_number=figure_number,
        source_data_ext=".csv",
    )

    logger.info("Starting training curves plot generation")

    # Process or load source data
    if not regenerate and paths.source_data.exists():
        logger.info(f"Loading existing source data: {paths.source_data}")
        df_plot = pd.read_csv(paths.source_data)
    else:
        logger.info("Processing data...")
        df_plot = process_data()
        df_plot.to_csv(paths.source_data, index=False)
        logger.info(f"Source data saved to: {paths.source_data}")

    # Generate plots
    fig = plot_from_table(df_plot)

    # Save figures
    fig.savefig(paths.figure_png, dpi=DPI, bbox_inches='tight')
    logger.info(f"PNG saved to: {paths.figure_png}")

    fig.savefig(paths.figure_pdf, bbox_inches='tight')
    logger.info(f"PDF saved to: {paths.figure_pdf}")

    plt.close()
    logger.success("Done!")


if __name__ == "__main__":
    main()
