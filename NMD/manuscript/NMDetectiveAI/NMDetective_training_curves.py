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
from NMD.manuscript import figstyle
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

# Selected checkpoint of the final model (run ihbzg81o): lowest validation loss at
# W&B step 34 (35th validation pass, 35,840 training PTCs); training stopped at step 54.
SELECTED_CHECKPOINT_STEP = 34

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
    """Training curves at final size (Fig. 1b).

    The selected NMDetective-AI checkpoint (lowest validation loss, run ihbzg81o)
    is marked.
    """
    logger.info("Creating training curves plot...")
    fig, ax = figstyle.figure("Fig1", "b")
    x = df_plot["step"]

    styles = {
        "nmdetective_ai": ("-", 1.0),
        "ptc_lp": ("--", 1.0),
        "ptc_random": (":", 1.2),
    }
    for key, (linestyle, width) in styles.items():
        column = f"{key}_val_correlation_smooth"
        mask = df_plot[column].notna()
        ax.plot(x[mask], df_plot.loc[mask, column], color=COLORS[key], linewidth=width,
                alpha=0.8, linestyle=linestyle, label=LABELS[key])
        last = df_plot.loc[mask].index[-1]
        if key != "ptc_random":
            ax.hlines(df_plot.loc[last, column], x[last], x.max(), color=COLORS[key],
                      alpha=0.4, linewidth=0.6, linestyle=linestyle, zorder=1)

    ai = df_plot["nmdetective_ai_val_correlation_smooth"]
    best_y = ai[x == SELECTED_CHECKPOINT_STEP].iloc[0]
    ax.plot(SELECTED_CHECKPOINT_STEP, best_y, marker="v", color=COLORS["nmdetective_ai"],
            markersize=3, linestyle="None", zorder=4)
    ax.annotate("Selected model", xy=(SELECTED_CHECKPOINT_STEP, best_y),
                xytext=(SELECTED_CHECKPOINT_STEP + 10, 0.47), fontsize=figstyle.SMALL_PT, color="0.35",
                arrowprops={"arrowstyle": "-", "color": "0.5", "linewidth": 0.4})

    crossing_steps = df_plot["random_reaches_probing_step"].dropna()
    if not crossing_steps.empty:
        crossing_step = crossing_steps.iloc[0]
        probing_endpoint = df_plot["probing_endpoint"].dropna().iloc[0]
        ax.plot(crossing_step, probing_endpoint, marker="o", color=COLORS["ptc_random"],
                markersize=3, markeredgecolor="white", markeredgewidth=0.4, zorder=4)
        ax.annotate(f"Random initialization reaches\nprobing-only performance (step {crossing_step:.0f})",
                    xy=(crossing_step, probing_endpoint), xytext=(x.max() * 0.53, probing_endpoint + 0.21),
                    fontsize=figstyle.SMALL_PT, color="0.35", va="top",
                    arrowprops={"arrowstyle": "-", "color": "0.5", "linewidth": 0.4})

    ax.set_xlabel("Training step")
    ax.set_ylabel("Validation correlation")
    ax.set_xlim(0, x.max())
    ax.grid(True, alpha=0.3, linestyle=":", zorder=0)
    ax.legend(loc="lower right")

    curves = pd.DataFrame({"Training step": x})
    for key in styles:
        curves[f"{LABELS[key]} (validation Pearson r)"] = df_plot[f"{key}_val_correlation_smooth"]
    markers = [{"Marker": "Selected model (lowest validation loss)", "Training step": SELECTED_CHECKPOINT_STEP,
                "Validation Pearson r": best_y}]
    if not crossing_steps.empty:
        markers.append({"Marker": "Random initialization reaches probing-only performance",
                        "Training step": crossing_step, "Validation Pearson r": probing_endpoint})
    figstyle.attach_data(fig, {"1b curves": curves, "1b markers": pd.DataFrame(markers)})
    return fig


# ============================================================================
# MAIN FUNCTION
# ============================================================================

def main(
    figure_label: str | None = None,
    figure_number: str | None = None,
    regenerate: bool = False,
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

    # Save final-size panel (manuscript/figures_final/Fig1/panels)
    pdf = figstyle.save(fig, "Fig1", "b")
    logger.info(f"PDF saved to: {pdf}")

    logger.success("Done!")


if __name__ == "__main__":
    main()
