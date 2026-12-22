"""
Principal component curves for long exon NMD efficiency.

Shows how the first four principal components vary across 
relative position within exons, representing different curve types.

Note: This script uses pre-computed PCA results from NMD.analysis.long_exon_pca_analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from loguru import logger
import warnings
warnings.filterwarnings('ignore')

from NMD.config import TABLES_DIR
from NMD.manuscript import figstyle
from NMD.manuscript.output import get_paths


# ============================================================================
# CONFIGURATION
# ============================================================================

SCRIPT_NAME = "long_exon_pca_curves"
PCA_COMPONENTS_FILE = TABLES_DIR / "exon_analysis" / "long_exon_pca_components.csv"

# PCA parameters
N_PCS_TO_SHOW = 2

# Figure settings
FIGURE_SIZE = (6, 4)
DPI = 300


# ============================================================================
# DATA PROCESSING
# ============================================================================

def process_data():
    """Load pre-computed PCA components."""
    logger.info(f"Loading PCA components from {PCA_COMPONENTS_FILE}")
    
    if not PCA_COMPONENTS_FILE.exists():
        raise FileNotFoundError(
            f"PCA components not found at {PCA_COMPONENTS_FILE}. "
            "Run NMD.analysis.long_exon_pca_analysis first."
        )
    
    # Load PC components
    components_df = pd.read_csv(PCA_COMPONENTS_FILE)
    
    # Separate data from metadata (variance ratios in last row with relative_position == -1)
    variance_row = components_df[components_df['relative_position'] == -1]
    source_data = components_df[components_df['relative_position'] != -1].copy()
    
    # Add variance explained columns from metadata row
    if len(variance_row) > 0:
        variance_row = variance_row.iloc[0]
        for i in range(N_PCS_TO_SHOW):
            source_data[f'PC{i+1}_variance_explained'] = variance_row[f'PC{i+1}_loading']
    
    logger.info(f"Loaded PC loadings for {len(source_data)} positions")
    
    return source_data


# ============================================================================
# PLOTTING
# ============================================================================

def plot_pc_curves(source_data):
    """Fig. 3e: PC1 and PC2 loadings along the relative PTC position in the exon."""
    fig, ax = figstyle.figure("Fig3", "e")

    x = source_data['relative_position'].to_numpy()
    colours = ['#ff9e9d', '#022778']
    table = pd.DataFrame({'relative position in exon': x})
    for i in range(N_PCS_TO_SHOW):
        loading = source_data[f'PC{i+1}_loading'].to_numpy()
        variance = source_data[f'PC{i+1}_variance_explained'].iloc[0]
        ax.plot(x, loading, linewidth=1.0, color=colours[i], alpha=0.9,
                label=f'PC{i+1} ({variance*100:.1f}%)')
        table[f'PC{i+1} loading'] = loading

    ax.axhline(y=0, color='black', linestyle='--', alpha=0.4, linewidth=0.5)
    ax.set_xlabel('Relative position in exon')
    ax.set_ylabel('Component loading')
    ax.legend(loc='center left')
    ax.grid(True, alpha=0.3)
    figstyle.attach_data(fig, {'3e': table})
    return fig


# ============================================================================
# MAIN
# ============================================================================

def main(
    figure_label: str | None = None,
    figure_number: str | None = None,
    regenerate: bool = False,
):
    """Generate Fig. 3e.

    Args:
        figure_label: Panel label when called from the manuscript app.
        figure_number: Figure number when called from the manuscript app.
        regenerate: If False and source data exists, draw from it (the file is not rewritten).
    """
    paths = get_paths(
        script_name=SCRIPT_NAME,
        figure_label=figure_label,
        figure_number=figure_number,
    )

    if not regenerate and paths.source_data.exists():
        logger.info(f"Loading existing source data from {paths.source_data}")
        source_data = pd.read_csv(paths.source_data)
    else:
        logger.info("Loading PCA results...")
        source_data = process_data()
        paths.source_data.parent.mkdir(parents=True, exist_ok=True)
        source_data.to_csv(paths.source_data, index=False)
        logger.info(f"Source data saved to {paths.source_data}")

    fig = plot_pc_curves(source_data)
    pdf = figstyle.save(fig, "Fig3", "e")
    logger.success(f"Fig. 3e saved: {pdf}")


if __name__ == "__main__":
    main()
