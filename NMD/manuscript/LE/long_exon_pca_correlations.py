"""
Spearman correlations between exon features and principal components.

Shows how CDS exon length, transcript-relative CDS position, and linear fit
quality correlate with the first two principal components of NMD efficiency
curves.

Note: This script uses pre-computed PCA results from NMD.analysis.long_exon_pca_analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from loguru import logger
from scipy.stats import spearmanr
import warnings
warnings.filterwarnings('ignore')

from NMD.config import TABLES_DIR, COLOURS
from NMD.manuscript.output import get_paths


# ============================================================================
# CONFIGURATION
# ============================================================================

SCRIPT_NAME = "long_exon_pca_correlations"
PCA_SCORES_FILE = TABLES_DIR / "exon_analysis" / "long_exon_pca_scores.csv"

# PCA parameters
N_PCS = 2

# Figure settings
FIGURE_SIZE = (9, 6.5)
DPI = 300


# ============================================================================
# DATA PROCESSING
# ============================================================================

def process_data():
    """Load pre-computed PCA scores and calculate correlations with exon features."""
    logger.info(f"Loading PCA scores from {PCA_SCORES_FILE}")
    
    if not PCA_SCORES_FILE.exists():
        raise FileNotFoundError(
            f"PCA scores not found at {PCA_SCORES_FILE}. "
            "Run NMD.analysis.long_exon_pca_analysis first."
        )
    
    scores_df = pd.read_csv(PCA_SCORES_FILE)
    logger.info(f"Loaded PC scores for {len(scores_df)} exons")

    cds_length_from_5_prime_nt = scores_df["cds_length_from_5_prime_kb"] * 1000
    cds_length_from_3_prime_nt = scores_df["cds_length_from_3_prime_kb"] * 1000
    scores_df["total_cds_length_nt"] = (
        cds_length_from_5_prime_nt
        + scores_df["cds_exon_length_nt"]
        + cds_length_from_3_prime_nt
    )
    scores_df["relative_exon_position"] = (
        cds_length_from_5_prime_nt + scores_df["cds_exon_length_nt"] / 2
    ) / scores_df["total_cds_length_nt"]
    
    # Calculate Spearman correlations
    features = [
        'cds_exon_length_nt',
        'cds_exon_number',
        'cds_exon_number_from_3_prime',
        'cds_length_from_5_prime_kb',
        'cds_plus_utr3_length_from_3_prime_kb',
        'total_cds_length_nt',
        'relative_exon_position',
        'linear_r2',
    ]
    feature_labels = [
        'CDS exon length',
        "CDS exon number from 5' end",
        "CDS exon number from 3' end",
        "CDS length from 5' end (kb)",
        "Length from 3' end of 3' UTR (kb)",
        'Total CDS length',
        'Relative exon position in CDS',
        'Linear fit R²',
    ]
    pcs = [f'PC{i+1}' for i in range(N_PCS)]
    
    correlations = []
    for feature, label in zip(features, feature_labels):
        for pc in pcs:
            corr, pval = spearmanr(scores_df[feature], scores_df[pc])
            correlations.append({
                'feature': label,
                'PC': pc,
                'correlation': corr,
                'p_value': pval
            })
    
    source_data = pd.DataFrame(correlations)
    return source_data


# ============================================================================
# PLOTTING
# ============================================================================

def plot_correlations(source_data):
    """Create correlation barplot."""
    logger.info("Creating PC correlations plot...")
    
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    
    pcs = [f'PC{i+1}' for i in range(N_PCS)]
    features = [
        'CDS exon length',
        "CDS exon number from 5' end",
        "CDS exon number from 3' end",
        "CDS length from 5' end (kb)",
        "Length from 3' end of 3' UTR (kb)",
        'Total CDS length',
        'Relative exon position in CDS',
        'Linear fit R²',
    ]
    x_positions = np.arange(len(pcs))
    width = 0.12
    
    # Get correlations for each feature
    colors = [
        COLOURS[index % len(COLOURS)] for index in range(len(features))
    ] if COLOURS else [f'C{index}' for index in range(len(features))]
    
    for i, (feature, color) in enumerate(zip(features, colors)):
        corrs = source_data[source_data['feature'] == feature]['correlation'].values
        offset = (i - (len(features) - 1) / 2) * width
        bars = ax.bar(x_positions + offset, corrs, width, 
                      label=feature, color=color, alpha=0.8)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}',
                    ha='center', va='bottom' if height >= 0 else 'top',
                    fontsize=9, fontweight='bold')
    
    ax.set_xlabel('Principal Component', fontsize=14, fontweight='bold')
    ax.set_ylabel(r'Spearman $\rho$', fontsize=14, fontweight='bold')
    ax.set_xticks(x_positions)
    ax.set_xticklabels(pcs)
    ax.legend(fontsize=10, loc='upper center', bbox_to_anchor=(0.5, -0.25), ncol=2)
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8, alpha=0.5)
    ax.grid(True, alpha=0.2, axis='y')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(labelsize=12)

    # add title in bold
    ax.set_title('Correlation of exon features with PCs', 
                fontsize=16, fontweight='bold')
    
    plt.tight_layout(rect=(0, 0.26, 1, 1))
    return fig


# ============================================================================
# MAIN
# ============================================================================

def main(
    figure_label: str | None = None,
    figure_number: str | None = None,
    regenerate: bool = True,
):
    """Generate PC correlations figure.

    Args:
        figure_label: Panel label when called from the manuscript app.
        figure_number: Figure number when called from the manuscript app.
        regenerate: If False and source data exists, skip processing.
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
        logger.info("Loading PCA results and computing correlations...")
        source_data = process_data()
        
        paths.source_data.parent.mkdir(parents=True, exist_ok=True)
        source_data.to_csv(paths.source_data, index=False)
        logger.info(f"Source data saved to {paths.source_data}")
    
    # Create and save figure
    fig = plot_correlations(source_data)
    fig.savefig(paths.figure_png, dpi=DPI, bbox_inches='tight')
    fig.savefig(paths.figure_pdf, bbox_inches='tight')
    logger.info(f"Figure saved to {paths.figure_png}")
    plt.close(fig)
    
    logger.success("PC correlations plot complete!")


if __name__ == "__main__":
    main()
