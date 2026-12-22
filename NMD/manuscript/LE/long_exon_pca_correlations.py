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
from NMD.manuscript import figstyle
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
    """Fig. 3f: Spearman correlation of exon features with the PC1 and PC2 scores
    (2,598 exons)."""
    fig, ax = figstyle.figure("Fig3", "f")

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
    width = 0.11
    colors = [COLOURS[index % len(COLOURS)] for index in range(len(features))]

    rows = []
    for i, (feature, color) in enumerate(zip(features, colors)):
        sub = source_data[source_data['feature'] == feature].set_index('PC').loc[pcs]
        corrs = sub['correlation'].to_numpy()
        offset = (i - (len(features) - 1) / 2) * width
        bars = ax.bar(x_positions + offset, corrs, width, label=feature, color=color,
                      alpha=0.85, linewidth=0)
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, height + (0.02 if height >= 0 else -0.02),
                    f'{height:.2f}'.replace('-', '\u2212'), rotation=90, ha='center',
                    va='bottom' if height >= 0 else 'top', fontsize=5)
        for pc, rho in zip(pcs, corrs):
            rows.append({'feature': feature, 'PC': pc, 'Spearman rho': rho})

    ax.set_xlabel('Principal component')
    ax.set_ylabel(r'Spearman $\rho$')
    ax.set_xticks(x_positions)
    ax.set_xticklabels(pcs)
    ax.set_ylim(-0.95, 1.0)
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5, alpha=0.6)
    ax.grid(True, alpha=0.2, axis='y')
    fig.legend(loc='outside lower center', ncol=2, handlelength=0.9, columnspacing=0.8,
              labelspacing=0.2, fontsize=5)
    figstyle.attach_data(fig, {'3f': pd.DataFrame(rows)})
    return fig


# ============================================================================
# MAIN
# ============================================================================

def main(
    figure_label: str | None = None,
    figure_number: str | None = None,
    regenerate: bool = False,
):
    """Generate Fig. 3f.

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
        logger.info("Loading PCA results and computing correlations...")
        source_data = process_data()
        paths.source_data.parent.mkdir(parents=True, exist_ok=True)
        source_data.to_csv(paths.source_data, index=False)
        logger.info(f"Source data saved to {paths.source_data}")

    fig = plot_correlations(source_data)
    pdf = figstyle.save(fig, "Fig3", "f")
    logger.success(f"Fig. 3f saved: {pdf}")


if __name__ == "__main__":
    main()
