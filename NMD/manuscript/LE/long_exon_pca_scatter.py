"""
PCA scatter plot of long exon NMD efficiency curves.

Creates a scatter plot showing the first two principal components,
colored by exon length on a log scale, with highlighted extreme points
and specific gene-transcript pairs of interest.

Note: This script uses pre-computed PCA results from NMD.analysis.long_exon_pca_analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, LinearSegmentedColormap
from loguru import logger
import warnings
warnings.filterwarnings('ignore')

from NMD.config import TABLES_DIR, COLOURS
from NMD.manuscript import figstyle
from NMD.manuscript.output import get_paths


# ============================================================================
# CONFIGURATION
# ============================================================================

SCRIPT_NAME = "long_exon_pca_scatter"
PCA_SCORES_FILE = TABLES_DIR / "exon_analysis" / "long_exon_pca_scores.csv"
PCA_COMPONENTS_FILE = TABLES_DIR / "exon_analysis" / "long_exon_pca_components.csv"

# Gene-transcript pairs to highlight on PCA
HIGHLIGHT_GENES = [
    ("BRCA2", "ENST00000380152.7", 9),
    ("BRCA2", "ENST00000380152.7", 10),
    ("BRCA2", "ENST00000380152.7", 13),
    ("BRCA1", "ENST00000357654.7", 9),
    ("TP53", "ENST00000269305.9", 6),
    ("SMARCA4", "ENST00000344626.8", 3),
    ("NOTCH1", "ENST00000277541.6", 25),
    ("NOTCH1", "ENST00000277541.6", 26),
]

# PCA parameters
N_INTERPOLATION_POINTS = 50

# Figure settings
FIGURE_SIZE = (10, 8)
DPI = 300
COLORMAP = LinearSegmentedColormap.from_list("exon_length", ["#022778", "#ff9e9d"])
MARKER_SIZE = 30
MARKER_ALPHA = 0.7
HIGHLIGHT_COLOR = 'red'
EXTREME_COLOR = 'orange'


# ============================================================================
# DATA PROCESSING
# ============================================================================

def process_data():
    """Load pre-computed PCA scores and variance ratios."""
    logger.info(f"Loading PCA scores from {PCA_SCORES_FILE}")
    
    if not PCA_SCORES_FILE.exists():
        raise FileNotFoundError(
            f"PCA scores not found at {PCA_SCORES_FILE}. "
            "Run NMD.analysis.long_exon_pca_analysis first."
        )
    
    if not PCA_COMPONENTS_FILE.exists():
        raise FileNotFoundError(
            f"PCA components not found at {PCA_COMPONENTS_FILE}. "
            "Run NMD.analysis.long_exon_pca_analysis first."
        )
    
    # Load PC scores
    scores_df = pd.read_csv(PCA_SCORES_FILE)
    logger.info(f"Loaded PC scores for {len(scores_df)} exons")
    
    # Load PC components to get variance ratios
    components_df = pd.read_csv(PCA_COMPONENTS_FILE)
    # Variance ratios are in the last row (relative_position == -1)
    variance_row = components_df[components_df['relative_position'] == -1].iloc[0]
    variance_ratios = [variance_row['PC1_loading'], variance_row['PC2_loading']]
    
    logger.info(f"Variance explained: PC1={variance_ratios[0]*100:.1f}%, "
               f"PC2={variance_ratios[1]*100:.1f}%")
    
    # Legacy PCA score tables used generic exon fields; these have always
    # represented CDS exons in this analysis.
    if 'cds_exon_number' not in scores_df.columns:
        scores_df['cds_exon_number'] = scores_df['exon_idx']
    if 'cds_exon_length_nt' not in scores_df.columns:
        scores_df['cds_exon_length_nt'] = scores_df['exon_length']

    # Prepare source data
    source_data = scores_df[['gene_name', 'transcript_id', 'exon_idx',
                             'cds_exon_number', 'exon_length',
                             'cds_exon_length_nt', 'PC1', 'PC2']].copy()
    
    return source_data, variance_ratios


# ============================================================================
# PLOTTING
# ============================================================================

# Label positions (PC1, PC2 of the label anchor, horizontal alignment); a thin
# leader line joins each label to its exon.
LABEL_POSITIONS = {
    ("DCHS2", 14): (-17.0, -5.07, 'left'),
    ("ACTB", 3): (20.5, 1.4, 'right'),
    ("SLFN12L", 2): (-3.5, 8.25, 'left'),
    ("BRCA2", 9): (-20.0, 4.3, 'left'),
    ("BRCA2", 10): (-10.5, 5.6, 'left'),
    ("BRCA1", 9): (-3.0, 2.8, 'left'),
    ("BRCA2", 13): (-2.0, -4.3, 'center'),
    ("NOTCH1", 25): (4.5, -5.2, 'left'),
    ("NOTCH1", 26): (6.0, -3.6, 'left'),
}


def plot_pca_scatter(source_data, variance_ratios):
    """Fig. 3d: PC1 and PC2 scores of the NMDetective-AI curves of 2,598 long CDS exons,
    coloured by exon length. Orange: exons at the PC1/PC2 extremes; red: selected exons."""
    fig, ax = figstyle.figure("Fig3", "d")

    pc1 = source_data['PC1'].to_numpy()
    pc2 = source_data['PC2'].to_numpy()
    exon_lengths = source_data['exon_length'].to_numpy()

    scatter = ax.scatter(pc1, pc2, c=exon_lengths, cmap=COLORMAP, s=1.5, alpha=MARKER_ALPHA,
                         norm=LogNorm(vmin=exon_lengths.min(), vmax=exon_lengths.max()),
                         edgecolors='none', zorder=2)
    cbar = fig.colorbar(scatter, ax=ax, pad=0.01, fraction=0.05, aspect=25)
    cbar.set_label('Exon length (nt)')
    cbar.outline.set_linewidth(figstyle.LINE_PT)
    cbar.ax.tick_params(which='both', width=figstyle.LINE_PT)
    cbar.solids.set_rasterized(False)  # keep the colour scale vector
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    cbar.ax.yaxis.set_major_locator(FixedLocator([500, 1000, 2000, 5000, 10000]))
    cbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:,.0f}'))
    cbar.ax.yaxis.set_minor_formatter(NullFormatter())

    annotated = []
    extreme_indices = sorted({int(np.argmin(pc1)), int(np.argmax(pc1)),
                              int(np.argmin(pc2)), int(np.argmax(pc2))})
    for idx in extreme_indices:
        row = source_data.iloc[idx]
        annotated.append((idx, f"{row['gene_name']} CDS ex{int(row['cds_exon_number'])}",
                          EXTREME_COLOR, 'PC1/PC2 extreme', (row['gene_name'], int(row['cds_exon_number']))))
    for gene_name, transcript_id, exon_idx in HIGHLIGHT_GENES:
        mask = ((source_data['gene_name'] == gene_name)
                & (source_data['transcript_id'] == transcript_id)
                & (source_data['exon_idx'] == exon_idx)).to_numpy()
        if mask.any():
            idx = int(np.where(mask)[0][0])
            annotated.append((idx, f"{gene_name} CDS ex{exon_idx}", HIGHLIGHT_COLOR,
                              'selected exon', (gene_name, exon_idx)))

    for idx, label, color, _, key in annotated:
        tx, ty, ha = LABEL_POSITIONS.get(key, (pc1[idx], pc2[idx] + 1, 'center'))
        ax.scatter(pc1[idx], pc2[idx], s=10, facecolors='none', edgecolors=color,
                   linewidths=0.7, zorder=4)
        ax.annotate(label, xy=(pc1[idx], pc2[idx]), xytext=(tx, ty), textcoords='data',
                    ha=ha, va='center', fontsize=5,
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor=color,
                              linewidth=0.5, alpha=0.9),
                    arrowprops=dict(arrowstyle='-', color=color, linewidth=0.4,
                                    shrinkA=0, shrinkB=1.5),
                    zorder=5)

    ax.set_xlabel(f'PC1 ({variance_ratios[0]*100:.1f}% variance)')
    ax.set_ylabel(f'PC2 ({variance_ratios[1]*100:.1f}% variance)')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-6, 9)

    table = source_data[['gene_name', 'transcript_id', 'cds_exon_number', 'exon_length',
                         'PC1', 'PC2']].copy()
    table['annotation'] = ''
    table['label'] = ''
    for idx, label, _, kind, _ in annotated:
        table.iloc[idx, table.columns.get_loc('annotation')] = kind
        table.iloc[idx, table.columns.get_loc('label')] = label
    variance = pd.DataFrame({'component': ['PC1', 'PC2'],
                             'variance explained': variance_ratios})
    figstyle.attach_data(fig, {'3d': table, '3d-e variance explained': variance})
    return fig


# ============================================================================
# MAIN
# ============================================================================

def main(
    figure_label: str | None = None,
    figure_number: str | None = None,
    regenerate: bool = False,
):
    """Generate Fig. 3d.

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
        # Variance ratios stored in last row as metadata
        variance_ratios = [source_data.iloc[-1]['PC1'], source_data.iloc[-1]['PC2']]
        source_data = source_data.iloc[:-1].copy()
    else:
        logger.info("Loading PCA results...")
        source_data, variance_ratios = process_data()
        paths.source_data.parent.mkdir(parents=True, exist_ok=True)
        metadata_row = pd.DataFrame({
            'gene_name': ['VARIANCE_RATIOS'],
            'transcript_id': [''],
            'exon_idx': [0],
            'exon_length': [0],
            'PC1': [variance_ratios[0]],
            'PC2': [variance_ratios[1]]
        })
        combined_data = pd.concat([source_data, metadata_row], ignore_index=True)
        combined_data.to_csv(paths.source_data, index=False)
        logger.info(f"Source data saved to {paths.source_data}")

    fig = plot_pca_scatter(source_data, variance_ratios)
    pdf = figstyle.save(fig, "Fig3", "d")
    logger.success(f"Fig. 3d saved: {pdf}")


if __name__ == "__main__":
    main()
