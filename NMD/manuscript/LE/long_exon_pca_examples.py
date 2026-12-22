"""
Extreme examples from PCA analysis of long exon NMD efficiency curves.

Shows NMD efficiency curves for exons at the extremes of PC1 and PC2,
illustrating the different curve types captured by the principal components.

Note: This script uses pre-computed PCA results from NMD.analysis.long_exon_pca_analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from loguru import logger
from scipy.ndimage import gaussian_filter1d
import warnings
warnings.filterwarnings('ignore')

from NMD.config import TABLES_DIR
from NMD.manuscript import figstyle
from NMD.manuscript.output import get_paths


# ============================================================================
# CONFIGURATION
# ============================================================================

SCRIPT_NAME = "long_exon_pca_examples"
PCA_SCORES_FILE = TABLES_DIR / "exon_analysis" / "long_exon_pca_scores.csv"
LE_DIR = TABLES_DIR / "LE"

# Figure settings
FIGURE_SIZE = (18, 5)
DPI = 300
MIN_COLORS = ['#ff9e9d', '#ff6b6b', '#cc0000']  # Light to dark red shades
MAX_COLORS = ['#022778', '#0044aa', '#0066cc']  # Dark to light blue shades
GAUSSIAN_SIGMA = 1
N_EXTREMES = 3  # Number of extreme examples per direction

# ============================================================================
# DATA PROCESSING
# ============================================================================

def load_exon_data(gene_name, transcript_id, exon_idx):
    """Load the actual data for a specific exon."""
    exon_file = LE_DIR / f"{gene_name}_{transcript_id}_exon{exon_idx}.csv"
    if not exon_file.exists():
        raise FileNotFoundError(f"Exon data not found: {exon_file}")
    return pd.read_csv(exon_file)


def process_data():
    """Load pre-computed PCA scores and find extreme examples."""
    logger.info(f"Loading PCA scores from {PCA_SCORES_FILE}")
    
    if not PCA_SCORES_FILE.exists():
        raise FileNotFoundError(
            f"PCA scores not found at {PCA_SCORES_FILE}. "
            "Run NMD.analysis.long_exon_pca_analysis first."
        )
    
    scores_df = pd.read_csv(PCA_SCORES_FILE)
    logger.info(f"Loaded PC scores for {len(scores_df)} exons")
    
    # Find extreme points
    pc1 = scores_df['PC1'].values
    pc2 = scores_df['PC2'].values
    
    # Get indices of N most extreme values
    pc1_min_indices = np.argsort(pc1)[:N_EXTREMES]
    pc1_max_indices = np.argsort(pc1)[-N_EXTREMES:]
    pc2_min_indices = np.argsort(pc2)[:N_EXTREMES]
    pc2_max_indices = np.argsort(pc2)[-N_EXTREMES:]
    
    extreme_indices = pc1_min_indices.tolist() + pc1_max_indices.tolist() + pc2_min_indices.tolist() + pc2_max_indices.tolist()
    extreme_types = (['PC1 min'] * N_EXTREMES + ['PC1 max'] * N_EXTREMES + 
                     ['PC2 min'] * N_EXTREMES + ['PC2 max'] * N_EXTREMES)
    
    # Collect extreme example data
    extreme_data = {}
    
    for idx, extreme_type in zip(extreme_indices, extreme_types):
        row = scores_df.iloc[idx]
        gene_name = row['gene_name']
        transcript_id = row['transcript_id']
        exon_idx = int(row['exon_idx'])
        exon_length = row['exon_length']
        
        try:
            exon_data = load_exon_data(gene_name, transcript_id, exon_idx)
            x = exon_data['ptc_position'].values
            y = exon_data['prediction'].values
            
            # Apply gaussian smoothing
            y_smooth = gaussian_filter1d(y, sigma=GAUSSIAN_SIGMA)
            
            # Normalize x-axis to 0-1 based on actual data range
            x_norm = (x - x.min()) / (x.max() - x.min())
            
            df_entry = pd.DataFrame({
                'gene_name': [gene_name],
                'transcript_id': [transcript_id],
                'exon_idx': [exon_idx],
                'cds_exon_number': [exon_idx],
                'exon_length': [exon_length],
                'ptc_position_normalized': [x_norm],
                'NMD_efficiency': [y_smooth]
            })
            
            if extreme_type not in extreme_data:
                extreme_data[extreme_type] = []
            extreme_data[extreme_type].append(df_entry)
            
            logger.info(f"Found {extreme_type}: {gene_name} exon {exon_idx}")
            
        except Exception as e:
            logger.warning(f"Could not load extreme example {extreme_type}: {e}")
    
    # Convert lists to DataFrames
    for key in extreme_data:
        extreme_data[key] = pd.concat(extreme_data[key], ignore_index=True)
    
    return extreme_data


# ============================================================================
# PLOTTING
# ============================================================================

def plot_extreme_examples(extreme_data):
    """Fig. 3g: NMDetective-AI curves (Gaussian-smoothed, sigma = 1 position) of the
    three exons with the lowest and the three with the highest PC1 and PC2 scores."""
    fig, axes = figstyle.figure("Fig3", "g", nrows=1, ncols=2, sharey=True)

    rows = []
    global_ymin, global_ymax = np.inf, -np.inf
    for ax, pc in zip(axes, ['PC1', 'PC2']):
        examples = []
        for rank in range(1, N_EXTREMES + 1):
            for direction, colors in (('min', MIN_COLORS), ('max', MAX_COLORS)):
                df = extreme_data.get(f'{pc} {direction}')
                if df is not None and len(df) >= rank:
                    examples.append((df.iloc[rank - 1], direction, rank, colors[rank - 1]))

        for row, direction, rank, color in examples:
            x = np.asarray(row['ptc_position_normalized'], dtype=float)
            y = np.asarray(row['NMD_efficiency'], dtype=float)
            label = f"{row['gene_name']} CDS ex{row['exon_idx']} ({int(row['exon_length'])} nt)"
            ax.scatter(x, y, color=color, s=0.6, alpha=0.6, linewidths=0, zorder=2)
            ax.plot(x, y, color=color, linewidth=0.8, alpha=0.9, zorder=3, label=label)
            global_ymin, global_ymax = min(global_ymin, y.min()), max(global_ymax, y.max())
            rows.append(pd.DataFrame({
                'PC': pc, 'extreme': f'{direction} (rank {rank})',
                'gene_name': row['gene_name'], 'transcript_id': row['transcript_id'],
                'cds_exon_number': row['exon_idx'], 'exon_length (nt)': int(row['exon_length']),
                'normalized PTC position': x, 'NMD efficiency (smoothed prediction)': y,
            }))

        ax.set_title(pc, fontsize=figstyle.BASE_PT)
        ax.set_xlabel('Normalized PTC position')
        # Inside the empty band of each facet: between the two groups (PC1), top left (PC2)
        anchor = (0, 0.45) if pc == 'PC1' else (0, 1)
        ax.legend(loc='center left' if pc == 'PC1' else 'upper left', bbox_to_anchor=anchor,
                  handlelength=1.2, frameon=True, facecolor='white',
                  edgecolor='none', framealpha=0.85, borderpad=0.3)
        ax.grid(True, alpha=0.2)
        ax.set_xlim(0, 1)
    axes[0].set_ylabel('Predicted NMD efficiency')
    for ax in axes:
        ax.set_ylim(global_ymin, global_ymax)
        ax.yaxis.set_major_locator(plt.MaxNLocator(5))
    axes[1].tick_params(axis='y', left=False, labelleft=False)
    fig.get_layout_engine().set(wspace=0.04)

    figstyle.attach_data(fig, {'3g': pd.concat(rows, ignore_index=True)})
    return fig


# ============================================================================
# MAIN
# ============================================================================

def main(
    figure_label: str | None = None,
    figure_number: str | None = None,
    regenerate: bool = False,
):
    """Generate Fig. 3g.

    The curves are always rebuilt from the per-exon NMDetective-AI tables
    (reports/tables/LE): the submitted Fig3g.xlsx stores each curve as printed numpy
    text and the 1,449-position IGSF10 curve is truncated there. Rebuilt curves equal
    the other 11 stored curves exactly. The source data file is only written when
    regenerate is True.
    """
    paths = get_paths(
        script_name=SCRIPT_NAME,
        figure_label=figure_label,
        figure_number=figure_number,
        source_data_ext=".xlsx",
    )

    logger.info("Loading PCA results and extreme examples...")
    extreme_data = process_data()
    if regenerate:
        paths.source_data.parent.mkdir(parents=True, exist_ok=True)
        with pd.ExcelWriter(paths.source_data, engine='openpyxl') as writer:
            for extreme_type, df in extreme_data.items():
                df.to_excel(writer, sheet_name=extreme_type.replace(' ', '_'), index=False)
        logger.info(f"Source data saved to {paths.source_data}")

    fig = plot_extreme_examples(extreme_data)
    pdf = figstyle.save(fig, "Fig3", "g")
    logger.success(f"Fig. 3g saved: {pdf}")


if __name__ == "__main__":
    main()
