#!/usr/bin/env python3
"""
Manuscript figure Fig4c: Penultimate exon fit quality histogram

Horizontal histogram showing distribution of R² values from sigmoid curve fits
across all genes, with highlighted genes marked by dashed lines.
"""

import numpy as np
import pandas as pd
from loguru import logger
from pathlib import Path

from NMD.config import (
    MANUSCRIPT_TABLES_DIR,
    COLOURS,
    CONTRASTING_3_COLOURS,
)
from NMD.manuscript import figstyle
from NMD.manuscript.output import get_paths

# ============================================================================
# CONFIGURATION
# ============================================================================

# Input paths (from supplementary analysis)
SUPPL_TABLE = MANUSCRIPT_TABLES_DIR / "penultimate_exon_fits.csv"

# Highlighted genes to mark with dashed lines
HIGHLIGHTED_GENES = ["PTEN", "TP53", "BRCA2"]

GENE_COLORS = {
    "PTEN": CONTRASTING_3_COLOURS[2],  # Dark blue
    "TP53": COLOURS[1],  # Yellow/gold
    "BRCA2": COLOURS[0],  # Orange
}

# Plot parameters
BINS = 500
HIST_COLOR = COLOURS[0]  # Orange
HIGHLIGHT_COLOR = COLOURS[2]  # Pink/red

# ============================================================================
# FUNCTIONS
# ============================================================================

def load_fit_data():
    """
    Load 4PL fit parameters from supplementary analysis.
    
    Returns:
        DataFrame with fitted parameters including R² values
    """
    if not SUPPL_TABLE.exists():
        logger.error(f"Fit data not found: {SUPPL_TABLE}")
        logger.error("Please run penultimate_exon_genome_wide.py first to generate the data.")
        raise FileNotFoundError(f"Missing required file: {SUPPL_TABLE}")
    
    logger.info(f"Loading fit data from {SUPPL_TABLE}")
    df = pd.read_csv(SUPPL_TABLE)
    
    logger.info(f"Loaded {len(df)} transcripts with fit data")
    return df


def plot_r2_histogram(df, highlighted_genes):
    """
    Horizontal histogram of per-gene 4PL fit R², with highlighted genes as dashed lines.

    Args:
        df: DataFrame with 'r2' and 'gene_name' columns
        highlighted_genes: List of gene names to highlight with dashed lines

    Returns:
        matplotlib figure and dict with data for export
    """
    fig, ax = figstyle.figure("Fig2", "f")
    r2_values = df['r2'].dropna()
    counts, bins, _ = ax.hist(
        r2_values, bins=BINS, orientation='horizontal', color=HIST_COLOR, alpha=0.7,
        edgecolor='black', linewidth=0.1,
    )

    gene_r2_values = {}
    for gene in highlighted_genes:
        gene_data = df[df['gene_name'] == gene]
        if len(gene_data) == 0:
            logger.warning(f"Gene {gene} not found in fit data")
            continue
        r2_val = gene_data['r2'].iloc[0]
        gene_r2_values[gene] = r2_val
        ax.axhline(r2_val, color=GENE_COLORS.get(gene, HIGHLIGHT_COLOR), linestyle='--', linewidth=0.8,
                   alpha=0.8, label=f'{gene} ({r2_val:.3f})')

    median_r2 = r2_values.median()
    ax.axhline(median_r2, color='black', linestyle=':', linewidth=0.7, alpha=0.6,
               label=f'Median ({median_r2:.3f})')

    ax.set_ylabel('R² of 4PL curve fit')
    ax.set_xlabel('Number of genes')
    ax.set_ylim(0.7, 1)
    ax.legend(loc='lower right', title='R²', framealpha=0.9, frameon=True, edgecolor='0.8',
              fancybox=False, handlelength=1.6)
    ax.grid(True, alpha=0.3, axis='both')

    n = len(r2_values)
    stats_text = (
        f'n = {n:,} genes\n'
        f'Mean: {r2_values.mean():.3f}\n'
        f'Median: {median_r2:.3f}\n'
        f'R² ≥ 0.7: {(r2_values >= 0.7).sum():,} ({100 * (r2_values >= 0.7).sum() / n:.1f}%)\n'
        f'R² ≥ 0.9: {(r2_values >= 0.9).sum():,} ({100 * (r2_values >= 0.9).sum() / n:.1f}%)'
    )
    ax.text(0.97, 0.80, stats_text, transform=ax.transAxes, va='top', ha='right',
            fontsize=figstyle.SMALL_PT,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9, edgecolor='0.8', linewidth=0.5))

    genes = df.loc[df['r2'].notna(), ['gene_name', 'transcript_id', 'r2']].rename(
        columns={'gene_name': 'Gene', 'transcript_id': 'Transcript', 'r2': 'R² of 4PL fit'})
    genes['Highlighted (dashed line)'] = genes['Gene'].isin(gene_r2_values)
    printed = pd.DataFrame([
        {'Quantity': 'n genes', 'Value': n},
        {'Quantity': 'Mean R²', 'Value': r2_values.mean()},
        {'Quantity': 'Median R² (dotted line)', 'Value': median_r2},
        {'Quantity': 'Genes with R² ≥ 0.7', 'Value': int((r2_values >= 0.7).sum())},
        {'Quantity': 'Genes with R² ≥ 0.9', 'Value': int((r2_values >= 0.9).sum())},
        {'Quantity': f'Histogram bins (0-1)', 'Value': BINS},
        {'Quantity': 'Axis range shown (R²)', 'Value': '0.7-1.0; statistics use all genes'},
    ])
    figstyle.attach_data(fig, {'2f': genes, '2f statistics': printed})

    bin_centers = (bins[:-1] + bins[1:]) / 2
    export_data = pd.DataFrame({'r2_bin_center': bin_centers, 'count': counts})
    highlight_df = pd.DataFrame([{'gene': gene, 'r2': r2} for gene, r2 in gene_r2_values.items()])
    return fig, {'histogram': export_data, 'highlighted_genes': highlight_df}


def main(
    figure_label: str = "c",
    figure_number: str = "Fig4",
    regenerate: bool = False,
):
    """
    Main function to generate Fig4c.
    
    Args:
        figure_label: Panel label (default: "c")
        figure_number: Figure number (default: "Fig4")
        regenerate: Force regeneration of source data
    """
    # Get output paths
    paths = get_paths(
        script_name="penultimate_exon_fit_quality",
        figure_label=figure_label,
        figure_number=figure_number,
        source_data_ext=".xlsx",
    )
    
    # Check if we need to regenerate
    if not regenerate and paths.source_data.exists() and figstyle.panel_path("Fig2", "f").exists():
        logger.info(f"Output files already exist. Skipping regeneration.")
        logger.info(f"  Figure: {paths.figure_png}")
        logger.info(f"  Data: {paths.source_data}")
        logger.info("Use --regenerate to force regeneration.")
        return
    
    # Load fit data
    logger.info("Loading penultimate exon fit data...")
    df = load_fit_data()
    
    # Generate plot
    logger.info("Creating R² histogram...")
    fig, data = plot_r2_histogram(df, HIGHLIGHTED_GENES)
    
    # Save figure
    pdf = figstyle.save(fig, "Fig2", "f")
    logger.info(f"PDF saved: {pdf}")
    
    # Save source data
    paths.source_data.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(paths.source_data, engine='openpyxl') as writer:
        data['histogram'].to_excel(writer, sheet_name='r2_histogram', index=False)
        data['highlighted_genes'].to_excel(writer, sheet_name='highlighted_genes', index=False)
    
    logger.info(f"Source data saved: {paths.source_data}")
    logger.success(f"Fig{figure_number}{figure_label} completed successfully!")


if __name__ == "__main__":
    main()
