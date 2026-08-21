#!/usr/bin/env python3
"""
Manuscript figure: gnomAD NMD Evasion Mechanisms Bar Chart (Fig8c)

This script creates a bar chart showing the breakdown of NMD evasion
mechanisms among rare gnomAD PTCs, with shading based on AI predictions.

Analyzes rare (<0.1% MAF) PTCs from the gnomAD v4.1 database.
"""

import pandas as pd
import matplotlib.pyplot as plt
from loguru import logger

from NMD.config import (
    EVADING_2_TRIGGERING_COLOUR_GRAD,
)
from NMD.analysis.gnomad_classification import (
    AI_CATEGORIES,
    RULE_CATEGORIES,
    gmm_parameter_table,
    load_classified_rare_ptcs,
)
from NMD.manuscript.output import get_paths


# ============================================================================
# CONFIGURATION
# ============================================================================

# Script identity (used for default standalone output filenames)
SCRIPT_NAME = "gnomad_nmd_bar_chart"

# Plot parameters
FIGURE_SIZE = (11, 7)
DPI = 300

# Colors for categories
COLORS = {
    'Evading': EVADING_2_TRIGGERING_COLOUR_GRAD[0],
    'Intermediate': '#bdbdbd',
    'Triggering': EVADING_2_TRIGGERING_COLOUR_GRAD[4],
}


def process_data(source_data_path=None, regenerate=True):
    """
    Process gnomAD data and categorize PTCs by evasion mechanism.

    Args:
        source_data_path: Path to the Excel source data file.
            Used for caching processed results.
        regenerate: If False and source_data_path exists, load
            from cache instead of reprocessing.

    Returns:
        DataFrame with bar chart data
    """
    # Check if output table already exists
    if not regenerate and source_data_path is not None and source_data_path.exists():
        logger.info(f"Loading existing results from {source_data_path}")
        bar_data = pd.read_excel(source_data_path, sheet_name='Rule_AI_CrossTab', engine='openpyxl')
        return bar_data

    variants, classification, exclusion_summary = load_classified_rare_ptcs()
    full_index = pd.MultiIndex.from_product(
        [RULE_CATEGORIES, AI_CATEGORIES],
        names=['rule_category', 'ai_category'],
    )
    bar_data = (
        variants.groupby(['rule_category', 'ai_category'], observed=True)
        .size()
        .reindex(full_index, fill_value=0)
        .rename('count')
        .reset_index()
    )
    bar_data['rule_total'] = bar_data.groupby('rule_category')['count'].transform('sum')
    bar_data['percentage_within_rule'] = 100 * bar_data['count'] / bar_data['rule_total']
    bar_data['percentage_of_all'] = 100 * bar_data['count'] / len(variants)
    bar_data['evading_threshold'] = classification.thresholds[0]
    bar_data['triggering_threshold'] = classification.thresholds[1]

    disagreement_summary = pd.DataFrame(
        [
            {
                'comparison': 'Rule triggering / AI evading',
                'count': (
                    (variants['rule_status'] == 'Triggering')
                    & (variants['ai_category'] == 'Evading')
                ).sum(),
            },
            {
                'comparison': 'Rule evading / AI triggering',
                'count': (
                    (variants['rule_status'] == 'Evading')
                    & (variants['ai_category'] == 'Triggering')
                ).sum(),
            },
        ]
    )

    if source_data_path is not None:
        source_data_path.parent.mkdir(parents=True, exist_ok=True)
        with pd.ExcelWriter(source_data_path, engine='openpyxl') as writer:
            bar_data.to_excel(writer, sheet_name='Rule_AI_CrossTab', index=False)
            disagreement_summary.to_excel(writer, sheet_name='Disagreements', index=False)
            gmm_parameter_table(classification).to_excel(
                writer, sheet_name='GMM_Parameters', index=False
            )
            exclusion_summary.to_excel(
                writer, sheet_name='Transcript_Eligibility', index=False
            )
        logger.info(f"Results saved to {source_data_path}")
    
    return bar_data


# ============================================================================
# PLOTTING FUNCTIONS
# ============================================================================

def plot_from_table(df):
    """
    Create bar chart visualization of NMD evasion mechanisms.
    
    Args:
        df: DataFrame with evasion category counts
    """
    logger.info("Creating figure...")
    
    fig, ax = plt.subplots(1, 1, figsize=FIGURE_SIZE)
    percentages = (
        df.pivot(index='rule_category', columns='ai_category', values='percentage_within_rule')
        .reindex(index=RULE_CATEGORIES, columns=AI_CATEGORIES, fill_value=0)
    )
    totals = df.groupby('rule_category', observed=True)['rule_total'].first().reindex(RULE_CATEGORIES)
    evading_threshold = df['evading_threshold'].iloc[0]
    triggering_threshold = df['triggering_threshold'].iloc[0]
    legend_labels = {
        'Evading': f'Evading (≤ {evading_threshold:.2f})',
        'Intermediate': (
            f'Intermediate ({evading_threshold:.2f} to {triggering_threshold:.2f})'
        ),
        'Triggering': f'Triggering (≥ {triggering_threshold:.2f})',
    }
    y_positions = range(len(percentages))
    left = pd.Series(0, index=percentages.index, dtype=float)
    for ai_category in AI_CATEGORIES:
        values = percentages[ai_category]
        ax.barh(
            y_positions,
            values,
            left=left,
            color=COLORS[ai_category],
            label=legend_labels[ai_category],
        )
        for row_index, (start, value) in enumerate(zip(left, values)):
            if value >= 4:
                ax.text(
                    start + value / 2,
                    row_index,
                    f'{value:.1f}%',
                    ha='center',
                    va='center',
                    fontsize=11,
                )
        left = left + values

    category_labels = {
        'Start-proximal': 'Start-proximal\n(≤150 nt)',
        'Last exon': 'Last coding exon',
        '55-nt rule': '55-nt rule',
        'Long exon': 'Long exon\n(>400 nt)',
        'Rule triggering': 'Rule triggering',
    }

    labels = [
        f"{category_labels.get(category, category)}\n(n={int(totals[category]):,})"
        for category in percentages.index
    ]
    ax.set_yticks(list(y_positions))
    ax.set_yticklabels(labels, fontsize=15)
    ax.set_xlabel('NMDetective-AI classification within rule category (%)', fontsize=16, fontweight='bold')
    ax.set_xlim(0, 100)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.12), ncol=3, fontsize=13, frameon=False)
    ax.set_title('NMD evasion mechanism', fontsize=16, fontweight='bold', pad=55)
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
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
    """Generate gnomAD NMD evasion mechanisms bar chart (Fig7c).

    Args:
        figure_label: Panel label (e.g. "Fig8c") when called from the
            manuscript app.  *None* → standalone mode.
        figure_number: Figure number (e.g. "Fig8") when called from the
            manuscript app.
        regenerate: If *False* and source data already exists, skip the
            data-processing step and plot directly from the saved table.
    """
    paths = get_paths(
        script_name=SCRIPT_NAME,
        figure_label=figure_label,
        figure_number=figure_number,
        source_data_ext=".xlsx",
    )

    # Process data (or load if already exists)
    df = process_data(
        source_data_path=paths.source_data,
        regenerate=regenerate,
    )

    # Create and save figure
    logger.info("Generating figure...")
    fig = plot_from_table(df)
    fig.savefig(paths.figure_png, dpi=DPI, bbox_inches='tight')
    fig.savefig(paths.figure_pdf, bbox_inches='tight')
    logger.info(f"Figure saved to {paths.figure_png}")
    plt.close(fig)

    logger.success("gnomAD NMD evasion mechanisms bar chart complete!")


if __name__ == "__main__":
    main()
