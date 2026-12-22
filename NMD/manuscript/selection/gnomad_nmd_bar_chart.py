#!/usr/bin/env python3
"""
Manuscript figure: gnomAD NMD Evasion Mechanisms Bar Chart (Fig6c)

This script creates a bar chart showing the breakdown of NMD evasion
mechanisms among rare gnomAD PTCs, with shading based on AI predictions.

Analyzes rare (<0.1% MAF) PTCs from the gnomAD v4.1 database.
"""

import numpy as np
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
from NMD.manuscript import figstyle
from NMD.manuscript.output import get_paths


# ============================================================================
# CONFIGURATION
# ============================================================================

# Script identity (used for default standalone output filenames)
SCRIPT_NAME = "gnomad_nmd_bar_chart"

# Plot parameters
FIGURE_SIZE = (15, 7)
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
    """Fig. 6c: NMDetective-AI class of rare gnomAD PTCs within each positional-rule category."""
    fig, ax = figstyle.figure("Fig6", "c")
    percentages = (
        df.pivot(index='rule_category', columns='ai_category', values='percentage_within_rule')
        .reindex(index=RULE_CATEGORIES, columns=AI_CATEGORIES, fill_value=0)
    )
    counts = (
        df.pivot(index='rule_category', columns='ai_category', values='count')
        .reindex(index=RULE_CATEGORIES, columns=AI_CATEGORIES, fill_value=0)
    )
    totals = df.groupby('rule_category', observed=True)['rule_total'].first().reindex(RULE_CATEGORIES)
    evading_threshold = df['evading_threshold'].iloc[0]
    triggering_threshold = df['triggering_threshold'].iloc[0]
    fmt = lambda v: f"{v:.2f}".replace("-", "\u2212")
    legend_labels = {
        'Evading': f'Evading (\u2264 {fmt(evading_threshold)})',
        'Intermediate': f'Intermediate ({fmt(evading_threshold)} to {fmt(triggering_threshold)})',
        'Triggering': f'Triggering (\u2265 {fmt(triggering_threshold)})',
    }
    y_positions = np.arange(len(percentages))
    left = np.zeros(len(percentages))
    for ai_category in AI_CATEGORIES:
        values = percentages[ai_category].to_numpy()
        ax.barh(y_positions, values, left=left, height=0.7, color=COLORS[ai_category],
                label=legend_labels[ai_category], linewidth=0)
        for row_index, (start, value) in enumerate(zip(left, values)):
            if value >= 5:  # narrower segments are too short for a label (values in Source Data)
                ax.text(start + value / 2, row_index, f'{value:.1f}%', ha='center', va='center',
                        fontsize=figstyle.SMALL_PT, color='white' if ai_category == 'Triggering' else 'black')
        left = left + values

    category_labels = {
        'Start-proximal': 'Start-proximal (\u2264150 nt)',
        'Last exon': 'Last coding exon',
        '55-nt rule': '55-nt rule',
        'Long exon': 'Long exon (>400 nt)',
        'Rule triggering': 'Rule triggering',
    }
    ax.set_yticks(y_positions,
                  [f"{category_labels.get(c, c)}\n(n = {int(totals[c]):,})" for c in percentages.index])
    ax.set_xlabel('NMDetective-AI class within rule category (%)')
    ax.set_xlim(0, 100)
    ax.set_ylim(len(percentages) - 0.5, -0.5)
    fig.legend(loc='outside upper center', ncol=3, handlelength=1.0, columnspacing=1.0)

    table = df[['rule_category', 'ai_category', 'count', 'rule_total', 'percentage_within_rule']].rename(columns={
        'rule_category': 'rule category', 'ai_category': 'NMDetective-AI class', 'count': 'PTCs',
        'rule_total': 'PTCs in rule category', 'percentage_within_rule': 'percent of rule category'})
    thresholds = pd.DataFrame([{'evading threshold (<=)': evading_threshold,
                                'triggering threshold (>=)': triggering_threshold}])
    figstyle.attach_data(fig, {'6c': table, '6c thresholds': thresholds})
    return fig


# ============================================================================
# MAIN FUNCTION
# ============================================================================

def main(
    figure_label: str | None = None,
    figure_number: str | None = None,
    regenerate: bool = False,
):
    """Generate Fig. 6c (the source data file is only written when regenerate is True)."""
    paths = get_paths(
        script_name=SCRIPT_NAME,
        figure_label=figure_label or "Fig6c",
        figure_number=figure_number or "Fig6",
        source_data_ext=".xlsx",
    )
    df = process_data(source_data_path=paths.source_data, regenerate=regenerate)
    fig = plot_from_table(df)
    pdf = figstyle.save(fig, "Fig6", "c")
    logger.success(f"Fig. 6c saved: {pdf}")


if __name__ == "__main__":
    main()
