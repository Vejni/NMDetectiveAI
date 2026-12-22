#!/usr/bin/env python3
"""
Manuscript figure: gnomAD Rare PTC NMD Status Pie Charts (Fig8b)

This script creates two pie charts showing:
1. Rule-based NMD status (triggering vs evading)
2. AI-predicted NMD status (triggering vs evading vs intermediate)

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
    gmm_parameter_table,
    load_classified_rare_ptcs,
)
from NMD.manuscript import figstyle
from NMD.manuscript.output import get_paths


# ============================================================================
# CONFIGURATION
# ============================================================================

# Script identity (used for default standalone output filenames)
SCRIPT_NAME = "gnomad_nmd_pie_charts"

# Plot parameters
FIGURE_SIZE = (10, 5)
DPI = 300

# Colors for categories
COLORS = {
    'NMD_triggering': EVADING_2_TRIGGERING_COLOUR_GRAD[4],  # '#fb731d' - orange
    'NMD_evading': EVADING_2_TRIGGERING_COLOUR_GRAD[0],  # '#ff9e9d' - pink
    'Intermediate': '#7f7f7f',  # gray
}
INTERMEDIATE_COLOR = '#bdbdbd'  # as in 6c-d


def process_data(source_data_path=None, regenerate=True):
    """
    Process gnomAD data and categorize PTCs.

    Args:
        source_data_path: Path to the Excel source data file.
            Used for caching processed results.
        regenerate: If False and source_data_path exists, load
            from cache instead of reprocessing.

    Returns:
        Tuple of (rule_based_data, ai_based_data) DataFrames
    """
    # Check if output table already exists
    if not regenerate and source_data_path is not None and source_data_path.exists():
        logger.info(f"Loading existing results from {source_data_path}")
        rule_data = pd.read_excel(source_data_path, sheet_name='Rule_Based_Pie', engine='openpyxl')
        try:
            ai_data = pd.read_excel(source_data_path, sheet_name='AI_Based_Pie', engine='openpyxl')
        except:
            ai_data = None
        return rule_data, ai_data
    
    logger.info("Starting final-pipeline gnomAD classification...")
    variants, classification, exclusion_summary = load_classified_rare_ptcs()
    n_triggering = (variants['rule_status'] == 'Triggering').sum()
    n_evading = (variants['rule_status'] == 'Evading').sum()
    total_ptcs = len(variants)
    
    logger.info(f"\nRule-based categorization:")
    logger.info(f"  Total rare PTCs: {total_ptcs}")
    logger.info(f"  NMD triggering: {n_triggering} ({n_triggering/total_ptcs*100:.1f}%)")
    logger.info(f"  NMD evading: {n_evading} ({n_evading/total_ptcs*100:.1f}%)")
    
    # Create rule-based pie data
    rule_data = pd.DataFrame([
        {'category': 'NMD_triggering', 'count': n_triggering},
        {'category': 'NMD_evading', 'count': n_evading}
    ])
    
    pred_counts = variants['ai_category'].value_counts()
    ai_data = pd.DataFrame(
        {
            'category': AI_CATEGORIES,
            'count': [pred_counts.get(category, 0) for category in AI_CATEGORIES],
        }
    )
    logger.info("\nAI-based categorization:")
    for row in ai_data.itertuples(index=False):
        logger.info(f"  {row.category}: {row.count} ({row.count / total_ptcs * 100:.1f}%)")
    
    # Save detailed results as XLSX with sheets per pie chart
    if source_data_path is not None:
        source_data_path.parent.mkdir(parents=True, exist_ok=True)
        with pd.ExcelWriter(source_data_path, engine='openpyxl') as writer:
            rule_data.to_excel(writer, sheet_name='Rule_Based_Pie', index=False)
            if ai_data is not None:
                ai_data.to_excel(writer, sheet_name='AI_Based_Pie', index=False)
            gmm_parameter_table(classification).to_excel(
                writer, sheet_name='GMM_Parameters', index=False
            )
            exclusion_summary.to_excel(
                writer, sheet_name='Transcript_Eligibility', index=False
            )
        logger.info(f"Results saved to {source_data_path}")
    
    return rule_data, ai_data


# ============================================================================
# PLOTTING FUNCTIONS
# ============================================================================

def plot_from_table(rule_data, ai_data):
    """Fig. 6b: share of rare gnomAD PTCs called NMD-triggering or NMD-evading by the positional
    rules (left) and by NMDetective-AI with the 6a thresholds (right)."""
    fig, (ax1, ax2) = figstyle.figure("Fig6", "b", ncols=2)
    colors = {"Triggering": COLORS["NMD_triggering"], "Evading": COLORS["NMD_evading"],
              "Intermediate": INTERMEDIATE_COLOR}
    rule = rule_data.set_index("category")["count"].rename(
        {"NMD_triggering": "Triggering", "NMD_evading": "Evading"}).reindex(["Triggering", "Evading"])
    ai = ai_data.set_index("category")["count"].reindex(["Triggering", "Evading", "Intermediate"])
    for ax, counts, title in ((ax1, rule, "Positional rules"), (ax2, ai, "NMDetective-AI")):
        total = counts.sum()
        labels = [f"{k}\n{v:,}\n({v / total * 100:.1f}%)" for k, v in counts.items()]
        _, texts = ax.pie(counts.values, labels=labels, colors=[colors[k] for k in counts.index],
                          startangle=90, counterclock=True, radius=1.0, labeldistance=0.55,
                          wedgeprops=dict(linewidth=0.5, edgecolor="white"),
                          textprops=dict(fontsize=figstyle.SMALL_PT, ha="center"))
        for text, category in zip(texts, counts.index):
            text.set_color("white" if category == "Triggering" else "black")
        ax.set_title(f"{title}\n(n = {total:,})", fontsize=figstyle.BASE_PT, pad=2)
        ax.set_aspect("equal")

    table = pd.concat([
        pd.DataFrame({"classification": "positional rules", "category": rule.index, "PTCs": rule.values}),
        pd.DataFrame({"classification": "NMDetective-AI", "category": ai.index, "PTCs": ai.values}),
    ], ignore_index=True)
    table["percent of classification"] = 100 * table["PTCs"] / table.groupby("classification")["PTCs"].transform("sum")
    figstyle.attach_data(fig, {"6b": table})
    return fig


# ============================================================================
# MAIN FUNCTION
# ============================================================================

def main(
    figure_label: str | None = None,
    figure_number: str | None = None,
    regenerate: bool = False,
):
    """Generate Fig. 6b (the source data file is only written when regenerate is True)."""
    paths = get_paths(
        script_name=SCRIPT_NAME,
        figure_label=figure_label or "Fig6b",
        figure_number=figure_number or "Fig6",
        source_data_ext=".xlsx",
    )
    rule_data, ai_data = process_data(source_data_path=paths.source_data, regenerate=regenerate)
    fig = plot_from_table(rule_data, ai_data)
    pdf = figstyle.save(fig, "Fig6", "b")
    logger.success(f"Fig. 6b saved: {pdf}")


if __name__ == "__main__":
    main()
