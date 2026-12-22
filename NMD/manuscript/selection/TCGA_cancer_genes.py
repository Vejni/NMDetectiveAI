"""
TCGA cancer gene NMD triggering/evading ratio analysis.

Similar to gnomad_disease_genes.py but for TCGA somatic variants in cancer genes.
For each gene this script fits a 2x2 table:

    |            | NMD-triggering region | NMD-evading region |
    |------------|----------------------|-------------------|
    | PTCs       | n_trig                | n_evad            |
    | Synonymous | n_syn_trig           | n_syn_evad        |

The odds ratio (OR) = (n_trig / n_syn_trig) / (n_evad / n_syn_evad)
and its 95% CI are estimated via the Wald method on log(OR):
    SE = sqrt(1/a + 1/b + 1/c + 1/d)  (Haldane 0.5 pseudocount on each cell)
A two-sided Z-test yields the p-value.

Requires preprocessed data:
    - data/processed/selection/stopgain_variants_annotated_annotated_annotated.tsv (nonsense variants)
    - data/interim/selection/synonymous_variants_annotated.tsv (synonymous variants)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from loguru import logger
from scipy import stats as scipy_stats

from NMD.config import PROCESSED_DATA_DIR, INTERIM_DATA_DIR, RAW_DATA_DIR, TABLES_DIR
from NMD.manuscript import figstyle
from NMD.manuscript.output import get_paths
from NMD.manuscript.selection.TCGA_TSG_OG import (
    classify_nmd_regions,
    fit_per_gene_gmm_thresholds,
)

SCRIPT_NAME = "TCGA_cancer_genes"


# Configuration
USE_AI_PREDICTIONS = True  # If True, use AI predictions; if False, use rule-based

# Number of top genes to show for each category (selected by p-value)
TOP_N = 3

# CI level for Wald confidence intervals
CI_LEVEL = 0.95

# FDR threshold for gene selection
FDR_THRESHOLD = 0.05

# Paths
STOPGAIN_FILE = PROCESSED_DATA_DIR / "selection" / "stopgain_variants_annotated_annotated_annotated.tsv"
SYNONYMOUS_FILE = INTERIM_DATA_DIR / "selection" / "synonymous_variants_annotated.tsv"
GENE_MAP_FILE = RAW_DATA_DIR / "annotations" / "ensembl_v88_gene_transcript_genesymbol.txt"
CANCER_GENES_FILE = RAW_DATA_DIR / "annotations" / "cancer_genes.csv"
FULL_TABLE = TABLES_DIR / "selection" / "tcga_cancer_gene_nmd_ratio.csv"

# Minimum unique variants to include gene
MIN_PTC = 3      # Minimum unique PTC variants (lower for TCGA since fewer samples)
MIN_SYN = 3      # Minimum unique synonymous variants
MAX_SYN_VARS = 500 # if a gene has more drop it

EVADING_NOMINAL_COLOR    = '#ffc8c8'   # nominal only – pale pink
EVADING_FDR_COLOR        = '#ff9e9d'   # FDR-passing – stronger pink/red

TRIGGERING_NOMINAL_COLOR  = '#d6f3ff'  # nominal only – pale blue
TRIGGERING_FDR_COLOR      = '#022778'  # FDR-passing – deep navy

NON_SIG_COLOR = '#d4d4d4'

def load_cancer_genes() -> tuple[list, list, pd.DataFrame]:
    """Load cancer gene annotations (oncogenes and tumor suppressors only)."""
    logger.info(f"Loading cancer genes from {CANCER_GENES_FILE}")
    
    # Load gene mapping
    gene_map = pd.read_csv(GENE_MAP_FILE, sep="\t", header=0)
    gene_map = gene_map[["gene_id", "gene_name"]].drop_duplicates()
    
    # Load cancer genes
    cgc = pd.read_csv(CANCER_GENES_FILE)
    cgc = cgc[(cgc.cancer_gene == "common mutational cancer driver") | 
              (cgc.cancer_gene == "rare mutational cancer driver")]
    
    oncogenes = cgc[cgc.role == "OG"].Gene.tolist()
    tumor_suppressors = cgc[cgc.role == "TSG"].Gene.tolist()
    
    logger.info(f"Loaded {len(oncogenes)} oncogenes, {len(tumor_suppressors)} tumor suppressors")
    
    return oncogenes, tumor_suppressors, gene_map


def load_stopgain_variants() -> pd.DataFrame:
    """Load stop-gained variants with NMD annotations."""
    logger.info(f"Loading stop-gained variants from {STOPGAIN_FILE}")
    df = pd.read_csv(STOPGAIN_FILE, sep='\t', low_memory=False)
    logger.info(f"Loaded {len(df)} stop-gained variants")
    return df


def load_synonymous_variants() -> pd.DataFrame:
    """Load synonymous variants."""
    logger.info(f"Loading synonymous variants from {SYNONYMOUS_FILE}")
    df = pd.read_csv(SYNONYMOUS_FILE, sep='\t', low_memory=False)
    logger.info(f"Loaded {len(df)} synonymous variants")
    return df


def calculate_nmd_ratios(stopgain_df: pd.DataFrame,
                         synonymous_df: pd.DataFrame,
                         cancer_genes: set,
                         use_ai: bool = False,
                         gene_thresholds: dict | None = None,
                         min_ptc: int = 3,
                         min_syn: int = 3,
                         ci_level: float = 0.95) -> pd.DataFrame:
    """Calculate NMD triggering/evading log OR for each cancer gene using a 2x2 Wald approach.

    Args:
        stopgain_df: DataFrame with stop-gained variants.
        synonymous_df: DataFrame with synonymous variants.
        cancer_genes: Set of cancer gene symbols to analyze.
        use_ai: If True, apply AI-based concordance filter.
        gene_thresholds: Per-gene two-component GMM boundaries. Only used when
            ``use_ai=True``.
        min_ptc: Minimum unique PTC variants to include gene.
        min_syn: Minimum unique synonymous variants in each region to include gene.
        ci_level: Confidence level for Wald CI.

    Returns:
        DataFrame with gene-level statistics, log OR, Wald CI, and p-value.
    """
    # Classify regions
    logger.info("Classifying NMD regions...")
    stopgain_df = classify_nmd_regions(
        stopgain_df,
        use_concordance_filter=use_ai,
        gene_thresholds=gene_thresholds,
    )
    synonymous_df = classify_nmd_regions(synonymous_df)
    
    logger.info(f"Stop-gained NMD region distribution:")
    logger.info(f"\n{stopgain_df['nmd_region'].value_counts()}")
    logger.info(f"Synonymous NMD region distribution:")
    logger.info(f"\n{synonymous_df['nmd_region'].value_counts()}")
    
    # Filter for cancer genes only
    stopgain_df = stopgain_df[stopgain_df['gene_name'].isin(cancer_genes)].copy()
    synonymous_df = synonymous_df[synonymous_df['gene_name'].isin(cancer_genes)].copy()
    
    logger.info(f"After filtering for cancer genes: {len(stopgain_df)} stop-gained, {len(synonymous_df)} synonymous variants")
    
    # Count stop-gained by gene and region
    ptc_counts = stopgain_df.groupby(['gene_name', 'nmd_region']).size().unstack(fill_value=0)
    ptc_counts = ptc_counts.reset_index()
    ptc_counts.columns.name = None
    
    # Count synonymous by gene and region
    syn_counts = synonymous_df.groupby(['gene_name', 'nmd_region']).size().unstack(fill_value=0)
    syn_counts = syn_counts.reset_index()
    syn_counts.columns.name = None
    
    # Ensure required columns exist
    for df_tmp in [ptc_counts, syn_counts]:
        for col in ['NMD_triggering', 'NMD_evading']:
            if col not in df_tmp.columns:
                df_tmp[col] = 0
    
    # Merge PTC and synonymous counts
    stats = ptc_counts[['gene_name', 'NMD_triggering', 'NMD_evading']].copy()
    stats.columns = ['gene_symbol', 'n_ptc_triggering', 'n_ptc_evading']
    
    syn_merge = syn_counts[['gene_name', 'NMD_triggering', 'NMD_evading']].copy()
    syn_merge.columns = ['gene_symbol', 'n_syn_triggering', 'n_syn_evading']
    
    stats = stats.merge(syn_merge, on='gene_symbol', how='outer').fillna(0)
    
    # Calculate total variants
    stats['n_variants'] = stats['n_ptc_triggering'] + stats['n_ptc_evading']
    
    logger.info(f"Calculated statistics for {len(stats)} genes")
    
    # Filter by minimum variant counts
    genes_before = len(stats)
    stats = stats[stats['n_variants'] >= min_ptc].copy()
    genes_after = len(stats)
    logger.info(f"Filtered genes with < {min_ptc} unique PTC variants: {genes_before - genes_after} removed, {genes_after} remaining")
    
    genes_before = len(stats)
    stats = stats[(stats['n_syn_triggering'] >= min_syn) &
                  (stats['n_syn_evading'] >= min_syn)].copy()
    genes_after = len(stats)
    logger.info(f"Filtered genes with < {min_syn} synonymous variants in either region: {genes_before - genes_after} removed, {genes_after} remaining")
    
    # Wald method on the 2x2 table per gene
    # Haldane-Anscombe pseudocount of 0.5 to handle zeros
    pseudocount = 0.5
    a = stats['n_ptc_triggering'] + pseudocount
    b = stats['n_ptc_evading'] + pseudocount
    c = stats['n_syn_triggering'] + pseudocount
    d = stats['n_syn_evading'] + pseudocount
    
    stats['log_odds'] = np.log(a / c) - np.log(b / d)
    stats['se_log_or'] = np.sqrt(1/a + 1/b + 1/c + 1/d)
    
    z_crit = scipy_stats.norm.ppf(1 - (1 - ci_level) / 2)
    stats['ci_lower'] = stats['log_odds'] - z_crit * stats['se_log_or']
    stats['ci_upper'] = stats['log_odds'] + z_crit * stats['se_log_or']
    
    stats['z_score'] = stats['log_odds'] / stats['se_log_or']
    stats['p_value'] = 2 * scipy_stats.norm.sf(np.abs(stats['z_score']))
    
    # Benjamini-Hochberg FDR correction
    p_vals = stats['p_value'].values
    n = len(p_vals)
    if n > 0:
        order = np.argsort(p_vals)
        ranks = np.argsort(np.argsort(p_vals)) + 1  # 1-based ranks
        fdr_sorted = p_vals * n / ranks
        # Enforce monotonicity
        fdr_ordered = fdr_sorted[order]
        for i in range(n - 2, -1, -1):
            fdr_ordered[i] = min(fdr_ordered[i], fdr_ordered[i + 1])
        fdr_corrected = np.empty(n)
        fdr_corrected[order] = fdr_ordered
        stats['p_value_fdr'] = np.minimum(fdr_corrected, 1.0)
    else:
        stats['p_value_fdr'] = np.nan
    
    logger.info(f"Calculated Wald log OR with {int(ci_level*100)}% CI and Z-test p-values")
    logger.info(f"  Median log OR: {stats['log_odds'].median():.4f}")
    logger.info(f"  Genes with p < 0.05: {(stats['p_value'] < 0.05).sum()}")
    logger.info(f"  Genes with FDR < {FDR_THRESHOLD}: {(stats['p_value_fdr'] < FDR_THRESHOLD).sum()}")
    
    return stats


def select_top_genes(stats: pd.DataFrame, top_n: int | None, fdr_threshold: float = 0.05) -> list:
    """
    Select genes to plot: from those passing FDR, take top N most significant
    evading-enriched and top N most significant triggering-enriched.
    
    Args:
        stats: DataFrame with gene statistics
        top_n: Number of top genes per direction
        fdr_threshold: FDR threshold for inclusion
        
    Returns:
        List of gene symbols to plot
    """
    sig = stats[stats['p_value_fdr'] < fdr_threshold]
    logger.info(f"Genes passing FDR < {fdr_threshold}: {len(sig)} "
                f"({(sig['log_odds'] > 0).sum()} triggering-enriched, "
                f"{(sig['log_odds'] < 0).sum()} evading-enriched)")

    # If top_n is None, return all genes that pass FDR (preserve ordering later in plotting)
    if top_n is None:
        selected_genes = sig['gene_symbol'].tolist()
        logger.info(f"Selecting all {len(selected_genes)} FDR-passing genes for plotting")
        return selected_genes

    # Otherwise keep previous behaviour: top N per direction by p-value
    evading_stats = sig[sig['log_odds'] < 0].sort_values('p_value')
    triggering_stats = sig[sig['log_odds'] > 0].sort_values('p_value')

    top_evading = evading_stats.head(top_n)['gene_symbol'].tolist()
    top_triggering = triggering_stats.head(top_n)['gene_symbol'].tolist()

    selected_genes = list(set(top_evading + top_triggering))

    logger.info(f"Selected {len(selected_genes)} genes to plot:")
    logger.info(f"  Top {top_n} evading-enriched (by p-value): {top_evading}")
    logger.info(f"  Top {top_n} triggering-enriched (by p-value): {top_triggering}")

    return selected_genes


def plot_barplot(stats: pd.DataFrame, genes_to_plot: list):
    """Fig. 6h: per-gene ln OR (Wald, 95% CI) of NMD-triggering vs NMD-evading somatic PTCs in TCGA,
    normalised by synonymous variants, for tumour suppressor genes with nominal P < 0.05; FDR-significant
    genes (BH q < 0.05) coloured by direction and marked with *."""
    plot_data = stats[stats['gene_symbol'].isin(genes_to_plot)].copy()
    plot_data = plot_data[plot_data['gene_symbol'] != 'MUC4']
    plot_data = plot_data.sort_values('log_odds', ascending=True).reset_index(drop=True)
    plot_data['fdr_sig'] = plot_data['p_value_fdr'] < FDR_THRESHOLD

    fig, ax = figstyle.figure("Fig6", "h")
    for i, row in plot_data.iterrows():
        if row['fdr_sig']:
            color = TRIGGERING_FDR_COLOR if row['log_odds'] > 0 else EVADING_FDR_COLOR
            kw = dict(markersize=2.6, elinewidth=0.7, alpha=1.0, zorder=3)
        else:
            color, kw = NON_SIG_COLOR, dict(markersize=1.8, elinewidth=0.5, alpha=1.0, zorder=1)
        ax.errorbar(i, row['log_odds'], yerr=[[row['log_odds'] - row['ci_lower']], [row['ci_upper'] - row['log_odds']]],
                    fmt='o', color=color, capsize=0, **kw)
    ax.axhline(0, color='gray', linestyle='--', linewidth=figstyle.LINE_PT, zorder=0)
    ax.set_xticks(range(len(plot_data)),
                  [f"{g}*" if sig else g for g, sig in zip(plot_data['gene_symbol'], plot_data['fdr_sig'])],
                  rotation=90, fontsize=figstyle.SMALL_PT)
    for tick, sig in zip(ax.get_xticklabels(), plot_data['fdr_sig']):
        tick.set_fontstyle('italic')
        if sig:
            tick.set_fontweight('bold')
    ax.tick_params(axis='x', length=1.5, pad=1)
    ax.set_xlim(-0.7, len(plot_data) - 0.3)
    ax.set_ylabel('ln OR, NMD-triggering\nvs NMD-evading PTCs')

    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker='o', linestyle='none', color=EVADING_FDR_COLOR, markersize=2.6,
                      label='NMD-evading enriched (FDR < 0.05)'),
               Line2D([], [], marker='o', linestyle='none', color=TRIGGERING_FDR_COLOR, markersize=2.6,
                      label='NMD-triggering enriched (FDR < 0.05)'),
               Line2D([], [], marker='o', linestyle='none', color=NON_SIG_COLOR, markersize=1.8,
                      label='P < 0.05, FDR \u2265 0.05')]
    ax.legend(handles=handles, loc='upper left', handletextpad=0.2, borderaxespad=0.2)

    sheet = plot_data[['gene_symbol', 'n_variants', 'n_ptc_triggering', 'n_ptc_evading', 'n_syn_triggering',
                       'n_syn_evading', 'log_odds', 'se_log_or', 'ci_lower', 'ci_upper', 'z_score', 'p_value',
                       'p_value_fdr']].rename(columns={
        'n_variants': 'PTCs', 'n_ptc_triggering': 'NMD-triggering PTCs', 'n_ptc_evading': 'NMD-evading PTCs',
        'n_syn_triggering': 'synonymous, triggering region', 'n_syn_evading': 'synonymous, evading region',
        'log_odds': 'ln OR', 'se_log_or': 'SE ln OR', 'ci_lower': '95% CI lower', 'ci_upper': '95% CI upper',
        'p_value': 'P', 'p_value_fdr': 'BH FDR'})
    summary = pd.DataFrame([{'tumour suppressor genes tested': len(stats),
                             'plotted (P < 0.05)': len(plot_data),
                             'FDR < 0.05': int(plot_data['fdr_sig'].sum())}])
    figstyle.attach_data(fig, {'6h': sheet, '6h n': summary})
    return fig, plot_data


def main(figure_label='Fig6h', figure_number='Fig6', regenerate=False):
    """Fig. 6h; with regenerate False the submitted source data (all tested genes) are plotted unchanged."""
    paths = get_paths(SCRIPT_NAME, figure_label=figure_label, figure_number=figure_number)
    if not regenerate and paths.source_data.exists():
        stats = pd.read_csv(paths.source_data)
    else:
        oncogenes, tumor_suppressors, gene_map = load_cancer_genes()
        stopgain_df = load_stopgain_variants()
        synonymous_df = load_synonymous_variants()
        stopgain_df = stopgain_df.merge(gene_map, left_on='Gene', right_on='gene_id', how='left')
        synonymous_df = synonymous_df.merge(gene_map, left_on='Gene', right_on='gene_id', how='left')
        gene_thresholds = fit_per_gene_gmm_thresholds(stopgain_df)
        stats = calculate_nmd_ratios(stopgain_df, synonymous_df, cancer_genes=set(tumor_suppressors),
                                     use_ai=USE_AI_PREDICTIONS, gene_thresholds=gene_thresholds,
                                     min_ptc=MIN_PTC, min_syn=MIN_SYN, ci_level=CI_LEVEL)
        FULL_TABLE.parent.mkdir(parents=True, exist_ok=True)
        stats.to_csv(FULL_TABLE, index=False)
        stats.to_csv(paths.source_data, index=False)
    genes_to_plot = stats[stats['p_value'] < 0.05]['gene_symbol'].tolist()
    fig, _ = plot_barplot(stats, genes_to_plot)
    pdf = figstyle.save(fig, 'Fig6', 'h')
    logger.success(f'Fig. 6h saved: {pdf}')


if __name__ == "__main__":
    main()
