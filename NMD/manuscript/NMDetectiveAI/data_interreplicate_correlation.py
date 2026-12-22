"""
Interreplicate correlation of ASE NMD efficiency.

This script measures the consistency of ASE NMD efficiency measurements across
biological replicates (different samples with the same PTC mutation). 

Uses split-half reliability: randomly splits replicates into two groups,
calculates mean NMD efficiency per group, and correlates across PTCs.
Repeats the splitting N_SPLITS times for robust estimates.

Requires raw data:
    - data/raw/PTC/somatic_TCGA.txt
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy.stats import spearmanr
from loguru import logger
from tqdm import tqdm
from pathlib import Path

from NMD.config import RAW_DATA_DIR
from NMD.manuscript import figstyle
from NMD.manuscript.output import get_paths
from NMD.data.preprocessing import (
    apply_strict_val_expression_filter,
    create_rule_labels,
    impute_rna_halflife,
    apply_lenient_expression_filter,
    apply_splice_site_filter,
    apply_vaf_filter,
    apply_frameshift_correction,
    apply_threshold_filter,
    apply_transcript_length_filter,
    apply_cancer_gene_exclusion,
    apply_chrX_exclusion,
    apply_mappability_filter,
    join_purity_ploidy,
    center_nmd_efficiency,
    apply_regression_correction,
)
from NMD.data.DatasetConfig import DatasetConfig


# Configuration
SCRIPT_NAME = "data_interreplicate_correlation"
MIN_REPLICATES = 3
N_SPLITS = 100  # Number of random splits for split-half reliability
RANDOM_SEED = 42

# Paths
RAW_DATA_FILE = RAW_DATA_DIR / "PTC" / "somatic_TCGA.txt"
GERMLINE_TCGA_FILE = RAW_DATA_DIR / "PTC" / "germline_TCGA.txt"
GTEX_FILE = RAW_DATA_DIR / "PTC" / "GTEx.txt"

def _preprocess_unaggregated_data(file_path: Path, var_type: str) -> pd.DataFrame:
    """Apply final preprocessing through regression without aggregating replicates.

    Somatic-overlap removal is intentionally disabled because this panel measures
    agreement between the same variants in somatic, germline, and GTEx data.
    """
    logger.info(f"Loading {var_type} data from {file_path}")
    df = pd.read_csv(file_path, sep="\t")
    config = DatasetConfig(
        somatic_overlap_removal="none",
        apply_purity_ploidy_join=True,
    )

    df["exons_length_postPTC"] = df["exons_length_postPTC"].fillna(0)
    df["exons_length_prePTC"] = df["exons_length_prePTC"].fillna(0)
    df["UTR3s_length"] = df["UTR3s_length"].fillna(0)
    df["UTR5s_length"] = df["UTR5s_length"].fillna(0)

    df = create_rule_labels(df)
    df = impute_rna_halflife(df)
    if var_type == "somatic":
        if config.exclude_cancer_genes:
            df = apply_cancer_gene_exclusion(df, config)
        if config.apply_purity_ploidy_join:
            df = join_purity_ploidy(df, config)
        if config.apply_expression_filter:
            df = apply_lenient_expression_filter(df, config)
    if config.exclude_chrX:
        df = apply_chrX_exclusion(df, config)
    if config.apply_mappability_filter:
        df = apply_mappability_filter(df, config)
    if config.apply_splice_filter:
        df = apply_splice_site_filter(df, config)
    if config.apply_vaf_filter and (
        var_type == "germline" or (var_type == "gtex" and config.apply_vaf_filter_to_gtex)
    ):
        df = apply_vaf_filter(df, config)
    if config.apply_expression_filter and var_type == "somatic":
        df = apply_strict_val_expression_filter(df, config)
    if config.apply_frameshift_correction:
        df = apply_frameshift_correction(df)
    if config.center_nmd_efficiency:
        df = center_nmd_efficiency(df)
    if config.apply_regression_correction:
        df = apply_regression_correction(df, config)
    if config.apply_threshold_filter:
        df = apply_threshold_filter(df, config)
    if config.apply_transcript_length_filter:
        df = apply_transcript_length_filter(df, var_type, config)
    logger.info(f"Final unaggregated {var_type} data: {len(df)} variants")
    return df


def load_and_preprocess_data() -> pd.DataFrame:
    """Load final-filtered somatic observations without aggregating replicates."""
    return _preprocess_unaggregated_data(RAW_DATA_FILE, "somatic")


def identify_replicate_ptcs(df: pd.DataFrame) -> pd.DataFrame:
    """
    Identify PTCs with multiple replicate observations.
    
    Args:
        df: Preprocessed DataFrame with individual variants
        
    Returns:
        DataFrame with PTCs that have >= MIN_REPLICATES observations
    """
    # Define PTC identifier
    ptc_cols = ['gene_id', 'transcript_id', 'chr', 'start_pos', 'Ref', 'Alt']
    
    # Count replicates per PTC
    replicate_counts = df.groupby(ptc_cols).size().reset_index(name='n_replicates')
    
    # Filter for PTCs with sufficient replicates
    replicate_ptcs = replicate_counts[replicate_counts['n_replicates'] >= MIN_REPLICATES]
    
    logger.info(f"Found {len(replicate_ptcs)} PTCs with >= {MIN_REPLICATES} replicates")
    logger.info(f"Replicate distribution: min={replicate_ptcs['n_replicates'].min()}, "
                f"max={replicate_ptcs['n_replicates'].max()}, "
                f"median={replicate_ptcs['n_replicates'].median()}")
    
    # Merge back with original data
    df_replicates = df.merge(replicate_ptcs, on=ptc_cols, how='inner')
    
    logger.info(f"Total replicate observations: {len(df_replicates)}")
    
    return df_replicates


def calculate_split_half_correlations(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate split-half reliability by randomly splitting replicates and correlating means.
    
    Args:
        df: DataFrame with replicate PTCs
        
    Returns:
        DataFrame with split-half results (mean values for plotting) and correlation stats
    """
    np.random.seed(RANDOM_SEED)
    
    ptc_cols = ['gene_id', 'transcript_id', 'chr', 'start_pos', 'Ref', 'Alt']
    
    # Determine NMD group for each PTC
    ptc_groups = df.groupby(ptc_cols).agg({
        'ASE_NMD_efficiency_TPM': list,
        'n_replicates': 'first',
        'Last_Exon': 'first',
        'Penultimate_Exon': 'first',
        'Start_Prox': 'first',
        'Long_Exon': 'first',
    }).reset_index()
    
    # Categorize PTCs as triggering or evading
    def get_nmd_group(row):
        if row['Last_Exon'] == 1 or row['Penultimate_Exon'] == 1 or row['Start_Prox'] == 1 or row['Long_Exon'] == 1:
            return 'NMD evading (any rule)'
        else:
            return 'NMD triggering (no rule)'
    
    ptc_groups['nmd_group'] = ptc_groups.apply(get_nmd_group, axis=1)
    
    # Perform N_SPLITS random splits
    all_splits = []
    for split_idx in tqdm(range(N_SPLITS), desc="Performing split-half splits"):
        split_results = []
        
        for _, row in ptc_groups.iterrows():
            values = np.array(row['ASE_NMD_efficiency_TPM'])
            
            # Randomly split replicates
            n_half = max(1, len(values) // 2)
            shuffled_idx = np.random.permutation(len(values))
            group1_idx = shuffled_idx[:n_half]
            group2_idx = shuffled_idx[n_half:]
            
            split_results.append({
                'nmd_group': row['nmd_group'],
                'n_replicates': len(values),
                'mean1': np.mean(values[group1_idx]),
                'mean2': np.mean(values[group2_idx]),
                'ptc_id': f"{row['gene_id']}_{row['transcript_id']}_{row['chr']}_{row['start_pos']}",
                'split_idx': split_idx
            })
        
        all_splits.extend(split_results)
    
    splits_df = pd.DataFrame(all_splits)
    
    # Calculate correlation per group across all splits
    group_correlations = []
    for group in ['NMD triggering (no rule)', 'NMD evading (any rule)']:
        group_data = splits_df[splits_df['nmd_group'] == group]
        if len(group_data) >= 2:
            corr, pval = spearmanr(group_data['mean1'], group_data['mean2'])
            group_correlations.append({
                'nmd_group': group,
                'correlation': corr,
                'pvalue': pval,
                'n_ptcs': len(group_data) // N_SPLITS,  # Number of unique PTCs
                'n_observations': len(group_data)  # Total across all splits
            })
    
    corr_df = pd.DataFrame(group_correlations)
    logger.info(f"Calculated split-half correlations across {N_SPLITS} splits")
    
    return splits_df, corr_df


GROUP_COLORS = {'NMD triggering (no rule)': '#e74c3c', 'NMD evading (any rule)': '#3498db'}


def plot_from_tables(splits_df: pd.DataFrame, germline_merged: pd.DataFrame,
                     gtex_merged: pd.DataFrame):
    """Fig. 1d-f at final size, in a row: split-half (d), somatic vs germline TCGA (e), somatic TCGA vs GTEx (f).

    Densities are KDEs per NMD group.
    rho is Spearman over all points shown (d: pooled over the 100 random splits).
    """
    fig, axes = figstyle.figure("Fig1", "def", ncols=3)
    panels = [
        (splits_df, "mean1", "mean2", "NMDeff, half 1", "NMDeff, half 2", N_SPLITS),
        (germline_merged, "ASE_NMD_efficiency_TPM_somatic", "ASE_NMD_efficiency_TPM_germline",
         "NMDeff, somatic TCGA", "NMDeff, germline TCGA", 1),
        (gtex_merged, "ASE_NMD_efficiency_TPM_somatic", "ASE_NMD_efficiency_TPM_gtex",
         "NMDeff, somatic TCGA", "NMDeff, GTEx", 1),
    ]
    limits = (-5, 5)
    sheets, printed = {}, []
    for index, (ax, (data, xcol, ycol, xlabel, ylabel, n_rep)) in enumerate(zip(axes, panels)):
        for group in ['NMD evading (any rule)', 'NMD triggering (no rule)']:
            group_data = data[data['nmd_group'] == group]
            sns.kdeplot(x=group_data[xcol], y=group_data[ycol], color=GROUP_COLORS[group],
                        alpha=0.6, fill=True, levels=5, ax=ax, linewidths=0)
        ax.plot(limits, limits, color="0.4", linestyle="--", linewidth=0.5, zorder=0)
        rho, _ = spearmanr(data[xcol], data[ycol])
        n = len(data) // n_rep
        ax.text(0.04, 0.97, f"ρ = {rho:.3f}\nn = {n} PTCs", transform=ax.transAxes, va="top", ha="left",
                fontsize=figstyle.SMALL_PT)
        letter = "def"[index]
        sheets[f"1{letter}"] = data[[xcol, ycol, "nmd_group"]].rename(
            columns={xcol: xlabel, ycol: ylabel, "nmd_group": "NMD group (density colour)"})
        printed.append({"Panel": letter, "Spearman ρ": rho, "n PTCs": n,
                        "Points used": len(data), "Note": f"{n_rep} random splits pooled" if n_rep > 1 else ""})
        ax.set_xlim(limits)
        ax.set_ylim(limits)
        ax.set_xticks([-4, -2, 0, 2, 4])
        ax.set_yticks([-4, -2, 0, 2, 4])
        ax.grid(alpha=0.3, linestyle=":")
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
    handles = [mpatches.Patch(color=GROUP_COLORS[g], alpha=0.6, label=g)
               for g in ['NMD evading (any rule)', 'NMD triggering (no rule)']]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, handlelength=1.0)
    sheets["1d-f statistics"] = pd.DataFrame(printed)
    figstyle.attach_data(fig, sheets)
    return fig


def load_and_preprocess_germline_data(file_path: Path) -> pd.DataFrame:
    """
    Load and preprocess germline/GTEx data using same steps as somatic.
    
    Args:
        file_path: Path to germline or GTEx raw data file
        
    Returns:
        DataFrame with preprocessed variants including NMD group classification
    """
    """Load final-filtered germline or GTEx observations without aggregation."""
    var_type = "gtex" if "GTEx" in str(file_path) else "germline"
    df = _preprocess_unaggregated_data(file_path, var_type)
    def get_nmd_group(row):
        if row['Last_Exon'] == 1 or row['Penultimate_Exon'] == 1 or row['Start_Prox'] == 1 or row['Long_Exon'] == 1:
            return 'NMD evading (any rule)'
        else:
            return 'NMD triggering (no rule)'
    df['nmd_group'] = df.apply(get_nmd_group, axis=1)
    return df


def prepare_overlap_data(somatic_df: pd.DataFrame):
    """
    Prepare germline and GTEx data for overlap comparison.
    
    Args:
        somatic_df: Preprocessed somatic TCGA DataFrame
        
    Returns:
        Tuple of (germline_df, gtex_df) or None if files don't exist
    """
    # Create variant_id for somatic data
    somatic_df = somatic_df.copy()
    somatic_df['variant_id'] = (somatic_df['chr'].astype(str) + ':' + 
                                  somatic_df['start_pos'].astype(str) + ':' + 
                                  somatic_df['Ref'] + ':' + somatic_df['Alt'])
    
    germline_df = None
    gtex_df = None
    
    # Process germline TCGA
    if GERMLINE_TCGA_FILE.exists():
        logger.info("Loading and preprocessing germline TCGA...")
        germline_df = load_and_preprocess_germline_data(GERMLINE_TCGA_FILE)
        germline_df['variant_id'] = (germline_df['chr'].astype(str) + ':' + 
                                      germline_df['start_pos'].astype(str) + ':' + 
                                      germline_df['Ref'] + ':' + germline_df['Alt'])
        
        # Find overlaps
        somatic_variants = set(somatic_df['variant_id'])
        overlap_mask = germline_df['variant_id'].isin(somatic_variants)
        n_overlap = overlap_mask.sum()
        
        if n_overlap > 0:
            logger.info(f"Found {n_overlap} overlapping variants with germline TCGA")
            # Keep only overlapping variants
            germline_df = germline_df[overlap_mask].copy()
        else:
            logger.warning("No overlapping variants found with germline TCGA")
            germline_df = None
    else:
        logger.warning(f"Germline TCGA file not found: {GERMLINE_TCGA_FILE}")
    
    # Process GTEx
    if GTEX_FILE.exists():
        logger.info("Loading and preprocessing GTEx...")
        gtex_df = load_and_preprocess_germline_data(GTEX_FILE)
        gtex_df['variant_id'] = (gtex_df['chr'].astype(str) + ':' + 
                                  gtex_df['start_pos'].astype(str) + ':' + 
                                  gtex_df['Ref'] + ':' + gtex_df['Alt'])
        
        # Find overlaps
        somatic_variants = set(somatic_df['variant_id'])
        overlap_mask = gtex_df['variant_id'].isin(somatic_variants)
        n_overlap = overlap_mask.sum()
        
        if n_overlap > 0:
            logger.info(f"Found {n_overlap} overlapping variants with GTEx")
            # Keep only overlapping variants
            gtex_df = gtex_df[overlap_mask].copy()
        else:
            logger.warning("No overlapping variants found with GTEx")
            gtex_df = None
    else:
        logger.warning(f"GTEx file not found: {GTEX_FILE}")
    
    return germline_df, gtex_df, somatic_df


def main(
    figure_label: str | None = None,
    figure_number: str | None = None,
    regenerate: bool = False,
):
    """Generate interreplicate correlation figure.

    Args:
        figure_label: Panel label when called from the manuscript app.
        figure_number: Figure number when called from the manuscript app.
        regenerate: If False and source data exists, skip processing.
    """
    paths = get_paths(
        script_name=SCRIPT_NAME,
        figure_label=figure_label,
        figure_number=figure_number,
        source_data_ext=".xlsx",
    )
    logger.info("Starting interreplicate correlation analysis")
    
    # Check if we can skip processing and load from existing source data
    if not regenerate and paths.source_data.exists():
        logger.info(f"Loading existing source data from {paths.source_data}")
        
        # Load data from Excel
        splits_df = pd.read_excel(paths.source_data, sheet_name='Panel_A_Split_Half')
        
        # Try to load optional panels
        try:
            germline_merged = pd.read_excel(paths.source_data, sheet_name='Panel_B_Somatic_Germline')
        except:
            germline_merged = None
        
        try:
            gtex_merged = pd.read_excel(paths.source_data, sheet_name='Panel_C_Somatic_GTEx')
        except:
            gtex_merged = None
        
        # Create a simple corr_df (not saved, so we'll skip it for figure generation)
        corr_df = None
        
        logger.info("Loaded source data successfully")
    else:
        logger.info(f"Configuration:")
        logger.info(f"  MIN_REPLICATES: {MIN_REPLICATES}")
        logger.info(f"  N_SPLITS: {N_SPLITS}")
        logger.info(f"  RANDOM_SEED: {RANDOM_SEED}")
        
        # Load and preprocess data
        df = load_and_preprocess_data()
        
        # Identify replicate PTCs
        df_replicates = identify_replicate_ptcs(df)
        
        # Calculate split-half correlations
        splits_df, corr_df = calculate_split_half_correlations(df_replicates)
        
        # Prepare germline overlap data
        logger.info("\nPreparing germline overlap data...")
        germline_df, gtex_df, somatic_df_with_id = prepare_overlap_data(df)
        
        # Save source data to Excel with multiple sheets (one per panel)
        paths.source_data.parent.mkdir(parents=True, exist_ok=True)
        
        with pd.ExcelWriter(paths.source_data, engine='openpyxl') as writer:
            # Panel A: Split-half reliability (only the aggregate splits)
            panel_a = splits_df[['nmd_group', 'mean1', 'mean2']].copy()
            panel_a.to_excel(writer, sheet_name='Panel_A_Split_Half', index=False)
            
            # Panel B: Somatic vs Germline TCGA
            if germline_df is not None and somatic_df_with_id is not None:
                somatic_agg = somatic_df_with_id.groupby('variant_id').agg({
                    'ASE_NMD_efficiency_TPM': 'median'
                }).reset_index()
                germline_agg = germline_df.groupby('variant_id').agg({
                    'ASE_NMD_efficiency_TPM': 'median',
                    'nmd_group': 'first'
                }).reset_index()
                panel_b = germline_agg.merge(
                    somatic_agg, 
                    on='variant_id', 
                    suffixes=('_germline', '_somatic')
                )[['ASE_NMD_efficiency_TPM_somatic', 'ASE_NMD_efficiency_TPM_germline', 'nmd_group']]
                panel_b.to_excel(writer, sheet_name='Panel_B_Somatic_Germline', index=False)
                germline_merged = panel_b
            else:
                germline_merged = None
            
            # Panel C: Somatic vs GTEx
            if gtex_df is not None and somatic_df_with_id is not None:
                somatic_agg = somatic_df_with_id.groupby('variant_id').agg({
                    'ASE_NMD_efficiency_TPM': 'median'
                }).reset_index()
                gtex_agg = gtex_df.groupby('variant_id').agg({
                    'ASE_NMD_efficiency_TPM': 'median',
                    'nmd_group': 'first'
                }).reset_index()
                panel_c = gtex_agg.merge(
                    somatic_agg, 
                    on='variant_id', 
                    suffixes=('_gtex', '_somatic')
                )[['ASE_NMD_efficiency_TPM_somatic', 'ASE_NMD_efficiency_TPM_gtex', 'nmd_group']]
                panel_c.to_excel(writer, sheet_name='Panel_C_Somatic_GTEx', index=False)
                gtex_merged = panel_c
            else:
                gtex_merged = None
        
        logger.info(f"Saved source data to {paths.source_data}")
    
    fig = plot_from_tables(splits_df, germline_merged, gtex_merged)
    pdf = figstyle.save(fig, "Fig1", "def")
    logger.info(f"Saved figure to {pdf}")
    
    logger.success("Interreplicate correlation analysis complete!")


if __name__ == "__main__":
    main()
