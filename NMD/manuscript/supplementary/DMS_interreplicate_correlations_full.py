"""
Interreplicate correlation for DMS experiments.

Creates a 2x3 grid showing correlation between biological replicates for:
- ATP7A penultimate exon (50nt rule)
- BRCA1 penultimate exon (50nt rule)
- ATP7A start proximal region
- BRCA1 start proximal region
- Multi-gene analysis (139 genes)
- Long exon analysis

For each subplot, shows all pairwise replicate comparisons with correlation statistics.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from loguru import logger

from NMD.config import RAW_DATA_DIR
from NMD.manuscript.output import get_paths


# Configuration
SCRIPT_NAME = "DMS_interreplicate_correlations"
DMS_DIR = RAW_DATA_DIR / "DMS"

# Dataset configuration: (filename, title, fitness columns)
DATASETS = {
    'atp7a_50nt': {
        'file': 'ATP7A_50nts.csv',
        'title': 'Penultimate exon DMS\nexperiment (ATP7A)',
        'fitness_cols': ['fitness1_uncorr', 'fitness2_uncorr'],  # Only 2 replicates
        'count_cols': ['count_e1_s1', 'count_e2_s1'],
        'position': (0, 0)
    },
    'brca1_50nt': {
        'file': 'brca1_50ntss.csv',
        'title': 'Penultimate exon DMS\nexperiment (BRCA1)',
        'fitness_cols': ['fitness1_uncorr', 'fitness2_uncorr', 'fitness3_uncorr'],
        'count_cols': ['count_e1_s1', 'count_e2_s1', 'count_e3_s1'],
        'position': (0, 1)
    },
    'brca1_spr': {
        'file': 'BRCA1_SPR.csv',
        'title': 'Start proximal DMS\nexperiment (BRCA1)',
        'fitness_cols': ['fitness1_uncorr', 'fitness2_uncorr', 'fitness3_uncorr'],
        'count_cols': ['count_e1_s1', 'count_e2_s1', 'count_e3_s1'],
        'position': (0, 3)
    },
    'long_exon': {
        'file': 'ONT_tbl.csv',
        'title': 'Long exon DMS\nexperiment (BRCA1)',
        'fitness_cols': ['fitness_r1', 'fitness_r2', 'fitness_r3'],
        'count_cols': None,
        'position': (0, 2)
    }
}

# Color palette for replicate comparisons
COLORS = ['#fb731d', '#4e79a7', '#59a14f']  # Orange, Blue, Green


def get_replicate_label(column_name: str) -> str:
    """Return the replicate identifier from a fitness column name."""
    if '_r' in column_name:
        return column_name.rsplit('_r', 1)[1]
    return column_name.split('fitness', 1)[1].split('_', 1)[0]


def filter_high_error_genes(
    df: pd.DataFrame,
    sigma_col: str = "sigma",
    error_threshold: float = 0.5,
) -> pd.DataFrame:
    """Drop genes where more than *error_threshold* fraction of variants have sigma >= 1.

    Args:
        df: DataFrame containing ``gene`` and ``sigma_col`` columns.
        sigma_col: Column name for fitness error.
        error_threshold: Maximum allowed fraction of high-sigma variants per gene.

    Returns:
        Filtered DataFrame with high-error genes removed.
    """
    error_rate = df.groupby("gene")[sigma_col].apply(lambda s: (s >= 1).mean())
    high_error = error_rate[error_rate > error_threshold].index.tolist()
    logger.info(
        f"  Dropping {len(high_error)} high-error genes (>50% variants with sigma>=1): {high_error}"
    )
    logger.info(f"  Remaining genes: {df['gene'].nunique() - len(high_error)}")
    return df[~df["gene"].isin(high_error)].copy()


def load_dataset(dataset_name: str) -> pd.DataFrame:
    """
    Load a DMS dataset.
    
    Args:
        dataset_name: Key in DATASETS dict
        
    Returns:
        DataFrame with fitness measurements
    """
    config = DATASETS[dataset_name]
    file_path = DMS_DIR / config['file']
    
    logger.info(f"Loading {dataset_name} from {file_path}")
    df = pd.read_csv(file_path)
    logger.info(f"  Loaded {len(df)} rows")
    
    # Check that fitness columns exist
    for col in config['fitness_cols']:
        if col not in df.columns:
            raise ValueError(f"Column {col} not found in {file_path}")
    
    # For multi-gene datasets, keep only quality genes when annotation is present
    if dataset_name == 'genes_139':
        if 'quality_genes' in df.columns:
            df = df[df['quality_genes'] == 'good'].copy()
        else:
            df = filter_high_error_genes(df)
    
    # Drop rows with missing fitness values
    df_clean = df.dropna(subset=config['fitness_cols'])
    logger.info(f"  After dropping NAs: {len(df_clean)} rows")
    
    return df_clean


def calculate_pairwise_correlations(
    df: pd.DataFrame,
    fitness_cols: list,
    count_cols: list | None = None,
    min_count: int = 10,
) -> list:
    """
    Calculate all pairwise Spearman correlations between replicates.
    
    Args:
        df: DataFrame with fitness columns
        fitness_cols: List of column names for fitness measurements
        
    Returns:
        List of dicts with correlation results
    """
    results = []
    n_reps = len(fitness_cols)
    
    for i in range(n_reps):
        for j in range(i + 1, n_reps):
            col1, col2 = fitness_cols[i], fitness_cols[j]
            
            # Get data for both replicates (drop any remaining NAs)
            mask = df[col1].notna() & df[col2].notna()
            if count_cols is not None:
                mask &= (df[count_cols[i]] > min_count) & (df[count_cols[j]] > min_count)
            x = df.loc[mask, col1].values
            y = df.loc[mask, col2].values
            
            # Calculate Spearman correlation
            rho, p_value = stats.spearmanr(x, y)
            
            # Calculate R²
            r2 = stats.pearsonr(x, y)[0] ** 2
            
            results.append({
                'rep1': col1,
                'rep2': col2,
                'n_points': len(x),
                'spearman_rho': rho,
                'p_value': p_value,
                'r_squared': r2,
                'x': x,
                'y': y
            })
    
    return results


def plot_interreplicate_grid():
    """Create the full replicate-pair grid for FigS5a."""
    logger.info("Creating full interreplicate correlation figure")
    n_rows = 2
    fig, axes = plt.subplots(
        n_rows, len(DATASETS), figsize=(12, 5.5), squeeze=False,
        sharex='col', sharey='col',
        gridspec_kw={'wspace': 0.08, 'hspace': 0.16},
    )
    all_results = []
    panel_data = {}

    for dataset_name, config in DATASETS.items():
        col = config['position'][1]
        df = load_dataset(dataset_name)
        correlations = calculate_pairwise_correlations(
            df, config['fitness_cols'], config['count_cols']
        )
        pairs_to_plot = correlations if len(config['fitness_cols']) == 2 else correlations[1:]
        for row, corr in enumerate(pairs_to_plot):
            ax = axes[row, col]
            ax.hexbin(corr['x'], corr['y'], gridsize=35, cmap='viridis',
                      bins='log', mincnt=1, linewidths=0)
            lims = [
                min(ax.get_xlim()[0], ax.get_ylim()[0]),
                max(ax.get_xlim()[1], ax.get_ylim()[1]),
            ]
            ax.plot(lims, lims, 'k--', alpha=0.5, zorder=2, linewidth=1)
            ax.set_aspect('equal', adjustable='box')
            rep1 = get_replicate_label(corr['rep1'])
            rep2 = get_replicate_label(corr['rep2'])
            if row == 0:
                ax.set_title(config['title'], fontsize=9, fontweight='bold', pad=4)
            if row == n_rows - 1:
                ax.set_xlabel('RNA abundance', fontsize=10, fontweight='bold')
            if col == 0:
                ax.set_ylabel('RNA abundance', fontsize=10, fontweight='bold')
            else:
                ax.tick_params(axis='y', labelleft=False)
            ax.text(
                0.04, 0.96,
                f'R{rep1} × R{rep2}\nρ = {corr["spearman_rho"]:.3f}\nn = {corr["n_points"]}',
                transform=ax.transAxes, ha='left', va='top', fontsize=8,
                bbox={'facecolor': 'white', 'alpha': 0.75, 'edgecolor': 'none', 'pad': 2},
            )
            ax.grid(alpha=0.3, linestyle=':')
            ax.tick_params(axis='both', labelsize=8)
            all_results.append({
                'dataset': dataset_name,
                'title': config['title'].replace('\n', ' '),
                'replicate_pair': f"{corr['rep1']} vs {corr['rep2']}",
                'n_points': corr['n_points'],
                'spearman_rho': corr['spearman_rho'],
                'r_squared': corr['r_squared'],
                'p_value': corr['p_value'],
            })
            panel_data[f'{dataset_name}_{row + 1}'] = pd.DataFrame({
                'replicate_1_fitness': corr['x'],
                'replicate_2_fitness': corr['y'],
            })
        logger.info(f"  {dataset_name}: {len(correlations)} pairwise comparisons")

    # ATP7A has only two replicates, so its second-row cell is unavailable.
    for row in (1,):
        empty_axis = axes[row, DATASETS['atp7a_50nt']['position'][1]]
        empty_axis.plot((0.08, 0.92), (0.08, 0.92), transform=empty_axis.transAxes,
                        color='0.45', linewidth=2.0, clip_on=False)
        empty_axis.plot((0.08, 0.92), (0.92, 0.08), transform=empty_axis.transAxes,
                        color='0.45', linewidth=2.0, clip_on=False)
        empty_axis.text(0.5, 0.5, 'Not available', transform=empty_axis.transAxes,
                        ha='center', va='center', fontsize=9, color='0.35')

    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.08, top=0.92,
                        wspace=0.04, hspace=0.14)
    return fig, pd.DataFrame(all_results), panel_data


def main(
    figure_label: str | None = None,
    figure_number: str | None = None,
    regenerate: bool = True,
):
    """Generate DMS interreplicate correlation figure.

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
    logger.info("Starting DMS interreplicate correlation analysis")
    
    fig, results_df, panel_data = plot_interreplicate_grid()

    paths.source_data.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(paths.source_data, engine='openpyxl') as writer:
        for panel_name, panel_df in panel_data.items():
            panel_df.to_excel(writer, sheet_name=panel_name[:31], index=False)
        results_df.to_excel(writer, sheet_name='Summary_Statistics', index=False)
    logger.info(f"Source data saved to {paths.source_data}")
    
    # Save figure
    fig.savefig(paths.figure_png, dpi=300, bbox_inches='tight')
    fig.savefig(paths.figure_pdf, bbox_inches='tight')
    logger.info(f"Figure saved to {paths.figure_png}")
    plt.close(fig)
    
    logger.success("DMS interreplicate correlation analysis complete!")


if __name__ == "__main__":
    main()
