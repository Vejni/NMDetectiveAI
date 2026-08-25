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
        'fitness_cols': ['fitness1_uncorr', 'fitness2_uncorr'],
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
    'brca1_start_proximal': {
        'file': 'BRCA1_SPR.csv',
        'title': 'Start proximal DMS\nexperiment (BRCA1)',
        'fitness_cols': ['fitness1_uncorr', 'fitness2_uncorr', 'fitness3_uncorr'],
        'count_cols': ['count_e1_s1', 'count_e2_s1', 'count_e3_s1'],
        'position': (0, 2)
    },
    'genes_139': {
        'file': 'genes_139.csv',
        'title': 'Start proximal DMS\nexperiment (103 quality genes)',
        'fitness_cols': ['fitness1_uncorr', 'fitness2_uncorr', 'fitness3_uncorr'],
        'count_cols': ['count_e1_s1', 'count_e2_s1', 'count_e3_s1'],
        'position': (0, 3)
    },
    'long_exon': {
        'file': 'ONT_tbl.csv',
        'title': 'Long exon DMS\nexperiment (BRCA1)',
        'fitness_cols': ['fitness_r1', 'fitness_r2', 'fitness_r3'],
        'count_cols': None,
        'position': (0, 4)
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
            before_n = len(df)
            df = df[df['quality_genes'] == 'good'].copy()
            logger.info(
                f"  Keeping only quality genes (quality_genes == 'good'): {len(df)} / {before_n} rows"
            )
        else:
            logger.warning(
                "  Column 'quality_genes' not found in genes_139; using high-error gene filter fallback"
            )
            df = filter_high_error_genes(df)
    
    # Preserve rows available for any replicate pair; pairwise masks handle NAs.
    df_clean = df.loc[df[config['fitness_cols']].notna().any(axis=1)].copy()
    logger.info(f"  With at least one replicate score: {len(df_clean)} rows")
    
    return df_clean


def calculate_pairwise_correlations(
    df: pd.DataFrame,
    fitness_cols: list,
    count_cols: list | None = None,
    min_count: int | None = None,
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
            if count_cols is not None and min_count is not None:
                count1, count2 = count_cols[i], count_cols[j]
                mask &= (df[count1] > min_count) & (df[count2] > min_count)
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


def plot_interreplicate_grid(full_grid: bool = False):
    """
    Create separate panels for each pairwise replicate correlation.

    Args:
        full_grid: If True, plot all three replicate pairs for each dataset.
    """
    logger.info("Creating interreplicate correlation figure")
    
    n_pairs = 3 if full_grid else 1
    fig, axes = plt.subplots(
        n_pairs,
        len(DATASETS),
        figsize=(17.5, 2.9 if not full_grid else 8.0),
        sharex='col',
        sharey='col',
        squeeze=False,
        gridspec_kw={'wspace': 0.08, 'hspace': 0.16},
    )
    
    # Store all correlation results for summary table
    all_results = []
    
    # Store plot data for each panel
    panel_data = {}
    
    # Plot each dataset
    for dataset_name, config in DATASETS.items():
        _, col = config['position']

        # Load data
        df = load_dataset(dataset_name)

        # Calculate pairwise correlations
        correlations = calculate_pairwise_correlations(
            df, config['fitness_cols'], config['count_cols']
        )

        for pair_idx, corr in enumerate(correlations[:n_pairs]):
            ax = axes[pair_idx, col]
            pair_name = f"{corr['rep1']} vs {corr['rep2']}"
            rep1_num = get_replicate_label(corr['rep1'])
            rep2_num = get_replicate_label(corr['rep2'])

            ax.hexbin(
                corr['x'], corr['y'], gridsize=35, cmap='viridis',
                bins='log', mincnt=1, linewidths=0
            )
            lims = [
                min(ax.get_xlim()[0], ax.get_ylim()[0]),
                max(ax.get_xlim()[1], ax.get_ylim()[1])
            ]
            ax.plot(lims, lims, 'k--', alpha=0.5, zorder=2, linewidth=1)
            ax.set_aspect('equal', adjustable='box')
            if pair_idx == 0:
                ax.set_title(config['title'], fontsize=9, fontweight='bold', pad=4)
            if pair_idx == n_pairs - 1:
                ax.set_xlabel('RNA abundance', fontsize=10, fontweight='bold')
            if col == 0:
                ax.set_ylabel('RNA abundance', fontsize=10, fontweight='bold')
            else:
                ax.tick_params(axis='y', labelleft=False)
            ax.text(
                0.04,
                0.96,
                f'R{rep1_num} × R{rep2_num}\n'
                f'ρ = {corr["spearman_rho"]:.3f}\n'
                f'n = {corr["n_points"]}',
                transform=ax.transAxes,
                ha='left',
                va='top',
                fontsize=8,
                bbox={'facecolor': 'white', 'alpha': 0.75, 'edgecolor': 'none', 'pad': 2},
            )
            ax.grid(alpha=0.3, linestyle=':')
            ax.tick_params(axis='both', labelsize=8)

            all_results.append({
                'dataset': dataset_name,
                'title': config['title'].replace('\n', ' '),
                'replicate_pair': pair_name,
                'n_points': corr['n_points'],
                'spearman_rho': corr['spearman_rho'],
                'r_squared': corr['r_squared'],
                'p_value': corr['p_value']
            })
            panel_data[f'{dataset_name}_{pair_idx + 1}'] = pd.DataFrame({
                'replicate_1_fitness': corr['x'],
                'replicate_2_fitness': corr['y']
            })

        logger.info(f"  {dataset_name}: {min(len(correlations), n_pairs)} pairwise panels")
    
    fig.subplots_adjust(
        left=0.10,
        right=0.99,
        bottom=0.08,
        top=0.92,
        wspace=0.04,
        hspace=0.14,
    )
    
    # Create summary table
    results_df = pd.DataFrame(all_results)
    
    return fig, results_df, panel_data


def main(
    figure_label: str | None = None,
    figure_number: str | None = None,
    regenerate: bool = True,
    full_grid: bool = False,
):
    """Generate DMS interreplicate correlation figure.

    Args:
        figure_label: Panel label when called from the manuscript app.
        figure_number: Figure number when called from the manuscript app.
        regenerate: If False and source data exists, skip processing.
        full_grid: If True, plot all three replicate pairs for each dataset.
    """
    paths = get_paths(
        script_name=SCRIPT_NAME,
        figure_label=figure_label,
        figure_number=figure_number,
        source_data_ext=".xlsx",
    )
    logger.info("Starting DMS interreplicate correlation analysis")
    
    # Check if we can skip processing and load from existing source data
    if not regenerate and paths.source_data.exists():
        logger.info(f"Loading existing source data from {paths.source_data}")
        
        # Load data from Excel
        n_pairs = 3 if full_grid else 1
        panel_data = {
            f'{dataset_name}_{pair_idx + 1}': pd.read_excel(
                paths.source_data, sheet_name=f'{dataset_name}_{pair_idx + 1}'
            )
            for dataset_name in DATASETS
            for pair_idx in range(n_pairs)
        }
        results_df = pd.read_excel(paths.source_data, sheet_name='Summary_Statistics')
        
        logger.info("Loaded source data successfully")
        
        # Regenerate only the figure (we need to recreate it from loaded data)
        # Create figure structure
        fig, axes = plt.subplots(
            n_pairs,
            len(DATASETS),
            figsize=(17.5, 2.9 if not full_grid else 8.0),
            sharex='col',
            sharey='col',
            squeeze=False,
        )
        
        # For each dataset, recreate the plot from loaded data
        for dataset_name, config in DATASETS.items():
            _, col = config['position']
            ax = axes[0, col]
            for pair_idx in range(n_pairs):
                ax = axes[pair_idx, col]
                data = panel_data[f'{dataset_name}_{pair_idx + 1}']
                stats_row = results_df[results_df['dataset'] == dataset_name].iloc[pair_idx]
                ax.hexbin(
                    data['replicate_1_fitness'],
                    data['replicate_2_fitness'],
                    gridsize=35,
                    cmap='viridis',
                    bins='log',
                    mincnt=1,
                    linewidths=0,
                )
                lims = [
                    min(ax.get_xlim()[0], ax.get_ylim()[0]),
                    max(ax.get_xlim()[1], ax.get_ylim()[1])
                ]
                ax.plot(lims, lims, 'k--', alpha=0.3, zorder=0, linewidth=1)
                ax.set_aspect('equal', adjustable='box')
                if pair_idx == n_pairs - 1:
                    ax.set_xlabel('RNA abundance', fontsize=10, fontweight='bold')
                if col == 0:
                    ax.set_ylabel('RNA abundance', fontsize=10, fontweight='bold')
                else:
                    ax.tick_params(axis='y', labelleft=False)
                if pair_idx == 0:
                    ax.set_title(config['title'], fontsize=9, fontweight='bold', pad=4)
                rep1_num = get_replicate_label(config['fitness_cols'][pair_idx // 2])
                rep2_num = get_replicate_label(config['fitness_cols'][pair_idx // 2 + 1])
                ax.text(
                    0.04,
                    0.96,
                    f'R{rep1_num} × R{rep2_num}\n'
                    f'ρ = {stats_row["spearman_rho"]:.3f}\n'
                    f'n = {stats_row["n_points"]}',
                    transform=ax.transAxes,
                    ha='left',
                    va='top',
                    fontsize=8,
                    bbox={'facecolor': 'white', 'alpha': 0.75, 'edgecolor': 'none', 'pad': 2},
                )
                ax.grid(alpha=0.3, linestyle=':')
                ax.tick_params(axis='both', labelsize=8)
        
        plt.tight_layout()
    else:
        # Create and save figure + source data
        fig, results_df, panel_data = plot_interreplicate_grid(full_grid=full_grid)
        
        # Save source data to Excel with multiple sheets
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
