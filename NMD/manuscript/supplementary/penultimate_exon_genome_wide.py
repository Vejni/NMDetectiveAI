#!/usr/bin/env python3
"""
Supplementary figure: Genome-wide penultimate exon 4PL parameter distributions

Analyzes NMDetective-AI predictions across all MANE transcripts in penultimate exon regions.
Fits 4-parameter logistic curves and visualizes parameter distributions.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from loguru import logger
from genome_kit import Genome
from scipy.optimize import curve_fit
from tqdm import tqdm

from NMD.config import (
    TABLES_DIR,
    MANUSCRIPT_TABLES_DIR,
    GENCODE_VERSION,
    COLOURS,
    CONTRASTING_3_COLOURS
)
from NMD.manuscript.output import get_paths

# ============================================================================
# CONFIGURATION
# ============================================================================

# Input/output paths
GW_PREDICTIONS_DIR = TABLES_DIR / "GW"
SUPPL_TABLE = MANUSCRIPT_TABLES_DIR / "penultimate_exon_fits.csv"
SCRIPT_NAME = "penultimate_exon_genome_wide"

# Example genes to plot
EXAMPLE_GENES = ["BRCA2", "TP53"]  # Genes to show as examples\n\n# Colors\nMODEL_AI_COLOR = CONTRASTING_3_COLOURS[2]  # '#022778' - dark blue

# Analysis parameters
MIN_EXONS = 3  # Minimum number of coding exons required
MIN_POINTS_FOR_FIT = 10  # Minimum points in penultimate exon to attempt fit
PE_WINDOW_NT = 200  # Nucleotides upstream of last exon junction to analyze
MAX_HILL_SLOPE = 100.0
SLOPE_BOUND_TOLERANCE = 1e-6

# Plot parameters
FIGURE_SIZE = (14, 10)  # Larger to accommodate example plots
DPI = 300


# ============================================================================
# FUNCTIONS
# ============================================================================

def four_param_logistic(x, a, d, c, b):
    """
    4-parameter logistic (4PL) function.
    y = d + (a - d) / (1 + (x / c)**b)
    
    Args:
        x: independent variable (positions)
        a: upstream plateau
        d: junction-proximal plateau
        c: inflection point (EC50)
        b: Hill slope
    
    Returns:
        y values for x
    """
    x = np.array(x, dtype=float)
    c = float(c) if c != 0 else 1e-8
    return d + (a - d) / (1.0 + (x / c) ** b)


def get_penultimate_exon_region(transcript):
    """
    Get the penultimate exon region boundaries in transcript coordinates.
    
    Args:
        transcript: genome_kit Transcript object
    
    Returns:
        tuple: (penultimate_junction, pe_region_start, pe_region_end)
               or None if transcript doesn't have sufficient exons
    """
    # Check if transcript has CDS
    if not transcript.cdss or len(transcript.cdss) == 0:
        return None
    
    # Get 5'UTR length
    utr5_length = sum(len(exon) for exon in transcript.utr5s) if transcript.utr5s else 0
    
    # Get exon boundaries in transcript coordinates
    cumulative = 0
    exon_boundaries = []
    for exon in transcript.exons:
        cumulative += len(exon)
        if cumulative > utr5_length:  # Only count exons with CDS
            exon_boundaries.append(cumulative)
    
    # Need at least 3 exons with CDS (so we have a penultimate exon)
    if len(exon_boundaries) < MIN_EXONS:
        return None
    
    # Penultimate junction is the start of the last exon
    penultimate_junction = exon_boundaries[-2] + 1
    
    # Define penultimate exon region: PE_WINDOW_NT nucleotides upstream of junction
    pe_region_start = max(penultimate_junction - PE_WINDOW_NT, utr5_length + 1)
    pe_region_end = penultimate_junction - 1  # Up to but not including junction
    
    return penultimate_junction, pe_region_start, pe_region_end


def fit_4pl_to_penultimate_exon(positions, predictions, penultimate_junction):
    """
    Fit 4-parameter logistic curve to penultimate exon predictions.
    
    Args:
        positions: PTC positions (nucleotide coordinates)
        predictions: NMDetective-AI predictions
        penultimate_junction: Position of the penultimate junction
    
    Returns:
        dict with fitted parameters and goodness of fit, or None if fit fails
    """
    if len(positions) < MIN_POINTS_FOR_FIT:
        return None
    
    try:
        # Normalize x to [0,1] for numerical stability
        x_min = float(np.min(positions))
        x_max = float(np.max(positions))
        x_range = x_max - x_min
        
        if x_range == 0:
            return None
        
        x_norm = (positions - x_min) / x_range
        
        # Initial parameter guesses
        a0 = float(np.min(predictions))
        d0 = float(np.max(predictions))
        c0 = 0.5  # Inflection point in middle
        b0 = 1.0
        
        # Parameter bounds
        a_lower = float(np.min(predictions) - np.abs(np.min(predictions)))
        a_upper = float(np.max(predictions) + np.abs(np.max(predictions)))
        d_lower = a_lower
        d_upper = a_upper
        
        bounds_lower = [a_lower, d_lower, 1e-6, 0.01]
        bounds_upper = [a_upper, d_upper, 1.0, MAX_HILL_SLOPE]
        
        # Fit
        popt, pcov = curve_fit(
            four_param_logistic, x_norm, predictions,
            p0=[a0, d0, c0, b0],
            bounds=(bounds_lower, bounds_upper),
            maxfev=20000
        )
        
        # Calculate R²
        y_pred = four_param_logistic(x_norm, *popt)
        ss_res = np.sum((predictions - y_pred) ** 2)
        ss_tot = np.sum((predictions - np.mean(predictions)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        
        # Convert inflection point back to position relative to junction
        # Since we're now fitting on relative coordinates, c_absolute is just the fitted value
        c_relative_to_junction = x_min + popt[2] * x_range
        
        return {
            'a': popt[0],  # min asymptote
            'd': popt[1],  # max asymptote
            'c': popt[2],  # inflection point (normalized)
            'c_absolute': c_relative_to_junction,  # inflection point (nt from junction, negative = upstream)
            'b': popt[3],  # slope
            'slope_upper_bound': MAX_HILL_SLOPE,
            'slope_at_upper_bound': bool(
                np.isclose(
                    popt[3], MAX_HILL_SLOPE, rtol=0, atol=SLOPE_BOUND_TOLERANCE
                )
            ),
            'r2': r2,
            'n_points': len(positions),
            'x_min': x_min,
            'x_max': x_max
        }
    
    except Exception as e:
        logger.debug(f"4PL fit failed: {e}")
        return None


def process_genome_wide_predictions():
    """
    Process all genome-wide predictions, extract penultimate exon data,
    and fit 4PL curves.
    
    Returns:
        DataFrame with fitted parameters for each transcript
    """
    logger.info("Loading genome...")
    genome = Genome(GENCODE_VERSION)
    
    # Find all prediction files
    prediction_files = list(GW_PREDICTIONS_DIR.glob("*_ptc_predictions.csv"))
    logger.info(f"Found {len(prediction_files)} prediction files")
    
    results = []
    skipped_no_exons = 0
    skipped_no_data = 0
    skipped_fit_failed = 0
    
    for pred_file in tqdm(prediction_files, desc="Processing transcripts"):
        try:
            # Load predictions
            df_pred = pd.read_csv(pred_file)
            
            if len(df_pred) == 0:
                continue
            
            gene_name = df_pred['gene_name'].iloc[0]
            transcript_id = df_pred['transcript_id'].iloc[0]
            
            # Get transcript from genome
            try:
                transcript = genome.transcripts[transcript_id]
            except KeyError:
                # Try without version number
                transcript_id_base = transcript_id.split('.')[0]
                try:
                    transcript = genome.transcripts[transcript_id_base]
                except KeyError:
                    logger.debug(f"Transcript {transcript_id} not found in genome")
                    continue
            
            # Get penultimate exon region
            pe_info = get_penultimate_exon_region(transcript)
            if pe_info is None:
                skipped_no_exons += 1
                continue
            
            penultimate_junction, pe_start, pe_end = pe_info
            
            # Filter predictions to penultimate exon region
            pe_mask = (df_pred['ptc_position'] >= pe_start) & (df_pred['ptc_position'] <= pe_end)
            df_pe = df_pred[pe_mask]
            
            if len(df_pe) < MIN_POINTS_FOR_FIT:
                skipped_no_data += 1
                continue
            
            # Fit 4PL curve
            positions = df_pe['ptc_position'].values
            predictions = df_pe['prediction'].values
            
            # Convert positions to relative coordinates for fitting
            positions_relative = positions - penultimate_junction
            
            fit_result = fit_4pl_to_penultimate_exon(positions_relative, predictions, penultimate_junction)
            
            if fit_result is None:
                skipped_fit_failed += 1
                continue
            
            # Store results
            results.append({
                'gene_name': gene_name,
                'transcript_id': transcript_id,
                'penultimate_junction': penultimate_junction,
                'pe_start': pe_start,
                'pe_end': pe_end,
                'num_exons': df_pred['num_exons'].iloc[0] if 'num_exons' in df_pred.columns else None,
                'cds_length': df_pred['cds_length'].iloc[0] if 'cds_length' in df_pred.columns else None,
                **fit_result
            })
            
        except Exception as e:
            logger.debug(f"Error processing {pred_file.name}: {e}")
            continue
    
    logger.info(f"Successfully fitted {len(results)} transcripts")
    logger.info(f"Skipped: {skipped_no_exons} (insufficient exons), "
                f"{skipped_no_data} (insufficient data), "
                f"{skipped_fit_failed} (fit failed)")
    
    return pd.DataFrame(results)


def load_example_penultimate_data(gene_name, genome, df_full=None):
    """
    Load prediction data for a specific gene's penultimate exon region.
    
    Args:
        gene_name: Name of the gene
        genome: genome_kit Genome object
        df_full: Full DataFrame with fitted parameters (optional)
    
    Returns:
        tuple: (positions, predictions, penultimate_junction, fit_params) or None if not found
    """
    # Find prediction file for this gene
    pred_files = list(GW_PREDICTIONS_DIR.glob(f"{gene_name}_*_ptc_predictions.csv"))
    
    if len(pred_files) == 0:
        logger.warning(f"No prediction file found for {gene_name}")
        return None
    
    # Load first matching file
    df_pred = pd.read_csv(pred_files[0])
    
    if len(df_pred) == 0:
        return None
    
    transcript_id = df_pred['transcript_id'].iloc[0]
    
    # Get transcript
    try:
        transcript = genome.transcripts[transcript_id]
    except KeyError:
        transcript_id_base = transcript_id.split('.')[0]
        try:
            transcript = genome.transcripts[transcript_id_base]
        except KeyError:
            return None
    
    # Get penultimate exon region
    pe_info = get_penultimate_exon_region(transcript)
    if pe_info is None:
        return None
    
    penultimate_junction, pe_start, pe_end = pe_info
    
    # Filter to penultimate exon region
    pe_mask = (df_pred['ptc_position'] >= pe_start) & (df_pred['ptc_position'] <= pe_end)
    df_pe = df_pred[pe_mask]
    
    if len(df_pe) < MIN_POINTS_FOR_FIT:
        return None
    
    # Convert positions to distance from junction (negative = upstream)
    positions_from_junction = df_pe['ptc_position'].values - penultimate_junction
    predictions = df_pe['prediction'].values
    
    # Get fitted parameters if available
    fit_params = None
    if df_full is not None:
        # Find this gene's fitted parameters
        gene_mask = df_full['gene_name'] == gene_name
        if gene_mask.any():
            gene_fit = df_full[gene_mask].iloc[0]
            fit_params = {
                'A': gene_fit['a'],
                'D': gene_fit['d'],
                'C': gene_fit['c_absolute'],   # junction-relative, for display
                'c_norm': gene_fit['c'],        # normalized c used during fitting
                'B': gene_fit['b'],
                'r2': gene_fit['r2'],
                'x_min': gene_fit['x_min'],     # normalization bounds from fitting
                'x_max': gene_fit['x_max'],
            }
    
    return positions_from_junction, predictions, penultimate_junction, fit_params


def plot_parameter_distributions(df, df_full=None):
    """
    Create a 3x2 subplot showing example PE curves and distributions of 4PL parameters.
    
    Args:
        df: DataFrame with fitted parameters for plotting
        df_full: Full DataFrame with all metadata (for finding examples)
    
    Returns:
        matplotlib figure and dict with data for each panel
    """
    fig = plt.figure(figsize=FIGURE_SIZE)
    
    # Create grid: 2 example plots on top row, 4 parameter distributions below
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1], hspace=0.4, wspace=0.3)
    
    # Load genome for example plots
    genome = Genome(GENCODE_VERSION)
    
    # Dictionary to store data for Excel export
    panel_data = {}
    
    # Panel labels (a, b, c, ...)
    panel_labels = iter('abcdef')

    # Top row: Example penultimate exon plots
    for idx, gene_name in enumerate(EXAMPLE_GENES):
        ax = fig.add_subplot(gs[0, idx])
        ax.text(-0.05, 1.05, next(panel_labels), transform=ax.transAxes,
                fontsize=14, fontweight='bold', va='top', ha='right')
        
        example_data = load_example_penultimate_data(gene_name, genome, df_full)
        
        if example_data is not None:
            positions, predictions, junction, fit_params = example_data
            
            # Plot data
            ax.scatter(positions, predictions, c=COLOURS[1], s=20, alpha=0.6, label='Predictions')
            ax.axvline(0, color=COLOURS[2], linestyle='--', linewidth=1.5, 
                      alpha=0.8, label='Last exon junction')
            ax.axvline(-55, color=COLOURS[2], linestyle=':', linewidth=1.5,
                      alpha=0.8, label='55 nt rule')
            
            # Plot fitted curve if available
            if fit_params is not None:
                # Generate curve points in junction-relative coordinates
                x_curve = np.linspace(positions.min(), positions.max(), 100)
                # Normalize using the exact bounds from fitting
                x_range = fit_params['x_max'] - fit_params['x_min']
                x_norm = (x_curve - fit_params['x_min']) / x_range
                # Apply 4PL with the stored normalized c
                y_curve = four_param_logistic(
                    x_norm, fit_params['A'], fit_params['D'],
                    fit_params['c_norm'], fit_params['B']
                )
                ax.plot(x_curve, y_curve, color=CONTRASTING_3_COLOURS[2], linewidth=2,
                       label=f'4PL fit (R²={fit_params["r2"]:.2f})')
                # Add parameter text
                param_text = (
                    f'a={fit_params["A"]:.2f}\n'
                    f'd={fit_params["D"]:.2f}\n'
                    f'c={fit_params["C"]:.0f}\n'
                    f'b={fit_params["B"]:.2f}'
                )
                ax.text(0.02, 0.98, param_text, transform=ax.transAxes,
                       verticalalignment='top', fontsize=8,
                       bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            
            ax.set_xlabel('Distance from last exon junction (nt)', fontsize=10)
            ax.set_ylabel('NMD efficiency', fontsize=10)
            ax.set_title(f'{gene_name} penultimate exon', fontsize=11, fontweight='bold')
            ax.legend(fontsize=8, loc='best')
            ax.grid(True, alpha=0.3)
            
            # Store data for Excel
            panel_data[f'Example_{gene_name}'] = pd.DataFrame({
                'position_from_junction': positions,
                'nmd_efficiency': predictions
            })
        else:
            ax.text(0.5, 0.5, f'{gene_name}\ndata not available', 
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title(f'{gene_name} penultimate exon', fontsize=11, fontweight='bold')
    
    # Bottom 2 rows: Parameter distribution histograms (2x2 grid)
    axes = [fig.add_subplot(gs[i+1, j]) for i in range(2) for j in range(2)]
    
    # Parameter names and descriptions
    params = [
        ('a', 'Minimum Asymptote (A)', 'Lower plateau'),
        ('d', 'Maximum Asymptote (D)', 'Upper plateau'),
        ('c_absolute', 'Inflection Point (C)', 'Distance upstream from junction (nt)'),
        ('b', 'Slope (B)', 'Steepness')
    ]
    
    # Filter out extreme outliers for better visualization (keep 99% of data)
    for idx, (param, title, xlabel) in enumerate(params):
        ax = axes[idx]
        ax.text(-0.05, 1.05, next(panel_labels), transform=ax.transAxes,
                fontsize=14, fontweight='bold', va='top', ha='right')
        
        data = df[param].dropna()
        
        # Remove extreme outliers (beyond 1st and 99th percentile)
        q01 = data.quantile(0.01)
        q99 = data.quantile(0.99)
        data_filtered = data[(data >= q01) & (data <= q99)]
        
        # Plot histogram
        ax.hist(data_filtered, bins=50, color=COLOURS[0], alpha=0.7, edgecolor='black')
        
        # Add median line
        median_val = data_filtered.median()
        ax.axvline(median_val, color='red', linestyle='--', linewidth=2, 
                   label=f'Median: {median_val:.2f}')
        
        # Statistics text
        stats_text = (f'n = {len(data_filtered)}\n'
                     f'Mean: {data_filtered.mean():.2f}\n'
                     f'Std: {data_filtered.std():.2f}')
        ax.text(0.95, 0.95, stats_text, transform=ax.transAxes,
                verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
                fontsize=9)
        
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel('Count', fontsize=11)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        
        # Store histogram data for Excel
        hist_counts, hist_bins = np.histogram(data_filtered, bins=50)
        bin_centers = (hist_bins[:-1] + hist_bins[1:]) / 2
        panel_data[f'Param_{param}'] = pd.DataFrame({
            'bin_center': bin_centers,
            'count': hist_counts
        })
    
    return fig, panel_data


def plot_from_tables(df_full, example_tables, container=None,
                     panel_labels=tuple("abcdef")):
    """Plot fitted examples and parameter distributions from cached tables."""
    owns_figure = container is None
    figure = plt.figure(figsize=FIGURE_SIZE) if owns_figure else container
    grid = figure.add_gridspec(3, 2, hspace=0.42, wspace=0.25)
    axes = [figure.add_subplot(grid[row, column])
            for row in range(3) for column in range(2)]

    for index, gene_name in enumerate(EXAMPLE_GENES):
        axis = axes[index]
        example = example_tables[gene_name]
        positions = example["position_from_junction"].to_numpy()
        predictions = example["nmd_efficiency"].to_numpy()
        fit = df_full.loc[df_full["gene_name"].eq(gene_name)].iloc[0]
        x_curve = np.linspace(positions.min(), positions.max(), 100)
        x_norm = (x_curve - fit["x_min"]) / (fit["x_max"] - fit["x_min"])
        y_curve = four_param_logistic(
            x_norm, fit["a"], fit["d"], fit["c"], fit["b"]
        )

        axis.scatter(
            positions, predictions, c=COLOURS[1], s=20, alpha=0.6,
            label="Predictions",
        )
        axis.axvline(
            0, color=COLOURS[2], linestyle="--", linewidth=1.5,
            alpha=0.8, label="Last exon junction",
        )
        axis.axvline(
            -55, color=COLOURS[2], linestyle=":", linewidth=1.5,
            alpha=0.8, label="55 nt rule",
        )
        axis.plot(
            x_curve, y_curve, color=CONTRASTING_3_COLOURS[2], linewidth=2,
            label=f"4PL fit (R²={fit['r2']:.2f})",
        )
        axis.text(
            0.02, 0.98,
            f"a={fit['a']:.2f}\nd={fit['d']:.2f}\n"
            f"c={fit['c_absolute']:.0f}\nb={fit['b']:.2f}",
            transform=axis.transAxes, va="top", fontsize=8,
            bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
        )
        axis.set_xlabel("Distance from last exon junction (nt)", fontsize=10)
        axis.set_ylabel("NMD efficiency", fontsize=10)
        axis.set_title(
            f"{panel_labels[index]}  {gene_name} genome-wide predicted profile",
            fontsize=11, fontweight="bold",
        )
        axis.legend(fontsize=8, loc="best")
        axis.grid(True, alpha=0.3)

    params = [
        ("a", "Genome-wide upstream-plateau estimates (a)", "Upstream plateau"),
        ("d", "Genome-wide junction-proximal plateau estimates (d)", "Junction-proximal plateau"),
        ("c_absolute", "Genome-wide inflection-point estimates (c)",
         "Distance upstream from junction (nt)"),
        ("b", "Genome-wide Hill-slope estimates (b)", "Hill slope"),
    ]
    for index, (parameter, title, xlabel) in enumerate(params, start=2):
        axis = axes[index]
        values = df_full[parameter].dropna()
        lower, upper = values.quantile([0.01, 0.99])
        values = values.between(lower, upper).loc[lambda mask: mask].index
        filtered = df_full.loc[values, parameter]
        axis.hist(
            filtered, bins=50, color=COLOURS[0], alpha=0.7,
            edgecolor="black",
        )
        median = filtered.median()
        axis.axvline(
            median, color="red", linestyle="--", linewidth=2,
            label=f"Median: {median:.2f}",
        )
        axis.text(
            0.95, 0.95,
            f"n = {len(filtered)}\nMean: {filtered.mean():.2f}\n"
            f"Std: {filtered.std():.2f}",
            transform=axis.transAxes, va="top", ha="right", fontsize=9,
            bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
        )
        axis.set_xlabel(xlabel, fontsize=11)
        axis.set_ylabel("Count", fontsize=11)
        axis.set_title(
            f"{panel_labels[index]}  {title}", fontsize=12,
            fontweight="bold",
        )
        axis.legend(fontsize=9)
        axis.grid(True, alpha=0.3)

    if owns_figure:
        figure.subplots_adjust(left=0.08, right=0.98, bottom=0.07, top=0.96)
    else:
        figure.subplots_adjust(left=0.08, right=0.98, bottom=0.06, top=0.98)
    return figure


def save_source_data(df_full, panel_data, source_path):
    """Save the FigS7 fitted parameters and data used in each plotted panel."""
    with pd.ExcelWriter(source_path, engine="openpyxl") as writer:
        df_full.to_excel(writer, sheet_name="fit_parameters", index=False)
        for sheet_name, data in panel_data.items():
            data.to_excel(writer, sheet_name=sheet_name, index=False)


def load_source_data(source_path):
    """Load cached FigS7 fitted penultimate-exon parameters."""
    return pd.read_excel(source_path, sheet_name="fit_parameters")


def main(figure_label=None, figure_number=None, regenerate=False):
    """Generate FigS7 through the manuscript figure API."""
    paths = get_paths(
        SCRIPT_NAME,
        figure_label=figure_label,
        figure_number=figure_number,
        source_data_ext=".xlsx",
    )
    if paths.is_manuscript_mode and paths.source_data.exists() and not regenerate:
        logger.info(f"Loading cached source data from {paths.source_data}")
        df_full = load_source_data(paths.source_data)
    elif SUPPL_TABLE.exists() and not regenerate:
        logger.info(f"Loading shared fit table from {SUPPL_TABLE}")
        df_full = pd.read_csv(SUPPL_TABLE)
    else:
        logger.info("Processing genome-wide penultimate-exon predictions...")
        df_full = process_genome_wide_predictions()
        if df_full.empty:
            raise RuntimeError("No penultimate-exon profiles could be fitted")
        SUPPL_TABLE.parent.mkdir(parents=True, exist_ok=True)
        df_full.to_csv(SUPPL_TABLE, index=False)
        logger.info(f"Full fit table saved to {SUPPL_TABLE}")

    df_plot = df_full[["a", "d", "c_absolute", "b"]].copy()
    figure, panel_data = plot_parameter_distributions(df_plot, df_full)
    figure.savefig(paths.figure_png, dpi=DPI, bbox_inches="tight")
    figure.savefig(paths.figure_pdf, bbox_inches="tight")
    plt.close(figure)

    if not paths.is_manuscript_mode or regenerate or not paths.source_data.exists():
        save_source_data(df_full, panel_data, paths.source_data)
        logger.info(f"Source data saved to {paths.source_data}")
    
    # Print summary statistics
    logger.info("\n" + "="*60)
    logger.info("SUMMARY STATISTICS")
    logger.info("="*60)
    logger.info(f"Total transcripts fitted: {len(df_full)}")
    logger.info(f"\nParameter statistics:")
    for param in ['a', 'd', 'c_absolute', 'b']:
        data = df_full[param].dropna()
        logger.info(f"\n{param}:")
        logger.info(f"  Mean ± SD: {data.mean():.3f} ± {data.std():.3f}")
        logger.info(f"  Median: {data.median():.3f}")
        logger.info(f"  Range: [{data.min():.3f}, {data.max():.3f}]")
    
    # R² statistics from full data
    if 'r2' in df_full.columns:
        r2_data = df_full['r2'].dropna()
        logger.info(f"\nR²:")
        logger.info(f"  Mean ± SD: {r2_data.mean():.3f} ± {r2_data.std():.3f}")
        logger.info(f"  Median: {r2_data.median():.3f}")
        logger.info(f"  Range: [{r2_data.min():.3f}, {r2_data.max():.3f}]")
        
        # Report quality metrics
        good_fits = df_full[df_full['r2'] >= 0.7]
        excellent_fits = df_full[df_full['r2'] >= 0.9]
        logger.info(f"\nFit quality:")
        logger.info(f"  R² ≥ 0.7: {len(good_fits)} ({100*len(good_fits)/len(df_full):.1f}%)")
        logger.info(f"  R² ≥ 0.9: {len(excellent_fits)} ({100*len(excellent_fits)/len(df_full):.1f}%)")
    
    logger.success(f"FigS7 saved to {paths.figure_png}")


if __name__ == "__main__":
    main()
