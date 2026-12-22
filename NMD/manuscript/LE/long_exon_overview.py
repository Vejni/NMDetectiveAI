"""
Plot comparison of DMS Long Exon data vs PTC TCGA data by exon length.

This script creates two main visualizations:
1. Faceted scatter plots comparing DMS and PTC data across different exon lengths
   with linear regression fits and confidence intervals
2. Violin plots showing the distribution of NMDeff by exon length for both datasets

The script follows the analysis from notebook 02_DMS_normalise.ipynb for Long Exon data.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.nonparametric.smoothers_lowess import lowess
from loguru import logger
import pickle
import torch
from torch.utils.data import DataLoader

from NMD.config import (
    COLOURS,
    CONTRASTING_2_COLOURS,
    PROCESSED_DATA_DIR,
    INTERIM_DATA_DIR,
    MODELS_DIR
)
from NMD.manuscript import figstyle
from NMD.manuscript.output import get_paths
from NMD.modeling.models.NMDetectiveAI import NMDetectiveAI
from NMD.modeling.SequenceDataset import SequenceDataset
from NMD.utils import load_model, collate_fn
from NMD.modeling.TrainerConfig import TrainerConfig


# ============================================================================
# CONFIGURATION - Define all paths and parameters here
# ============================================================================

# Input paths
SCRIPT_NAME = "long_exon_overview"
DMS_LE_FILE = PROCESSED_DATA_DIR / "DMS_LE/fitness.csv"
DMS_LE_ALL_POSITIONS_DIR = PROCESSED_DATA_DIR / "DMS_LE_all_positions"
PTC_FILE = INTERIM_DATA_DIR / "PTC" / "somatic_TCGA.csv"
MODEL_PATH = MODELS_DIR / "NMDetectiveAI.pt"

# Exon lengths to plot (in order)
SELECTED_EXON_LENGTHS = ['500bps', '750bps', '2500bps']

# Sublibrary ranges for PTC data matching
SUBLIB_RANGES = {
    '125bps': (115, 135),
    '125-250bps': (115, 275),
    '250bps': (225, 275),
    '500bps': (400, 600),
    '750bps': (650, 850),
    '1000bps': (850, 1150),
    '1500bps': (1250, 1750),
    '2500bps': (2250, 2750),
    '3000bps': (2750, 3250),
    '3426bps': (3250, 5000),
}

# Plot aesthetics
STOP_COLORS = {
    'UAA': 'red',
    'UAG': 'blue',
    'UGA': 'green'
}

DMS_COLOR = COLOURS[1]
TCGA_COLOR = 'lightgray'
PREDICTION_COLOR = CONTRASTING_2_COLOURS[1]  # Color for AI predictions

DPI = 300

# ============================================================================
# DATA PROCESSING
# ============================================================================

def load_and_predict_all_positions():
    """
    Load all possible DMS LE positions and run NMDetectiveAI predictions.
    
    Returns:
        pd.DataFrame: DataFrame with predictions for all positions
    """
    logger.info("Loading DMS LE all positions data...")
    
    # Check if the data exists
    sequences_file = DMS_LE_ALL_POSITIONS_DIR / "processed_sequences.pkl"
    fitness_file = DMS_LE_ALL_POSITIONS_DIR / "fitness.csv"
    
    if not sequences_file.exists() or not fitness_file.exists():
        logger.warning("DMS LE all positions data not found. Please run: python -m NMD.data.DMS generate-dms-le-all-positions")
        return None
    
    # Load sequences and metadata
    with open(sequences_file, "rb") as f:
        sequences = pickle.load(f)
    metadata = pd.read_csv(fitness_file)
    
    logger.info(f"Loaded {len(sequences)} sequences for prediction")
    
    # Setup model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = TrainerConfig()
    model = NMDetectiveAI(
        hidden_dims=config.dnn_hidden_dims,
        dropout=config.dnn_dropout,
        random_init=config.random_init,
        use_mlm=config.Orthrus_MLM,
        activation_function=config.activation_function,
        use_layer_norm=config.use_layer_norm,
    ).to(device)
    
    # Load trained weights
    if not MODEL_PATH.exists():
        logger.error(f"Model not found at {MODEL_PATH}")
        return None
    
    load_model(model, MODEL_PATH, device=device)
    model.eval()
    logger.info(f"Loaded model from {MODEL_PATH}")
    
    # Create dataset and dataloader
    dummy_df = pd.DataFrame({"y": [0] * len(sequences)})
    eval_dataset = SequenceDataset(dummy_df, sequences, label_col="y")
    eval_loader = DataLoader(eval_dataset, batch_size=8, collate_fn=collate_fn)
    
    # Run predictions
    predictions = []
    with torch.no_grad():
        for batch_sequences, batch_lengths, _ in eval_loader:
            batch_sequences = batch_sequences.to(device)
            batch_lengths = batch_lengths.to(device)
            outputs = model(batch_sequences, batch_lengths)
            predictions.extend(outputs.cpu().numpy().flatten())
    
    # Add predictions to metadata
    metadata['NMDeff_Predicted'] = predictions
    
    logger.info(f"Generated {len(predictions)} predictions")
    logger.info(f"Prediction range: [{np.min(predictions):.3f}, {np.max(predictions):.3f}]")
    
    return metadata


def process_data():
    """
    Process DMS Long Exon and PTC TCGA data for comparison.
    
    Returns:
        tuple: (dms_df, ptc_df) - processed DataFrames ready for plotting
    """
    logger.info("Starting data processing...")
    
    # -------------------------------------------------------------------------
    # 1. Load DMS Long Exon data
    # -------------------------------------------------------------------------
    logger.info(f"Loading DMS Long Exon data from {DMS_LE_FILE}")
    dms = pd.read_csv(DMS_LE_FILE)
    logger.info(f"Loaded {len(dms)} DMS Long Exon variants")
    
    # -------------------------------------------------------------------------
    # 2. Load PTC TCGA data
    # -------------------------------------------------------------------------
    logger.info(f"Loading PTC TCGA data from {PTC_FILE}")
    ptc_df = pd.read_csv(PTC_FILE)
    logger.info(f"Loaded {len(ptc_df)} PTC variants")
    
    # Filter PTC data
    ptc_df = ptc_df[ptc_df.Last_Exon == False]
    ptc_df = ptc_df[ptc_df.Penultimate_Exon == False]
    ptc_df = ptc_df[ptc_df.Start_Prox == False]
    ptc_df = ptc_df[ptc_df.Ref != "-"]
    ptc_df = ptc_df[ptc_df.Alt != "-"]
    logger.info(f"After filtering PTC data: {len(ptc_df)} variants")
    
    # -------------------------------------------------------------------------
    # 3. Process DMS data
    # -------------------------------------------------------------------------
    logger.info("Processing DMS Long Exon data...")
    
    # Calculate stop codon position
    dms['stop_down_123nt'] = (dms.stop_type + dms.down_123nt).str.replace("U", "T")
    dms['stop_pos'] = dms.apply(lambda row: row.nt_seq.find(row.stop_down_123nt), axis=1)
    
    # Calculate PTC-EJC distance
    dms["PTC_EJC_dist"] = dms["exon_length"].str.replace("bps", "").astype(int) - dms["stop_pos"]
    
    # Calculate relative position
    dms["rel_pos"] = dms["PTC_EJC_dist"] / dms["exon_length"].str.replace("bps", "").astype(int)
    
    # -------------------------------------------------------------------------
    # 4. Process PTC data for comparison
    # -------------------------------------------------------------------------
    logger.info("Processing PTC data for comparison...")
    
    # Create temporary dataframe with relevant columns
    ptc_comparison = ptc_df[["PTC_CDS_exon_length", "PTC_EJC_dist", "NMDeff", "NMDeff_Norm"]].copy()
    
    # Calculate relative position
    ptc_comparison["rel_pos"] = ptc_comparison["PTC_EJC_dist"] / ptc_comparison["PTC_CDS_exon_length"]
    
    logger.info(f"PTC data ready for comparison: {len(ptc_comparison)} variants")
    
    return dms, ptc_comparison


# ============================================================================
# PANEL TABLES
# ============================================================================

def build_panel_tables(dms, ptc_comparison, predictions_df):
    """Per exon length, the DMS, TCGA and NMDetective-AI values in one long table.

    This is the layout of the submitted Source Data (Fig3b.xlsx, one sheet per
    exon length); the plot is drawn from these tables only.
    """
    tables = {}
    for exon_len in SELECTED_EXON_LENGTHS:
        exon_data = dms[dms['exon_length'] == exon_len]
        dms_data = exon_data[['PTC_EJC_dist', 'NMDeff']].rename(columns={'NMDeff': 'value'})
        dms_data['data_type'] = 'DMS'

        min_len, max_len = SUBLIB_RANGES[exon_len]
        ptc_sublib = ptc_comparison[
            (ptc_comparison['PTC_CDS_exon_length'] >= min_len)
            & (ptc_comparison['PTC_CDS_exon_length'] <= max_len)
        ]
        # PTC-EJC distances larger than the exon are inconsistent records
        ptc_sublib = ptc_sublib[ptc_sublib['PTC_EJC_dist'] <= ptc_sublib['PTC_CDS_exon_length']]
        tcga_data = ptc_sublib[['PTC_EJC_dist', 'NMDeff_Norm']].rename(columns={'NMDeff_Norm': 'value'})
        tcga_data['data_type'] = 'TCGA'

        pred_data = pd.DataFrame()
        if predictions_df is not None:
            pred_subset = predictions_df[predictions_df['exon_length'] == exon_len]
            pred_data = pred_subset[['PTC_EJC_dist', 'NMDeff_Predicted']].rename(
                columns={'NMDeff_Predicted': 'value'})
            pred_data['data_type'] = 'AI_prediction'

        tables[f'exon_{exon_len}'] = pd.concat([dms_data, tcga_data, pred_data], ignore_index=True)
    return tables


# ============================================================================
# PLOTTING FUNCTIONS
# ============================================================================

def _linear_fit(x, y, x_range, with_ci=False):
    """Least-squares line (as np.polyfit) and, optionally, its 95% confidence band."""
    slope, intercept = np.polyfit(x, y, 1)
    fit = slope * x_range + intercept
    if not with_ci:
        return slope, intercept, fit, None
    n = len(x)
    mse = np.sum((y - (slope * x + intercept)) ** 2) / (n - 2)
    sxx = np.sum((x - x.mean()) ** 2)
    ci = stats.t.ppf(0.975, n - 2) * np.sqrt(mse * (1 / n + (x_range - x.mean()) ** 2 / sxx))
    return slope, intercept, fit, ci


def _ai_vs_dms(x_dms, y_dms, x_pred, y_pred):
    """NMDetective-AI agreement with DMS: Spearman rho with the per-position DMS
    medians and squared Pearson r with a LOESS fit (frac 0.3) of those medians."""
    dms_at_position = (
        pd.DataFrame({'pos': x_dms, 'v': y_dms}).groupby('pos', as_index=False)['v'].median()
        .sort_values('pos')
    )
    curve = pd.DataFrame({'pos': x_pred, 'v': y_pred}).sort_values('pos')
    pos = dms_at_position['pos'].to_numpy()
    values = dms_at_position['v'].to_numpy()
    ai_at_dms = np.interp(pos, curve['pos'].to_numpy(), curve['v'].to_numpy())
    loess = lowess(values, pos, frac=0.3, return_sorted=True)
    loess_at_dms = np.interp(pos, loess[:, 0], loess[:, 1])
    rho = stats.spearmanr(ai_at_dms, values).statistic
    shape_r2 = stats.pearsonr(ai_at_dms, loess_at_dms).statistic ** 2
    return rho, shape_r2


def _fit_text(slope_per_100, intercept):
    sign = '+' if intercept >= 0 else '\u2212'
    return f'{slope_per_100:.3f} per 100 nt {sign} {abs(intercept):.3f}'


def plot_combined_figure(tables):
    """Fig. 3b: DMS and NMDetective-AI construct scans with DMS and TCGA linear fits.

    `tables` maps 'exon_<length>' to the long table of build_panel_tables. TCGA PTCs
    are not drawn; their linear fit and its 95% confidence band are.
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig, axes = figstyle.figure("Fig3", "b", nrows=1, ncols=3, sharey=True)

    # Common y-axis limits over every value in the tables (as submitted)
    all_values = np.concatenate([t['value'].to_numpy() for t in tables.values()])
    pad = (all_values.max() - all_values.min()) * 0.05
    ylim = (all_values.min() - pad, all_values.max() + pad)

    point_rows, line_rows, stat_rows = [], [], []
    for i, (ax, exon_len) in enumerate(zip(axes, SELECTED_EXON_LENGTHS)):
        table = tables[f'exon_{exon_len}']
        length_nt = int(exon_len.replace('bps', ''))
        dms = table[table['data_type'] == 'DMS']
        tcga = table[table['data_type'] == 'TCGA']
        pred = table[table['data_type'] == 'AI_prediction']

        x_dms = -dms['PTC_EJC_dist'].to_numpy(dtype=float)
        y_dms = dms['value'].to_numpy()
        x_pred = (pred['PTC_EJC_dist'] - (pred['PTC_EJC_dist'].max() + 1)).to_numpy(dtype=float)
        y_pred = pred['value'].to_numpy()
        x_tcga = -tcga['PTC_EJC_dist'].to_numpy(dtype=float)
        y_tcga = tcga['value'].to_numpy()

        ax.scatter(x_pred, y_pred, s=1.2, color=figstyle.AI_COLOR, alpha=0.5,
                   linewidths=0, zorder=2, rasterized=False)
        ax.scatter(x_dms, y_dms, s=4, color=figstyle.DMS_COLOR, alpha=0.75,
                   linewidths=0, zorder=3)

        x_range = np.linspace(x_dms.min(), x_dms.max(), 100)
        dms_slope, dms_intercept, dms_fit, _ = _linear_fit(x_dms, y_dms, x_range)
        ax.plot(x_range, dms_fit, color='darkgoldenrod', linewidth=0.9, zorder=4)

        x_range_tcga = np.linspace(x_tcga.min(), x_tcga.max(), 100)
        tcga_slope, tcga_intercept, tcga_fit, tcga_ci = _linear_fit(
            x_tcga, y_tcga, x_range_tcga, with_ci=True)
        ax.fill_between(x_range_tcga, tcga_fit - tcga_ci, tcga_fit + tcga_ci,
                        color='darkgray', alpha=0.25, linewidth=0, zorder=1)
        ax.plot(x_range_tcga, tcga_fit, color='dimgray', linewidth=0.9,
                linestyle='--', zorder=4)

        dms_r = np.corrcoef(x_dms, y_dms)[0, 1]
        tcga_r = np.corrcoef(x_tcga, y_tcga)[0, 1]
        ai_rho, ai_shape_r2 = _ai_vs_dms(x_dms, y_dms, x_pred, y_pred)

        box = dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor='none', alpha=0.8)
        ax.text(0.03, 0.97,
                f'DMS (n = {len(dms)}): r = {dms_r:.3f}\n'
                f'   fit {_fit_text(dms_slope * 100, dms_intercept)}\n'
                f'TCGA (n = {len(tcga)}): r = {tcga_r:.3f}\n'
                f'   fit {_fit_text(tcga_slope * 100, tcga_intercept)}',
                transform=ax.transAxes, ha='left', va='top', fontsize=figstyle.SMALL_PT,
                linespacing=1.15, zorder=5, bbox=box)
        ax.text(0.03, 0.03,
                f'NMDetective-AI (n = {len(pred)}) vs DMS:\n'
                f'   \u03c1 = {ai_rho:.3f}, shape r\u00b2 = {ai_shape_r2:.3f}',
                transform=ax.transAxes, ha='left', va='bottom', fontsize=figstyle.SMALL_PT,
                linespacing=1.15, zorder=5, bbox=box)

        ax.set_title(f'Exon length: {length_nt} nt', fontsize=figstyle.BASE_PT)
        ax.set_xlabel('PTC\u2013EJC distance (nt)')
        if i == 0:
            ax.set_ylabel('NMD efficiency')
        ax.set_ylim(ylim)
        ax.grid(True, alpha=0.3)
        if i > 0:
            ax.tick_params(axis='y', left=False, labelleft=False)

        label = f'{length_nt} nt'
        point_rows += [
            pd.DataFrame({'exon_length': label, 'series': 'DMS',
                          'PTC_EJC_dist (nt)': dms['PTC_EJC_dist'].to_numpy(),
                          'x plotted (nt)': x_dms, 'NMD efficiency': y_dms,
                          'drawn': 'point'}),
            pd.DataFrame({'exon_length': label, 'series': 'NMDetective-AI construct scan',
                          'PTC_EJC_dist (nt)': pred['PTC_EJC_dist'].to_numpy(),
                          'x plotted (nt)': x_pred, 'NMD efficiency': y_pred,
                          'drawn': 'point'}),
            pd.DataFrame({'exon_length': label, 'series': 'TCGA',
                          'PTC_EJC_dist (nt)': tcga['PTC_EJC_dist'].to_numpy(),
                          'x plotted (nt)': x_tcga, 'NMD efficiency': y_tcga,
                          'drawn': 'not drawn; input of the TCGA fit'}),
        ]
        line_rows += [
            pd.DataFrame({'exon_length': label, 'line': 'DMS linear fit', 'x (nt)': x_range,
                          'fit': dms_fit, '95% CI low': np.nan, '95% CI high': np.nan}),
            pd.DataFrame({'exon_length': label, 'line': 'TCGA linear fit', 'x (nt)': x_range_tcga,
                          'fit': tcga_fit, '95% CI low': tcga_fit - tcga_ci,
                          '95% CI high': tcga_fit + tcga_ci}),
        ]
        stat_rows.append({
            'exon_length': label,
            'TCGA exon length bin (nt)': f'{SUBLIB_RANGES[exon_len][0]}-{SUBLIB_RANGES[exon_len][1]}',
            'DMS n': len(dms), 'TCGA n': len(tcga), 'NMDetective-AI n': len(pred),
            'DMS slope per 100 nt': dms_slope * 100, 'DMS intercept': dms_intercept,
            'DMS Pearson r': dms_r,
            'TCGA slope per 100 nt': tcga_slope * 100, 'TCGA intercept': tcga_intercept,
            'TCGA Pearson r': tcga_r,
            'NMDetective-AI vs DMS Spearman rho': ai_rho,
            'NMDetective-AI vs DMS LOESS shape r2': ai_shape_r2,
        })

    handles = [
        Line2D([], [], marker='o', linestyle='none', markersize=2.5,
               markerfacecolor=figstyle.DMS_COLOR, markeredgewidth=0, label='DMS'),
        Line2D([], [], marker='o', linestyle='none', markersize=2,
               markerfacecolor=figstyle.AI_COLOR, markeredgewidth=0,
               label='NMDetective-AI (all PTC positions)'),
        Line2D([], [], color='darkgoldenrod', linewidth=0.9, label='DMS linear fit'),
        (Patch(facecolor='darkgray', alpha=0.25, linewidth=0),
         Line2D([], [], color='dimgray', linewidth=0.9, linestyle='--')),
    ]
    labels = [h.get_label() for h in handles[:3]] + ['TCGA linear fit \u00b1 95% CI']
    fig.legend(handles, labels, loc='outside upper center', ncol=4, columnspacing=1.2)

    figstyle.attach_data(fig, {
        '3b points': pd.concat(point_rows, ignore_index=True),
        '3b fits': pd.concat(line_rows, ignore_index=True),
        '3b statistics': pd.DataFrame(stat_rows),
    })
    return fig

# ============================================================================
# MAIN FUNCTION
# ============================================================================

def main(
    figure_label: str | None = None,
    figure_number: str | None = None,
    regenerate: bool = False,
):
    """Generate Fig. 3b.

    Args:
        figure_label: Panel label when called from the manuscript app.
        figure_number: Figure number when called from the manuscript app.
        regenerate: If False and source data exists, draw from it (no recomputation,
            the source data file is not rewritten).
    """
    paths = get_paths(
        script_name=SCRIPT_NAME,
        figure_label=figure_label,
        figure_number=figure_number,
        source_data_ext=".xlsx",
    )

    if not regenerate and paths.source_data.exists():
        logger.info(f"Loading existing source data from {paths.source_data}")
        tables = pd.read_excel(paths.source_data, sheet_name=None)
    else:
        dms, ptc_comparison = process_data()
        predictions_df = load_and_predict_all_positions()
        if predictions_df is None:
            raise RuntimeError("NMDetective-AI predictions for all positions are required")
        tables = build_panel_tables(dms, ptc_comparison, predictions_df)
        paths.source_data.parent.mkdir(parents=True, exist_ok=True)
        with pd.ExcelWriter(paths.source_data, engine='openpyxl') as writer:
            for sheet_name, table in tables.items():
                table.to_excel(writer, sheet_name=sheet_name, index=False)
        logger.info(f"Source data saved to {paths.source_data}")

    fig = plot_combined_figure(tables)
    pdf = figstyle.save(fig, "Fig3", "b")
    logger.success(f"Fig. 3b saved: {pdf}")


if __name__ == "__main__":
    main()
