"""
Radar plots comparing DMS and TCGA regression parameters across exon lengths.

Creates two radar plots showing:
1. Intercept values for DMS and TCGA across different exon lengths
2. Slope values (per 100nt) for DMS and TCGA across different exon lengths
"""

import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from loguru import logger

import pickle
import torch
from torch.utils.data import DataLoader

from NMD.modeling.SequenceDataset import SequenceDataset
from NMD.modeling.TrainerConfig import TrainerConfig
from NMD.modeling.models.NMDetectiveAI import NMDetectiveAI
from NMD.utils import load_model, collate_fn

from NMD.config import (
    COLOURS,
    PROCESSED_DATA_DIR,
    INTERIM_DATA_DIR,
    MODELS_DIR
)
from NMD.manuscript import figstyle
from NMD.manuscript.output import get_paths


# ============================================================================
# CONFIGURATION
# ============================================================================

# Input paths
SCRIPT_NAME = "long_exon_regression"
DMS_LE_FILE = PROCESSED_DATA_DIR / "DMS_LE/fitness.csv"
PTC_FILE = INTERIM_DATA_DIR / "PTC" / "somatic_TCGA.csv"

PLOT_TITLE = "Linear regression\nparameters by exon length"

# Exon lengths to include
EXON_LENGTHS = ['500bps', '750bps', '1000bps', '1500bps', '2500bps', '3000bps', '3426bps']

# Sublibrary ranges for PTC data matching
SUBLIB_RANGES = {
    '500bps': (450, 550),
    '750bps': (650, 850),
    '1000bps': (850, 1150),
    '1500bps': (1250, 1750),
    '2500bps': (2250, 2750),
    '3000bps': (2750, 3250),
    '3426bps': (3250, 5000),
}

# Colors
DMS_COLOR = COLOURS[1]
TCGA_COLOR = 'darkgray'

# Figure settings
FIGURE_SIZE = (6, 5)
DPI = 300
MODEL_PATH = MODELS_DIR / "NMDetectiveAI.pt"
PTC_SEQUENCES = PROCESSED_DATA_DIR / "PTC" / "somatic_TCGA.pkl"
PREDICTION_COLOR = COLOURS[6] if len(COLOURS) > 6 else "#333333"
# Plot styling
AXIS_LINEWIDTH = 1.8
TICK_WIDTH = 1.4
BASE_FONTSIZE = 14
TITLE_FONTSIZE = 18


# ============================================================================
# DATA PROCESSING
# ============================================================================

def process_data():
    """Process DMS and TCGA data and calculate regression parameters."""
    logger.info("Starting data processing...")
    
    # Load DMS Long Exon data
    logger.info(f"Loading DMS Long Exon data from {DMS_LE_FILE}")
    dms = pd.read_csv(DMS_LE_FILE)
    logger.info(f"Loaded {len(dms)} DMS Long Exon variants")
    
    # Calculate stop codon position
    dms['stop_down_123nt'] = (dms.stop_type + dms.down_123nt).str.replace("U", "T")
    dms['stop_pos'] = dms.apply(lambda row: row.nt_seq.find(row.stop_down_123nt), axis=1)
    dms["PTC_EJC_dist"] = dms["exon_length"].str.replace("bps", "").astype(int) - dms["stop_pos"]
    
    # Load PTC TCGA data
    logger.info(f"Loading PTC TCGA data from {PTC_FILE}")
    ptc_full = pd.read_csv(PTC_FILE)
    logger.info(f"Loaded {len(ptc_full)} PTC variants (full)")

    # Define filter mask (apply after attaching predictions to full table)
    mask = (
        (ptc_full.Last_Exon == False) &
        (ptc_full.Penultimate_Exon == False) &
        (ptc_full.Start_Prox == False) &
        (ptc_full.Ref != "-") &
        (ptc_full.Alt != "-")
    )
    ptc_df = ptc_full[mask].copy()
    logger.info(f"After filtering PTC data: {len(ptc_df)} variants")
    
    # Calculate regression parameters for each exon length
    results = []

    # Try to load PTC sequences and run NMDetective-AI predictions (optional)
    ptc_predictions = None
    if PTC_SEQUENCES.exists() and MODEL_PATH.exists():
        try:
            logger.info(f"Loading PTC sequences from {PTC_SEQUENCES}")
            with open(PTC_SEQUENCES, "rb") as f:
                sequences = pickle.load(f)
            # Ensure sequences length matches the full PTC dataframe
            if len(sequences) == len(ptc_full):
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                cfg = TrainerConfig()
                model = NMDetectiveAI(
                    hidden_dims=cfg.dnn_hidden_dims,
                    dropout=cfg.dnn_dropout,
                    random_init=cfg.random_init,
                    use_mlm=cfg.Orthrus_MLM,
                    activation_function=cfg.activation_function,
                    use_layer_norm=cfg.use_layer_norm,
                ).to(device)

                load_model(model, MODEL_PATH, device=device)
                model.eval()

                # Create dataset and dataloader to predict on all PTCs
                dummy_df = pd.DataFrame({"y": [0] * len(sequences)})
                eval_dataset = SequenceDataset(dummy_df, sequences, label_col="y")
                eval_loader = DataLoader(eval_dataset, batch_size=8, collate_fn=collate_fn)

                preds = []
                with torch.no_grad():
                    for batch_sequences, batch_lengths, _ in eval_loader:
                        batch_sequences = batch_sequences.to(device)
                        batch_lengths = batch_lengths.to(device)
                        outputs = model(batch_sequences, batch_lengths)
                        preds.extend(outputs.cpu().numpy().flatten())

                ptc_predictions = np.array(preds)
                # attach predictions to the full table, then re-derive filtered table
                ptc_full['NMDeff_Predicted'] = ptc_predictions
                ptc_df = ptc_full[mask].copy()
                logger.info(f"Generated NMDetective-AI predictions for {len(preds)} PTCs")
            else:
                logger.warning("PTC sequences length does not match full PTC dataframe; skipping AI predictions")
        except Exception as e:
            logger.warning(f"Failed to generate PTC predictions: {e}")

    
    for exon_len in EXON_LENGTHS:
        # DMS data - handle merged category
        if exon_len == '125-250bps':
            exon_data = dms[dms['exon_length'].isin(['125bps', '250bps'])]
        else:
            exon_data = dms[dms['exon_length'] == exon_len]
        
        if len(exon_data) > 1:
            x = -exon_data['PTC_EJC_dist']
            y = exon_data['NMDeff']
            try:
                (z, cov) = np.polyfit(x, y, 1, cov=True)
                dms_slope = z[0] * 100  # Convert to per 100nt
                dms_intercept = z[1]
                # standard errors: sqrt of diagonal of covariance
                dms_slope_se = np.sqrt(cov[0, 0]) * 100
                dms_intercept_se = np.sqrt(cov[1, 1])
            except Exception:
                dms_slope = np.nan
                dms_intercept = np.nan
                dms_slope_se = np.nan
                dms_intercept_se = np.nan

            dms_r = np.corrcoef(x, y)[0, 1]
            dms_n = len(exon_data)
        else:
            dms_slope = np.nan
            dms_intercept = np.nan
            dms_r = np.nan
            dms_n = 0
            dms_slope_se = np.nan
            dms_intercept_se = np.nan
        
        # TCGA data
        if exon_len in SUBLIB_RANGES:
            min_len, max_len = SUBLIB_RANGES[exon_len]
            ptc_sublib = ptc_df[
                (ptc_df['PTC_CDS_exon_length'] >= min_len) & 
                (ptc_df['PTC_CDS_exon_length'] <= max_len)
            ]
            ptc_sublib = ptc_sublib[ptc_sublib['PTC_EJC_dist'] <= ptc_sublib['PTC_CDS_exon_length']]
            
            if len(ptc_sublib) > 1:
                x_ptc = -ptc_sublib['PTC_EJC_dist']
                y_ptc = ptc_sublib['NMDeff_Norm']
                try:
                    (z_ptc, cov_ptc) = np.polyfit(x_ptc, y_ptc, 1, cov=True)
                    tcga_slope = z_ptc[0] * 100  # Convert to per 100nt
                    tcga_intercept = z_ptc[1]
                    tcga_slope_se = np.sqrt(cov_ptc[0, 0]) * 100
                    tcga_intercept_se = np.sqrt(cov_ptc[1, 1])
                except Exception:
                    tcga_slope = np.nan
                    tcga_intercept = np.nan
                    tcga_slope_se = np.nan
                    tcga_intercept_se = np.nan

                tcga_r = np.corrcoef(x_ptc, y_ptc)[0, 1]
                tcga_n = len(ptc_sublib)

                # If AI predictions available, fit regression to predictions as well
                if 'NMDeff_Predicted' in ptc_sublib.columns and ptc_predictions is not None:
                    x_pred = -ptc_sublib['PTC_EJC_dist']
                    y_pred = ptc_sublib['NMDeff_Predicted']
                    try:
                        (z_pred, cov_pred) = np.polyfit(x_pred, y_pred, 1, cov=True)
                        pred_slope = z_pred[0] * 100
                        pred_intercept = z_pred[1]
                        pred_slope_se = np.sqrt(cov_pred[0, 0]) * 100
                        pred_intercept_se = np.sqrt(cov_pred[1, 1])
                    except Exception:
                        pred_slope = np.nan
                        pred_intercept = np.nan
                        pred_slope_se = np.nan
                        pred_intercept_se = np.nan
                else:
                    pred_slope = np.nan
                    pred_intercept = np.nan
                    pred_slope_se = np.nan
                    pred_intercept_se = np.nan
            else:
                tcga_slope = np.nan
                tcga_intercept = np.nan
                tcga_r = np.nan
                tcga_n = 0
                tcga_slope_se = np.nan
                tcga_intercept_se = np.nan
                pred_slope = np.nan
                pred_intercept = np.nan
                pred_slope_se = np.nan
                pred_intercept_se = np.nan
        else:
            tcga_slope = np.nan
            tcga_intercept = np.nan
            tcga_r = np.nan
            tcga_n = 0
        
        results.append({
            'exon_length': exon_len,
            'dms_slope': dms_slope,
            'dms_intercept': dms_intercept,
            'dms_r': dms_r,
            'dms_n': dms_n,
            'dms_slope_se': dms_slope_se,
            'dms_intercept_se': dms_intercept_se,
            'tcga_slope': tcga_slope,
            'tcga_intercept': tcga_intercept,
            'tcga_r': tcga_r,
            'tcga_n': tcga_n,
            'tcga_slope_se': tcga_slope_se,
            'tcga_intercept_se': tcga_intercept_se
            , 'pred_slope': pred_slope,
            'pred_intercept': pred_intercept,
            'pred_slope_se': pred_slope_se,
            'pred_intercept_se': pred_intercept_se
        })
    
    results_df = pd.DataFrame(results)
    logger.info(f"Calculated regression parameters for {len(results_df)} exon lengths")
    
    return results_df


# ============================================================================
# PLOTTING
# ============================================================================

def plot_scatter_comparison(results_df):
    """Fig. 3c: intercept and slope (per 100 nt) of linear fits of NMD efficiency on
    PTC-EJC distance, by exon length, for DMS, TCGA and NMDetective-AI predictions on
    the same TCGA PTCs. Error bars: standard errors of the least-squares estimates."""
    rows = results_df[results_df['dms_n'] > 0].dropna(subset=['dms_slope', 'dms_intercept'])
    lengths = rows['exon_length'].str.replace('bps', '').astype(int).to_numpy()

    fig, (ax1, ax2) = figstyle.figure("Fig3", "c", nrows=2, ncols=1, sharex=True)
    series = [
        # (label, column prefix, colour, marker, linestyle)
        ('DMS', 'dms', figstyle.DMS_COLOR, 'o', '-'),
        ('NMDetective-AI', 'pred', figstyle.AI_COLOR, '^', '--'),
        ('TCGA', 'tcga', figstyle.TCGA_COLOR, 's', ':'),
    ]
    data_rows = []
    for label, prefix, color, marker, linestyle in series:
        for ax, quantity in ((ax1, 'intercept'), (ax2, 'slope')):
            ax.errorbar(lengths, rows[f'{prefix}_{quantity}'], yerr=rows[f'{prefix}_{quantity}_se'],
                        fmt=marker, linestyle=linestyle, color=color, markersize=2.8,
                        linewidth=0.9 if prefix == 'dms' else 0.7, elinewidth=0.6,
                        capsize=1.5, capthick=0.6, label=label)
        n = rows['dms_n'] if prefix == 'dms' else rows['tcga_n']  # predictions: the TCGA PTCs
        data_rows.append(pd.DataFrame({
            'exon length (nt)': lengths,
            'series': label,
            'n PTCs': n.to_numpy(),
            'intercept': rows[f'{prefix}_intercept'].to_numpy(),
            'intercept s.e.': rows[f'{prefix}_intercept_se'].to_numpy(),
            'slope per 100 nt': rows[f'{prefix}_slope'].to_numpy(),
            'slope per 100 nt s.e.': rows[f'{prefix}_slope_se'].to_numpy(),
        }))

    ax1.set_ylabel('Intercept')
    ax2.set_ylabel('Slope per 100 nt')
    ax2.set_xlabel('Exon length (nt)')
    for ax in (ax1, ax2):
        ax.grid(True, alpha=0.25)
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))
    # ticks at the measured exon lengths only (no 2,000-nt library; it was dropped from the experiment)
    ax2.set_xticks(lengths, [str(v) for v in lengths], rotation=45, ha='right', rotation_mode='anchor')
    fig.legend(*ax1.get_legend_handles_labels(), loc='outside upper center', ncol=3,
               columnspacing=0.8, handlelength=1.6)

    table = pd.concat(data_rows, ignore_index=True)
    bins = pd.DataFrame({'exon length (nt)': list(SUBLIB_RANGES),
                         'TCGA exon length bin (nt)': [f'{lo}-{hi}' for lo, hi in SUBLIB_RANGES.values()]})
    bins['exon length (nt)'] = bins['exon length (nt)'].str.replace('bps', '').astype(int)
    table = table.merge(bins, on='exon length (nt)', how='left')
    figstyle.attach_data(fig, {'3c': table})
    return fig


# ============================================================================
# MAIN
# ============================================================================

def main(
    figure_label: str | None = None,
    figure_number: str | None = None,
    regenerate: bool = False,
):
    """Generate Fig. 3c.

    Args:
        figure_label: Panel label when called from the manuscript app.
        figure_number: Figure number when called from the manuscript app.
        regenerate: If False and source data exists, draw from it (the file is not rewritten).
    """
    paths = get_paths(
        script_name=SCRIPT_NAME,
        figure_label=figure_label,
        figure_number=figure_number,
    )

    if not regenerate and paths.source_data.exists():
        logger.info(f"Loading existing source data from {paths.source_data}")
        results_df = pd.read_csv(paths.source_data)
    else:
        logger.info("Processing data and calculating regression parameters...")
        results_df = process_data()
        plot_columns = [
            'exon_length', 'dms_intercept', 'dms_slope', 'dms_r', 'dms_n',
            'dms_slope_se', 'dms_intercept_se',
            'tcga_slope', 'tcga_intercept', 'tcga_r', 'tcga_n',
            'tcga_slope_se', 'tcga_intercept_se',
            'pred_slope', 'pred_intercept', 'pred_slope_se', 'pred_intercept_se'
        ]
        paths.source_data.parent.mkdir(parents=True, exist_ok=True)
        results_df[plot_columns].to_csv(paths.source_data, index=False)
        logger.info(f"Source data saved to {paths.source_data}")

    fig = plot_scatter_comparison(results_df)
    pdf = figstyle.save(fig, "Fig3", "c")
    logger.success(f"Fig. 3c saved: {pdf}")


if __name__ == "__main__":
    main()
