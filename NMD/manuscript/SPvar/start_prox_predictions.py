#!/usr/bin/env python3
"""
Manuscript figure: Start Proximal predictions vs DMS observations

This script generates predictions from NMDetective-AI, A, and B models
for start proximal PTCs and compares them with DMS observations.
Each gene is shown in a separate subplot.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
from scipy.stats import pearsonr, spearmanr
from statsmodels.nonparametric.smoothers_lowess import lowess
from loguru import logger
from genome_kit import Genome

from NMD.config import (
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    MODELS_DIR,
    TABLES_DIR,
    COLOURS,
    GENCODE_VERSION,
    VAL_CHRS,
)
from NMD.manuscript import figstyle
from NMD.manuscript.output import get_paths
from NMD.modeling.predict import predict_transcript_ptcs
from NMD.modeling.models.NMDetectiveA import NMDetectiveA
from NMD.modeling.models.NMDetectiveB import NMDetectiveB
from NMD.modeling.models.NMDetectiveAI import NMDetectiveAI
from NMD.modeling.SequenceDataset import SequenceDataset
from NMD.modeling.features import setup_data
from NMD.utils import load_model
from NMD.modeling.TrainerConfig import TrainerConfig
from NMD.data.transcripts import (
    load_mane_select_transcript_ids,
    select_mane_or_longest_coding_transcript,
)
from torch.utils.data import DataLoader


# ============================================================================
# CONFIGURATION - All paths and parameters defined here
# ============================================================================

# Model and data paths
SCRIPT_NAME = "start_prox_predictions"

MODEL_PATH = MODELS_DIR / "NMDetectiveAI.pt"
DMS_SP_FILE = PROCESSED_DATA_DIR / "DMS_SP" / "fitness.csv"
PTC_FILE = PROCESSED_DATA_DIR / "PTC" / "somatic_TCGA.csv"

# Gene configurations - using MANE transcripts
GENE_NAMES = ["MTOR", "TP53"]  # Genes to plot
ANNOTATION_FILE = RAW_DATA_DIR / "annotations" / "ensembl_v88_gene_transcript_genesymbol.txt"

# Plot parameters
MAX_PTC_POSITION = 250  # Maximum position in CDS to plot (nucleotides)
FIGURE_SIZE = (12, 8)  # Match Fig6b width
DPI = 300
LOESS_FRAC = 0.3  # LOESS smoothing fraction

# Prediction mode for NMDetective-AI
USE_DMS_SEQUENCES = False  # If True, use DMS SP sequences for AI predictions; if False, generate PTC sequences

# Colors (using config COLOURS scheme)
MODEL_AI_COLOR = COLOURS[6]  # '#022778' - dark blue
MODEL_A_COLOR = COLOURS[0]   # '#fb731d' - orange
MODEL_B_COLOR = '#ff9e9d'    # Match Fig1c NMDetective-B color
DMS_COLOR = COLOURS[1]       # '#fcbb01' - DMS yellow
DMS_SMOOTH_COLOR = COLOURS[3]  # '#ffdfcb' - light pink


# ============================================================================
# DATA PROCESSING FUNCTIONS
# ============================================================================

def load_gene_transcript_mapping():
    """
    Load gene name to Ensembl ID mapping from annotation file.
    
    Returns:
        Dictionary mapping gene names to Ensembl gene IDs
    """
    df = pd.read_csv(ANNOTATION_FILE, sep='\t')
    # Keep only rows with non-empty gene_id and gene_name
    df = df.dropna(subset=['gene_id', 'gene_name'])
    # Create mapping from gene_name to gene_id (take first occurrence)
    mapping = df.drop_duplicates('gene_name').set_index('gene_name')['gene_id'].to_dict()
    return mapping


def get_transcript_for_gene(genome, gene_name, gene_id_mapping, mane_transcript_ids):
    """
    Get the MANE Select transcript for a gene, with a coding fallback.
    
    Args:
        genome: Genome object
        gene_name: Gene name
        gene_id_mapping: Dictionary mapping gene names to Ensembl IDs
        mane_transcript_ids: MANE Select transcript IDs keyed by gene name
        
    Returns:
        Tuple of (gene_object, transcript_object) or (None, None) if not found
    """
    if gene_name not in gene_id_mapping:
        logger.warning(f"Gene {gene_name} not found in annotation file")
        return None, None
    
    gene_id = gene_id_mapping[gene_name]
    
    try:
        gene_obj = genome.genes[gene_id]
    except KeyError:
        logger.warning(f"Gene ID {gene_id} for {gene_name} not found in genome")
        return None, None
    
    transcript, selection_source = select_mane_or_longest_coding_transcript(
        gene_obj,
        mane_transcript_ids,
    )
    if transcript is None:
        logger.warning(f"No transcripts with CDS found for {gene_name}")
        return None, None

    logger.info(f"Using {selection_source} transcript for {gene_name}: {transcript.id}")
    return gene_obj, transcript


def compute_features_for_ptc_positions(transcript, ptc_positions):
    """
    Compute NMDetective-A/B features for given PTC positions.
    
    Args:
        transcript: genome_kit Transcript object
        ptc_positions: List of PTC positions in transcript coordinates
        
    Returns:
        DataFrame with features needed for NMDetective-A and B
    """
    features = []
    
    # Get CDS intervals
    if not transcript.cdss or len(transcript.cdss) == 0:
        logger.warning(f"No CDS found for transcript {transcript.id}")
        return pd.DataFrame()
    
    cds_intervals = transcript.cdss
    cds_length = sum(len(interval) for interval in cds_intervals)
    normal_stop_pos = cds_length
    
    # Get 5'UTR length
    utr5_length = sum(len(exon) for exon in transcript.utr5s) if transcript.utr5s else 0
    
    # Determine last exon position in transcript coordinates
    last_exon_start = sum(len(exon) for exon in transcript.exons[:-1])
    
    # Get EJC positions (50nt downstream of each exon junction)
    ejc_positions = []
    cumulative = 0
    for i, exon in enumerate(transcript.exons[:-1]):
        cumulative += len(exon)
        if cumulative > utr5_length:  # Only count exons in CDS
            ejc_positions.append(cumulative + 50)
    
    for ptc_pos in ptc_positions:
        # Convert to CDS coordinates
        ptc_pos_cds = ptc_pos - utr5_length
        
        # InLastExon
        in_last_exon = ptc_pos >= last_exon_start
        
        # DistanceToStart (in CDS)
        distance_to_start = min(ptc_pos_cds, 1000)  # Capped at 1000nt
        
        # Find which exon contains this PTC and get ExonLength
        cumulative = 0
        exon_length = 0
        for i, exon in enumerate(transcript.exons):
            exon_start = cumulative
            cumulative += len(exon)
            if exon_start <= ptc_pos < cumulative:
                # Found the exon
                if cumulative <= utr5_length:
                    # PTC is in 5'UTR (shouldn't happen)
                    exon_length = 0
                elif exon_start < utr5_length:
                    # Exon spans 5'UTR and CDS
                    exon_length = cumulative - utr5_length
                else:
                    # Exon is fully in CDS
                    exon_length = len(exon)
                break
        
        # 50ntToLastEJ - within 50nt of last exon junction (start of last exon)
        within_50nt = (ptc_pos < last_exon_start) and ((last_exon_start - ptc_pos) <= 55)
        
        # PTC_EJC_dist - distance to nearest downstream EJC
        downstream_ejcs = [ejc for ejc in ejc_positions if ejc > ptc_pos]
        if downstream_ejcs:
            ptc_ejc_dist = downstream_ejcs[0] - ptc_pos
        else:
            ptc_ejc_dist = 0
        
        # DistanceToWTStop
        distance_to_wt_stop = (utr5_length + normal_stop_pos) - ptc_pos
        
        # RNAHalfLife - use default value
        rna_halflife = 5.0
        
        features.append({
            'ptc_position': ptc_pos,
            'InLastExon': in_last_exon,
            '50ntToLastEJ': within_50nt,
            'DistanceToStart': distance_to_start,
            'ExonLength': exon_length,
            'PTC_EJC_dist': ptc_ejc_dist,
            'DistanceToWTStop': distance_to_wt_stop,
            'RNAHalfLife': rna_halflife
        })
    
    return pd.DataFrame(features)


def load_dms_data(gene_name):
    """
    Load and process DMS data for start proximal region.
    
    Args:
        gene_name: Name of the gene
    
    Returns:
        DataFrame with DMS observations
    """
    dms = pd.read_csv(DMS_SP_FILE)
    dms = dms[dms['gene'] == gene_name].copy()
    logger.info(f"  Loaded {len(dms)} DMS observations for {gene_name}")
    return dms


def process_data(source_data_path=None, regenerate=True):
    """Process data and generate predictions. Returns DataFrame for plotting."""
    
    # Check if output table already exists
    if source_data_path and source_data_path.exists() and not regenerate:
        logger.info(f"Loading existing data from {source_data_path}")
        return pd.read_csv(source_data_path)
    
    logger.info("Starting data processing...")
    logger.info(f"Model: {MODEL_PATH}")
    logger.info(f"Using DMS sequences for AI predictions: {USE_DMS_SEQUENCES}")
    
    # Train NMDetective-A and B on somatic TCGA training data
    logger.info("Training NMDetective-A and NMDetective-B...")
    df_somatic = pd.read_csv(PTC_FILE)
    train_mask = ~df_somatic['chr'].isin(VAL_CHRS)
    df_train = df_somatic[train_mask].copy()
    df_train['NMD'] = df_train['NMDeff']
    
    nmdetective_a = NMDetectiveA(n_estimators=100, random_state=42)
    nmdetective_a.fit(df_train, label_col="NMD")
    
    nmdetective_b = NMDetectiveB()
    nmdetective_b.fit(df_train, label_col="NMD")
    logger.info("Models trained successfully")
    
    # Load NMDetective-AI model and DMS sequences if using DMS sequences
    if USE_DMS_SEQUENCES:
        logger.info("Loading NMDetective-AI model...")
        config = TrainerConfig()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model_ai = NMDetectiveAI(
            hidden_dims=config.dnn_hidden_dims,
            dropout=config.dnn_dropout,
            random_init=config.random_init,
            use_mlm=config.Orthrus_MLM,
            activation_function=config.activation_function,
            use_layer_norm=config.use_layer_norm,
        ).to(device)
        load_model(model_ai, MODEL_PATH, device=device)
        model_ai.eval()
        logger.info("NMDetective-AI model loaded successfully")
        
        # Load pre-encoded DMS sequences and metadata
        logger.info("Loading pre-encoded DMS sequences...")
        dms_sequences_all, dms_metadata_all = setup_data(
            DMS_SP_FILE,
            batch_size=config.batch_size,
            data_type="DMS"
        )
        logger.info(f"Loaded {len(dms_sequences_all)} DMS sequences")
    
    # Initialize genome
    genome = Genome(GENCODE_VERSION)
    
    # Load gene to transcript mapping
    gene_id_mapping = load_gene_transcript_mapping()
    mane_transcript_ids = load_mane_select_transcript_ids()
    logger.info(f"Loaded gene ID mapping for {len(gene_id_mapping)} genes")
    
    all_data = []

    for gene_name in GENE_NAMES:
        logger.info(f"\nProcessing {gene_name}...")

        # Get gene and transcript objects
        gene_obj, transcript = get_transcript_for_gene(
            genome,
            gene_name,
            gene_id_mapping,
            mane_transcript_ids,
        )
        if transcript is None:
            logger.warning(f"Skipping {gene_name} - no valid transcript found")
            continue

        logger.info(f"  Using transcript {transcript.id} for {gene_name}")

        # Get 5'UTR length for coordinate conversion
        utr5_length = sum(len(exon) for exon in transcript.utr5s) if transcript.utr5s else 0

        # Load DMS data
        dms_data = load_dms_data(gene_name)

        if USE_DMS_SEQUENCES:
            # Use DMS sequences for AI predictions
            logger.info(f"  Using DMS sequences for NMDetective-AI predictions...")

            # Get sequences from pre-loaded data by matching indices
            dms_sequences = [dms_sequences_all[i] for i in dms_data.index]
            dms_positions_nt = dms_data['PTCposition_nt'].tolist()

            # Predict with NMDetective-AI on DMS sequences
            label_col = "NMDeff"
            eval_dataset = SequenceDataset(dms_data, dms_sequences, label_col=label_col)
            eval_loader = DataLoader(eval_dataset, batch_size=1)

            predictions_ai_dms = []
            with torch.no_grad():
                for batch_sequences, batch_lengths, _ in eval_loader:
                    batch_sequences, batch_lengths = [
                        x.to(device) for x in (batch_sequences, batch_lengths)
                    ]
                    batch_preds = model_ai(batch_sequences, batch_lengths).squeeze()

                    # Handle single prediction case
                    if batch_preds.dim() == 0:
                        predictions_ai_dms.append(batch_preds.item())
                    else:
                        predictions_ai_dms.extend(batch_preds.tolist())

            logger.info(f"  Generated {len(predictions_ai_dms)} AI predictions on DMS sequences")

            # Compute features for NMDetective-A/B using DMS positions
            ptc_positions_transcript = [pos + utr5_length for pos in dms_positions_nt]
            features_df = compute_features_for_ptc_positions(transcript, ptc_positions_transcript)
            predictions_a = nmdetective_a.predict(features_df)
            predictions_b = nmdetective_b.predict(features_df)
            logger.info(f"  Generated NMDetective-A and B predictions")

            # Store model predictions at DMS positions
            for cds_pos, pred_ai, pred_a, pred_b in zip(dms_positions_nt, predictions_ai_dms, predictions_a, predictions_b):
                all_data.append({
                    'gene': gene_name,
                    'transcript_id': transcript.id,
                    'ptc_position_cds': cds_pos,
                    'prediction_ai': pred_ai,
                    'prediction_a': pred_a,
                    'prediction_b': pred_b,
                    'data_type': 'prediction'
                })
        else:
            # Generate all PTC sequences for AI predictions
            logger.info(f"  Generating PTC sequences for NMDetective-AI predictions...")
            results = predict_transcript_ptcs(
                gene_name=gene_name,
                transcript_id=transcript.id,
                transcript_idx=0,
                model_path=str(MODEL_PATH),
                max_positions=None
            )

            ptc_positions = results['ptc_positions']
            predictions_ai = results['predictions']

            logger.info(f"  Generated {len(predictions_ai)} AI predictions")

            # Compute features and get NMDetective-A/B predictions
            features_df = compute_features_for_ptc_positions(transcript, ptc_positions)
            predictions_a = nmdetective_a.predict(features_df)
            predictions_b = nmdetective_b.predict(features_df)
            logger.info(f"  Generated NMDetective-A and B predictions")

            # Convert positions to CDS coordinates
            cds_positions = [pos - utr5_length for pos in ptc_positions]

            # Store model predictions
            for cds_pos, pred_ai, pred_a, pred_b in zip(cds_positions, predictions_ai, predictions_a, predictions_b):
                all_data.append({
                    'gene': gene_name,
                    'transcript_id': transcript.id,
                    'ptc_position_cds': cds_pos,
                    'prediction_ai': pred_ai,
                    'prediction_a': pred_a,
                    'prediction_b': pred_b,
                    'data_type': 'prediction'
                })

        # Store DMS observations without scaling
        for idx, row in dms_data.iterrows():
            all_data.append({
                'gene': gene_name,
                'transcript_id': transcript.id,
                'ptc_position_cds': row['PTCposition_nt'],
                'dms_value': row['NMDeff'],  # Use raw DMS value
                'data_type': 'dms'
            })

    # Save to table
    df = pd.DataFrame(all_data)
    if source_data_path:
        source_data_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(source_data_path, index=False)
        logger.info(f"Data saved to {source_data_path}")

    return df


# ============================================================================
# PLOTTING FUNCTIONS
# ============================================================================

def plot_from_table(df):
    """Fig. 4e: NMDetective-AI and NMDetective-B (refit) predictions at every PTC position in
    the first 250 nt of the MTOR and TP53 CDS, with DMS observations and their LOESS fit."""
    from matplotlib.lines import Line2D

    fig, axes = figstyle.figure("Fig4", "e", nrows=len(GENE_NAMES), ncols=1, sharex=True)
    pred_rows, dms_rows, loess_rows, stat_rows = [], [], [], []
    for ax, gene_name in zip(axes, GENE_NAMES):
        gene_data = df[df['gene'] == gene_name]
        pred_data = gene_data[gene_data['data_type'] == 'prediction'].sort_values('ptc_position_cds')
        pred_data = pred_data[pred_data['ptc_position_cds'] <= MAX_PTC_POSITION]
        dms_data = gene_data[gene_data['data_type'] == 'dms'].dropna(subset=['dms_value'])
        dms_data = dms_data[dms_data['ptc_position_cds'] <= MAX_PTC_POSITION].sort_values('ptc_position_cds')

        dms_positions = dms_data['ptc_position_cds'].to_numpy()
        dms_values = dms_data['dms_value'].to_numpy()
        dms_loess = lowess(dms_values, dms_positions, frac=LOESS_FRAC)
        dms_loess_at_positions = np.interp(dms_positions, dms_loess[:, 0], dms_loess[:, 1])
        positions = pred_data['ptc_position_cds'].to_numpy()

        text_lines = []
        for column, name in (('prediction_ai', 'NMDetective-AI'), ('prediction_b', 'NMDetective-B (refit)')):
            at_dms = np.interp(dms_positions, positions, pred_data[column].to_numpy())
            rho = spearmanr(at_dms, dms_values)[0]
            shape_r2 = pearsonr(at_dms, dms_loess_at_positions).statistic ** 2
            text_lines.append(f'{name}: \u03c1 = {rho:.2f}, shape r\u00b2 = {shape_r2:.2f}')
            stat_rows.append({'gene': gene_name, 'model': name, 'n DMS PTCs': len(dms_data),
                              'Spearman rho vs DMS': rho, 'shape r2 vs DMS LOESS': shape_r2})

        ax.scatter(dms_positions, dms_values, color=DMS_COLOR, alpha=0.45, s=3, linewidths=0, zorder=1)
        ax.plot(dms_loess[:, 0], dms_loess[:, 1], color=DMS_COLOR, linewidth=1.0, zorder=1)
        ax.plot(positions, pred_data['prediction_b'], color=MODEL_B_COLOR, linewidth=1.0,
                linestyle=':', zorder=2)
        ax.plot(positions, pred_data['prediction_ai'], color=MODEL_AI_COLOR, linewidth=1.0, zorder=3)

        ax.text(0.01, 0.97, gene_name, transform=ax.transAxes, ha='left', va='top',
                fontsize=figstyle.BASE_PT, fontweight='bold', fontstyle='italic')
        ax.text(0.99, 0.03, '\n'.join(text_lines), transform=ax.transAxes, ha='right', va='bottom',
                fontsize=5, bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor='none', alpha=0.85))
        ax.set_ylabel('NMD efficiency')
        ax.grid(True, alpha=0.3)

        pred_rows.append(pd.DataFrame({'gene': gene_name, 'PTC position in CDS (nt)': positions,
                                       'NMDetective-AI': pred_data['prediction_ai'].to_numpy(),
                                       'NMDetective-B (refit)': pred_data['prediction_b'].to_numpy()}))
        dms_rows.append(pd.DataFrame({'gene': gene_name, 'PTC position in CDS (nt)': dms_positions,
                                      'DMS NMD efficiency': dms_values}))
        loess_rows.append(pd.DataFrame({'gene': gene_name, 'PTC position in CDS (nt)': dms_loess[:, 0],
                                        'DMS LOESS': dms_loess[:, 1]}))

    axes[-1].set_xlabel('PTC position in CDS (nt)')
    handles = [
        Line2D([], [], color=MODEL_AI_COLOR, linewidth=1.0, label='NMDetective-AI'),
        Line2D([], [], color=MODEL_B_COLOR, linewidth=1.0, linestyle=':', label='NMDetective-B (refit)'),
        Line2D([], [], color=DMS_COLOR, marker='o', linestyle='none', markersize=2.2,
               markeredgewidth=0, alpha=0.6, label='DMS observations'),
        Line2D([], [], color=DMS_COLOR, linewidth=1.0, label='DMS LOESS'),
    ]
    fig.legend(handles=handles, loc='outside upper center', ncol=2, columnspacing=1.0)

    figstyle.attach_data(fig, {
        '4e predictions': pd.concat(pred_rows, ignore_index=True),
        '4e DMS': pd.concat(dms_rows, ignore_index=True),
        '4e DMS LOESS': pd.concat(loess_rows, ignore_index=True),
        '4e statistics': pd.DataFrame(stat_rows),
    })
    return fig


# ============================================================================
# MAIN FUNCTION
# ============================================================================

def main(figure_label=None, figure_number=None, regenerate=False):
    """Main execution function."""
    paths = get_paths(SCRIPT_NAME, figure_label=figure_label, figure_number=figure_number)
    paths.figure_png.parent.mkdir(parents=True, exist_ok=True)
    if paths.source_data:
        paths.source_data.parent.mkdir(parents=True, exist_ok=True)
    
    # Process data (or load if already exists)
    df = process_data(source_data_path=paths.source_data, regenerate=regenerate)
    
    fig = plot_from_table(df)
    pdf = figstyle.save(fig, "Fig4", "e")
    logger.info(f"Fig. 4e saved: {pdf}")
    logger.success("\nPlotting complete!")


if __name__ == "__main__":
    main()
