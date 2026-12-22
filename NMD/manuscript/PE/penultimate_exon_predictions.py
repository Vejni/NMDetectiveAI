#!/usr/bin/env python3
"""
Manuscript figure: Penultimate + Last Exon predictions vs DMS observations
Compare NMDetective-AI predictions with DMS data for BRCA1 and ATP7A genes.
Shows penultimate exon (PE) and last exon regions with PE DMS observations.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats
from loguru import logger
from genome_kit import Genome
from statsmodels.nonparametric.smoothers_lowess import lowess
from sklearn.utils import resample
from scipy.optimize import curve_fit

from NMD.config import (
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    INTERIM_DATA_DIR,
    COLOURS,
    GENCODE_VERSION,
    CONTRASTING_3_COLOURS,
    VAL_CHRS,
)
from NMD.manuscript import figstyle
from NMD.manuscript.output import get_paths
from NMD.modeling.predict import predict_transcript_ptcs
from NMD.modeling.models.NMDetectiveA import NMDetectiveA
from NMD.modeling.models.NMDetectiveB import NMDetectiveB


# ============================================================================
# CONFIGURATION - All paths and parameters defined here
# ============================================================================

# Model and data paths
SCRIPT_NAME = "penultimate_exon_predictions"
MODEL_PATH = MODELS_DIR / "NMDetectiveAI.pt"
PE_DATA_FILE = PROCESSED_DATA_DIR / "DMS_PE" / "fitness.csv"
PTC_DATA_FILE = INTERIM_DATA_DIR / "PTC" / "somatic_TCGA.csv"

# Gene configurations
GENES = {
    "BRCA1": {"transcript_id": "ENST00000357654.7"},
    "ATP7A": {"transcript_id": "ENST00000341514.10"},
}
DMS_MUTATION_INDEX_ADJUSTMENTS = {"BRCA1": 0, "ATP7A": -1}
MODEL_STOP_CODONS = ("TAG", "TAA", "TGA")
MODEL_POINT_AGGREGATION = "median"  # Choose "mean" or "median" for the 4PL input.
SCALE_DMS_TO_MODEL = False

# Plot parameters
MAX_NTS_LAST_EXON = 100  # Maximum nucleotides to show after last exon junction
MAX_NTS_UPSTREAM = 200  # Nucleotides shown upstream of the last exon junction

# Metric calculation mode
COMPARE_AGAINST_DMS_LOESS = False
INCLUDE_NMDETECTIVE_A = False  # If True, include NMDetective-A predictions in the plot

# Colors (using config COLOURS scheme)
MODEL_AI_COLOR = CONTRASTING_3_COLOURS[2]  # '#022778' - dark blue
MODEL_A_COLOR = COLOURS[0]  # '#fb731d' - orange
MODEL_B_COLOR = CONTRASTING_3_COLOURS[0]  # '#ff9e9d' - pink
PE_COLOR = COLOURS[1]  # '#fcbb01' - yellow/gold
JUNCTION_COLOR = COLOURS[2]  # '#ff9e9d' - pink/red
RULE_55NT_COLOR = COLOURS[2]  # Different from MODEL_A
TCGA_LOESS_COLOR = "darkgray"  # TCGA PTC LOESS curve
TCGA_CI_COLOR = "lightgray"  # TCGA PTC confidence interval

# ============================================================================
# FUNCTIONS
# ============================================================================


def compute_loess_with_ci(x, y, frac=0.3, n_bootstrap=100, ci=0.95):
    """
    Compute LOESS smoothing with bootstrap confidence intervals.

    Args:
        x: x-coordinates (positions)
        y: y-coordinates (values)
        frac: LOESS smoothing fraction
        n_bootstrap: Number of bootstrap samples
        ci: Confidence interval (default 0.95 for 95% CI)

    Returns:
        x_smooth: Smoothed x positions
        y_smooth: LOESS smoothed values
        y_lower: Lower confidence bound
        y_upper: Upper confidence bound
    """
    # Sort by x
    sort_idx = np.argsort(x)
    x_sorted = x[sort_idx]
    y_sorted = y[sort_idx]

    # Compute main LOESS curve
    loess_result = lowess(y_sorted, x_sorted, frac=frac)
    x_smooth = loess_result[:, 0]
    y_smooth = loess_result[:, 1]

    # Bootstrap for confidence intervals
    bootstrap_curves = []
    for _ in range(n_bootstrap):
        # Resample with replacement
        indices = resample(np.arange(len(x_sorted)), replace=True, n_samples=len(x_sorted))
        x_boot = x_sorted[indices]
        y_boot = y_sorted[indices]

        # Compute LOESS on bootstrap sample
        try:
            loess_boot = lowess(y_boot, x_boot, frac=frac)
            # Interpolate to match x_smooth positions
            y_boot_interp = np.interp(x_smooth, loess_boot[:, 0], loess_boot[:, 1])
            bootstrap_curves.append(y_boot_interp)
        except:
            # Skip failed bootstrap samples
            continue

    # Compute confidence intervals
    if len(bootstrap_curves) > 0:
        bootstrap_curves = np.array(bootstrap_curves)
        alpha = (1 - ci) / 2
        y_lower = np.percentile(bootstrap_curves, alpha * 100, axis=0)
        y_upper = np.percentile(bootstrap_curves, (1 - alpha) * 100, axis=0)
    else:
        # Fallback if bootstrap fails
        y_lower = y_smooth
        y_upper = y_smooth

    return x_smooth, y_smooth, y_lower, y_upper


def four_param_logistic(x, a, d, c, b):
    """
    4-parameter logistic (4PL) function.
    y = d + (a - d) / (1 + (x / c)**b)
    Args:
        x: independent variable (positions)
        a: minimum asymptote
        d: maximum asymptote
        c: inflection point (EC50)
        b: slope
    Returns:
        y values for x
    """
    x = np.array(x, dtype=float)
    # Prevent division by zero for c near zero by adding small epsilon
    c = float(c) if c != 0 else 1e-8
    return d + (a - d) / (1.0 + (x / c) ** b)


def load_dms_data(gene_name):
    """
    Load and process DMS data for penultimate exon region.

    Args:
        gene_name: Name of the gene (BRCA1 or ATP7A)

    Returns:
        pe_data: DataFrame with PE observations (keeps stop_type column)
    """
    # Load PE data
    pe = pd.read_csv(PE_DATA_FILE)
    pe = pe[pe.gene == gene_name][["stop_type", "PTC_pos_rev", "NMDeff"]]

    # Group by stop codon type and position, take median
    pe_grouped = pe.groupby(["stop_type", "PTC_pos_rev"], as_index=False)[
        "NMDeff"
    ].median()

    return pe_grouped


def scale_dms_to_model_predictions(
    dms_values: np.ndarray,
    ptc_positions: np.ndarray,
    model_values: np.ndarray,
    penultimate_junction: int,
) -> np.ndarray:
    """Match raw DMS mean and spread to model predictions in the PE region."""
    prediction_mask = (ptc_positions >= penultimate_junction - 200) & (
        ptc_positions < penultimate_junction
    )
    if not prediction_mask.any():
        logger.warning("No model predictions found in penultimate exon region for DMS scaling")
        return dms_values

    dms_mean = np.mean(dms_values)
    dms_std = np.std(dms_values)
    model_values_pe = model_values[prediction_mask]
    model_mean = np.mean(model_values_pe)
    model_std = np.std(model_values_pe)

    if dms_std == 0:
        return dms_values

    scaled_values = (dms_values - dms_mean) / dms_std * model_std + model_mean
    logger.info(
        f"DMS scaling: raw mean/std={dms_mean:.3f}/{dms_std:.3f}, "
        f"model PE mean/std={model_mean:.3f}/{model_std:.3f}, "
        f"scaled range=[{scaled_values.min():.3f}, {scaled_values.max():.3f}]"
    )
    return scaled_values


def aggregate_model_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    """Aggregate stop-codon-specific model predictions at each transcript position."""
    if MODEL_POINT_AGGREGATION not in {"mean", "median"}:
        raise ValueError("MODEL_POINT_AGGREGATION must be 'mean' or 'median'.")

    aggregation = {
        "prediction_ai": ("prediction_ai", MODEL_POINT_AGGREGATION),
        "prediction_b": ("prediction_b", "median"),
    }
    if "prediction_a" in predictions:
        aggregation["prediction_a"] = ("prediction_a", "median")

    return (
        predictions.groupby("ptc_position", as_index=False)
        .agg(**aggregation)
        .sort_values("ptc_position")
    )


def load_genomic_ptc_data():
    """
    Load genomic PTC data from ALL genes in penultimate and last exon regions.
    This provides background context similar to the notebook analysis.

    Returns:
        DataFrame with PTC_EJC_dist (distance from EJC), NMDeff values, and region type
    """
    # Load PTC data
    ptc_df = pd.read_csv(PTC_DATA_FILE)

    # Filter for no indels (common to both regions)
    ptc_df = ptc_df[ptc_df.Ref != "-"]
    ptc_df = ptc_df[ptc_df.Alt != "-"]

    # Get penultimate exon PTCs
    ptc_pe = ptc_df[
        (ptc_df.Last_Exon == False)
        & (ptc_df.CDS_num_exons_downstream == 1)
        & (ptc_df.Long_Exon == False)
    ].copy()
    ptc_pe["region"] = "penultimate"
    # For penultimate exon: PTC_EJC_dist is negative (upstream), invert sign
    ptc_pe["PTC_EJC_dist"] = ptc_pe["PTC_EJC_dist"] * (-1)

    # Get last exon PTCs
    ptc_le = ptc_df[ptc_df.Last_Exon == True].copy()
    ptc_le["region"] = "last"
    # For last exon: calculate distance from last exon junction
    # The last exon junction is at the start of the last exon
    # Distance from junction = position within the last exon
    # PTC_CDS_pos is the position in CDS, PTC_CDS_exon_length is the exon length
    # Position within last exon = PTC_CDS_pos - (CDS_mut_length - PTC_CDS_exon_length)
    # Simplified: Position from start of last exon
    ptc_le["PTC_EJC_dist"] = ptc_le["PTC_CDS_exon_length"] - (
        ptc_le["CDS_mut_length"] - ptc_le["PTC_CDS_pos"]
    )

    # Combine both regions
    ptc_combined = pd.concat([ptc_pe, ptc_le], ignore_index=True)

    if len(ptc_combined) == 0:
        logger.warning("No genomic PTC data found for penultimate or last exon regions")
        return pd.DataFrame()

    # Keep PTC_EJC_dist (distance from exon junction) and NMDeff
    ptc_combined = ptc_combined[["PTC_EJC_dist", "NMDeff_Norm", "region"]].copy()
    ptc_combined = ptc_combined.dropna()

    logger.info(
        f"Loaded {len(ptc_pe)} penultimate exon and {len(ptc_le)} last exon genomic PTC variants from all genes"
    )

    return ptc_combined


def get_exon_boundaries(transcript):
    """
    Calculate exon boundaries in transcript coordinates (1-based).
    Returns the position of the last nucleotide of each exon that contains or follows the CDS.

    Returns:
        exon_boundaries: List of exon boundary positions (1-based, last nt of each exon)
    """
    # Get exon boundaries (in nucleotides)
    utr5_length = sum(len(exon) for exon in transcript.utr5s) if transcript.utr5s else 0
    cumulative_length = 0
    exon_boundaries = []

    for exon in transcript.exons:
        cumulative_length += len(exon)
        if cumulative_length > utr5_length:
            # Convert to 1-based coordinates to match ptc_positions
            # cumulative_length is 0-based end position, which equals the 1-based position of the last nt
            exon_boundaries.append(cumulative_length)
    return exon_boundaries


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
        # The last exon junction is where the last exon starts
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

        features.append(
            {
                "ptc_position": ptc_pos,
                "InLastExon": in_last_exon,
                "50ntToLastEJ": within_50nt,
                "DistanceToStart": distance_to_start,
                "ExonLength": exon_length,
                "PTC_EJC_dist": ptc_ejc_dist,
                "DistanceToWTStop": distance_to_wt_stop,
                "RNAHalfLife": rna_halflife,
            }
        )

    return pd.DataFrame(features)


def process_data(model_path: Path | str = MODEL_PATH):
    """Process data and generate predictions with one NMDetective-AI checkpoint."""

    logger.info("Starting data processing...")
    checkpoint = Path(model_path)
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    logger.info(f"NMDetective-AI checkpoint: {checkpoint}")

    # Train NMDetective models on somatic TCGA training data
    somatic_csv = PROCESSED_DATA_DIR / "PTC" / "somatic_TCGA.csv"
    df_somatic = pd.read_csv(somatic_csv)
    train_mask = ~df_somatic["chr"].isin(VAL_CHRS)
    df_train = df_somatic[train_mask].copy()
    df_train["NMD"] = df_train["NMDeff_Norm"]

    if INCLUDE_NMDETECTIVE_A:
        logger.info("Training NMDetective-A and NMDetective-B...")
        nmdetective_a = NMDetectiveA(n_estimators=100, random_state=42)
        nmdetective_a.fit(df_train, label_col="NMD")
    else:
        logger.info("Training NMDetective-B (NMDetective-A skipped)...")
        nmdetective_a = None

    nmdetective_b = NMDetectiveB()
    nmdetective_b.fit(df_train, label_col="NMD")
    logger.info("Models trained successfully")

    # Load genomic PTC data (from ALL genes) - load once, use for both genes
    genomic_ptc = load_genomic_ptc_data()

    # Initialize genome
    genome = Genome(GENCODE_VERSION)

    all_data = []

    for gene_name, config in GENES.items():
        logger.info(f"\nProcessing {gene_name}...")

        # Generate one model trace for each stop codon. The 4PL later fits their
        # configurable aggregate at each codon, rather than a single TAG-only trace.
        predictions_by_stop = {}
        ptc_positions = None
        for stop_codon in MODEL_STOP_CODONS:
            results = predict_transcript_ptcs(
                gene_name=gene_name,
                transcript_id=config["transcript_id"],
                model_path=str(checkpoint),
                max_positions=None,
                stop_codon=stop_codon,
            )
            if ptc_positions is None:
                ptc_positions = results["ptc_positions"]
            elif not np.array_equal(ptc_positions, results["ptc_positions"]):
                raise ValueError(f"PTC positions differ between stop-codon scans for {gene_name}.")
            predictions_by_stop[stop_codon] = results["predictions"]

        logger.info(
            f"  Generated predictions for {len(MODEL_STOP_CODONS)} stop codons "
            f"({len(ptc_positions)} positions)"
        )

        # Get transcript for this gene
        transcript = genome.transcripts[config["transcript_id"]]

        # Compute features and get NMDetective-B predictions
        features_df = compute_features_for_ptc_positions(transcript, ptc_positions)
        predictions_b = nmdetective_b.predict(features_df)

        if INCLUDE_NMDETECTIVE_A:
            predictions_a = nmdetective_a.predict(features_df)
            logger.info(f"  Generated NMDetective-A and B predictions")
        else:
            predictions_a = np.full(len(predictions_b), np.nan)
            logger.info(f"  Generated NMDetective-B predictions (NMDetective-A skipped)")

        # Load DMS data
        pe_data = load_dms_data(gene_name)
        logger.info(f"  Loaded {len(pe_data)} PE observations")

        # Get exon boundaries for this gene
        exon_boundaries = get_exon_boundaries(transcript)
        # Junction is the position BETWEEN exons (start of last exon)
        penultimate_junction = exon_boundaries[-2] + 1

        # Diagnostic: check coordinate alignment
        utr5_length = sum(len(exon) for exon in transcript.utr5s) if transcript.utr5s else 0
        logger.info(f"  {gene_name} coordinate system check:")
        logger.info(f"    5' UTR length: {utr5_length}")
        logger.info(f"    Penultimate junction (start of last exon): {penultimate_junction}")
        logger.info(f"    Last nt of penultimate exon: {exon_boundaries[-2]}")
        logger.info(f"    First few model prediction positions: {ptc_positions[:5]}")
        logger.info(f"    Exon boundaries: {exon_boundaries}")

        # Store predictions
        for stop_codon, predictions_ai in predictions_by_stop.items():
            for pos, pred_ai, pred_a, pred_b in zip(
                ptc_positions, predictions_ai, predictions_a, predictions_b
            ):
                data_entry = {
                    "gene": gene_name,
                    "transcript_id": config["transcript_id"],
                    "ptc_position": pos,
                    "prediction_ai": pred_ai,
                    "prediction_b": pred_b,
                    "penultimate_junction": penultimate_junction,
                    "data_type": "prediction",
                    "stop_type": stop_codon.replace("T", "U"),
                }
                if INCLUDE_NMDETECTIVE_A:
                    data_entry["prediction_a"] = pred_a
                all_data.append(data_entry)

        # Match the exact codon mutated during DMS PE preprocessing.
        pe_nt_positions = (
            penultimate_junction
            - 1
            + pe_data["PTC_pos_rev"].values * 3
            + DMS_MUTATION_INDEX_ADJUSTMENTS[gene_name]
        )
        model_values_ai = np.median(
            np.asarray(list(predictions_by_stop.values()), dtype=float), axis=0
        )
        if SCALE_DMS_TO_MODEL:
            dms_values = scale_dms_to_model_predictions(
                pe_data["NMDeff"].values,
                np.asarray(ptc_positions),
                model_values_ai,
                penultimate_junction,
            )
        else:
            dms_values = pe_data["NMDeff"].values
        logger.info(
            f"  Scaled DMS range for {gene_name}: "
            f"[{dms_values.min():.3f}, {dms_values.max():.3f}]"
        )

        # Store PE DMS observations after matching their scale to NMDetective-AI.
        for pos, nmd_eff, stop_type in zip(
            pe_nt_positions, dms_values, pe_data["stop_type"]
        ):
            all_data.append(
                {
                    "gene": gene_name,
                    "transcript_id": config["transcript_id"],
                    "ptc_position": pos,
                    "prediction": nmd_eff,
                    "penultimate_junction": penultimate_junction,
                    "data_type": "observation",
                    "stop_type": stop_type,
                }
            )
        # Store genomic PTC data (converted to this gene's coordinate system)
        for ejc_dist, nmd_eff, region in zip(
            genomic_ptc["PTC_EJC_dist"], genomic_ptc["NMDeff_Norm"], genomic_ptc["region"]
        ):
            ptc_abs_pos = penultimate_junction + ejc_dist
            all_data.append(
                {
                    "gene": gene_name,
                    "transcript_id": config["transcript_id"],
                    "ptc_position": ptc_abs_pos,
                    "prediction": nmd_eff,
                    "penultimate_junction": penultimate_junction,
                    "data_type": "genomic_ptc",
                    "region": region,
                }
            )

    df = pd.DataFrame(all_data)
    logger.info(f"Processed {len(df)} total data points")

    return df


def _dms_loess(obs_df_plot):
    """Median DMS value per position and its LOESS fit (frac 0.2)."""
    grouped = obs_df_plot.groupby("ptc_position")["prediction"].median().reset_index()
    positions = grouped["ptc_position"].values
    values = grouped["prediction"].values
    order = np.argsort(positions)
    loess_result = lowess(values[order], positions[order], frac=0.2)
    return positions, values, loess_result[:, 0], loess_result[:, 1]


def _fit_4pl(pred_points, pe_start, pe_end):
    """4PL fit to the NMDetective-AI points; x scaled to 0-1 over the plotted window."""
    x_fit_input = pred_points["ptc_position"].values
    y_fit_input = pred_points["prediction_ai"].values
    if len(x_fit_input) < 5 or not np.isfinite(y_fit_input).all():
        return None, None
    x_range = float(pe_end - pe_start) if (pe_end - pe_start) != 0 else 1.0
    x_fit_norm = (x_fit_input - pe_start) / x_range
    a_lower = float(np.min(y_fit_input) - np.abs(np.min(y_fit_input)))
    a_upper = float(np.max(y_fit_input) + np.abs(np.max(y_fit_input)))
    popt, _ = curve_fit(
        four_param_logistic,
        x_fit_norm,
        y_fit_input,
        p0=[float(np.min(y_fit_input)), float(np.max(y_fit_input)), 0.5, 1.0],
        bounds=([a_lower, a_lower, 1e-6, 0.01], [a_upper, a_upper, 1.0, 20.0]),
        maxfev=20000,
    )
    return popt, x_range


LABEL_RED = "#c94f5c"  # darker shade of JUNCTION_COLOR, for legible line labels


def _equation_box(ax, a, c, b, d):
    """4PL equation as a stacked fraction from plain 6/5 pt text (mathtext would shrink it below 5 pt)."""
    from matplotlib.lines import Line2D
    from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea, HPacker, TextArea, VPacker

    def text(t, size=figstyle.BASE_PT, **kw):
        return TextArea(t.replace("-", "\u2212"), textprops=dict(fontsize=size, **kw))

    def minus(v):
        return f"{v:.3g}".replace("-", "\u2212")

    exponent = VPacker(children=[text(f"{b:.3g}", figstyle.SMALL_PT), DrawingArea(1, 2.0)], pad=0, sep=0)
    denominator = HPacker(children=[text(f"1 + (x / {c:.3g})"), exponent], align="bottom", pad=0, sep=0.4)
    denominator.set_figure(ax.figure)
    renderer = ax.figure.canvas.get_renderer()
    width = denominator.get_bbox(renderer).width / renderer.points_to_pixels(1.0) + 1
    bar = DrawingArea(width, 0.8)
    bar.add_artist(Line2D([0, width], [0.4, 0.4], color="black", lw=0.5))
    # numerator a - d, written out with its two fitted values (d < 0 gives "a + |d|")
    op = "+" if d < 0 else "\u2212"
    numerator = f"{minus(a)} {op} {minus(abs(d))}"
    fraction = VPacker(children=[text(numerator), bar, denominator], align="center", pad=0, sep=1)
    sign = "+" if d >= 0 else "\u2212"
    equation = HPacker(children=[text("NMDeff", fontstyle="italic"), text(" \u2248 "), fraction,
                                 text(f" {sign} {minus(abs(d))}")], align="center", pad=0, sep=0)
    title = text("4PL fit equation", figstyle.SMALL_PT, fontweight="bold")
    content = VPacker(children=[title, equation], align="left", pad=0, sep=2)
    box = AnchoredOffsetbox(loc="lower left", child=content, pad=0.3, borderpad=0, frameon=True,
                            bbox_to_anchor=(0.008, 0.04), bbox_transform=ax.transAxes)
    box.patch.set_boxstyle("round,pad=0.2")
    box.patch.set(facecolor="white", alpha=0.9, edgecolor=MODEL_AI_COLOR, linewidth=0.5)
    box.set_zorder(8)
    ax.add_artist(box)


def plot_from_table(df):
    """Fig. 2d (BRCA1) and 2e (ATP7A) at final size (180 x 78 mm)."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    logger.info("Generating plot from processed data...")
    fig, axes = figstyle.figure("Fig2", "de", nrows=2)
    sheets = {}
    for idx, gene_name in enumerate(["BRCA1", "ATP7A"]):
        ax = axes[idx]
        letter = "de"[idx]
        gene_df = df[df["gene"] == gene_name]
        pred_df = gene_df[gene_df["data_type"] == "prediction"].sort_values("ptc_position")
        obs_df = gene_df[gene_df["data_type"] == "observation"].sort_values("ptc_position")
        genomic_ptc_df = gene_df[gene_df["data_type"] == "genomic_ptc"].sort_values("ptc_position")
        penultimate_junction = pred_df["penultimate_junction"].iloc[0]

        # Plotting window: 200 nt upstream to 100 nt downstream of the last exon junction
        pe_start = max(penultimate_junction - MAX_NTS_UPSTREAM, pred_df["ptc_position"].min())
        pe_end = min(penultimate_junction + MAX_NTS_LAST_EXON, pred_df["ptc_position"].max())
        in_window = lambda d: d[(d["ptc_position"] >= pe_start) & (d["ptc_position"] <= pe_end)]
        pred_df_plot = in_window(pred_df)
        pred_points = aggregate_model_predictions(pred_df_plot)
        obs_df_plot = in_window(obs_df)
        genomic_ptc_plot = in_window(genomic_ptc_df)

        # TCGA background: LOESS fit with bootstrap 95% CI
        x_smooth, y_smooth, y_lower, y_upper = compute_loess_with_ci(
            genomic_ptc_plot["ptc_position"].values, genomic_ptc_plot["prediction"].values,
            frac=0.2, n_bootstrap=100,
        )
        ax.fill_between(x_smooth, y_lower, y_upper, color=TCGA_CI_COLOR, alpha=0.5, lw=0, zorder=2)
        ax.plot(x_smooth, y_smooth, color=TCGA_LOESS_COLOR, lw=1.0, alpha=0.8, zorder=2)

        ax.scatter(pred_points["ptc_position"], pred_points["prediction_ai"], color=MODEL_AI_COLOR,
                   s=6, alpha=0.6, marker="x", linewidths=0.5, zorder=5)
        ax.plot(pred_points["ptc_position"], pred_points["prediction_b"], color=MODEL_B_COLOR,
                lw=0.9, alpha=0.9, linestyle=":", zorder=3)
        ax.scatter(obs_df_plot["ptc_position"], obs_df_plot["prediction"], c=PE_COLOR, s=5, alpha=0.8,
                   marker="o", edgecolors="white", linewidths=0.2, zorder=4)

        obs_positions, obs_values, dms_loess_x, dms_loess_y = _dms_loess(obs_df_plot)
        ax.plot(dms_loess_x, dms_loess_y, color=PE_COLOR, lw=1.2, alpha=0.9, zorder=6)

        # Agreement metrics, at the unique DMS positions
        pred_ai_at_obs = np.interp(obs_positions, pred_points["ptc_position"].values, pred_points["prediction_ai"].values)
        pred_b_at_obs = np.interp(obs_positions, pred_points["ptc_position"].values, pred_points["prediction_b"].values)
        dms_target = (np.interp(obs_positions, dms_loess_x, dms_loess_y) if COMPARE_AGAINST_DMS_LOESS
                      else obs_values)
        dms_loess_at_obs = np.interp(obs_positions, dms_loess_x, dms_loess_y)
        dms_loess_r_squared = 1 - np.sum((obs_values - dms_loess_at_obs) ** 2) / np.sum(
            (obs_values - np.mean(obs_values)) ** 2)
        corr_ai = stats.spearmanr(pred_ai_at_obs, dms_target)[0]
        corr_b = stats.spearmanr(pred_b_at_obs, dms_target)[0]
        shape_r2_ai = stats.pearsonr(pred_ai_at_obs, dms_loess_at_obs)[0] ** 2
        shape_r2_b = stats.pearsonr(pred_b_at_obs, dms_loess_at_obs)[0] ** 2
        tcga_at_obs = np.interp(obs_positions, x_smooth, y_smooth)
        corr_tcga = stats.spearmanr(tcga_at_obs, dms_target)[0]
        shape_r2_tcga = stats.pearsonr(tcga_at_obs, dms_loess_at_obs)[0] ** 2

        tcga_sorted = genomic_ptc_plot.sort_values("ptc_position", kind="stable")
        sheets[f"2{letter} NMDetective"] = pd.DataFrame({
            "PTC position (nt)": pred_points["ptc_position"].values,
            "NMDetective-AI, median over 3 stop codons (crosses)": pred_points["prediction_ai"].values,
            "NMDetective-B (refit) (dotted line)": pred_points["prediction_b"].values,
        })
        sheets[f"2{letter} DMS observations"] = pd.DataFrame({
            "PTC position (nt)": obs_df_plot["ptc_position"].values,
            "Stop codon": obs_df_plot["stop_type"].values,
            "NMD efficiency (DMS)": obs_df_plot["prediction"].values,
        })
        sheets[f"2{letter} DMS LOESS"] = pd.DataFrame({
            "PTC position (nt)": dms_loess_x,
            "DMS median per position": obs_values[np.argsort(obs_positions)],
            "DMS LOESS fit": dms_loess_y,
        })
        sheets[f"2{letter} TCGA LOESS"] = pd.DataFrame({
            "PTC position (nt)": x_smooth,
            "TCGA PTC NMD efficiency (LOESS input)": tcga_sorted["prediction"].values,
            "TCGA LOESS fit": y_smooth,
            "Bootstrap 95% CI lower": y_lower,
            "Bootstrap 95% CI upper": y_upper,
        })
        stats_row = {"Panel": letter, "Gene": gene_name, "Last exon junction (nt)": penultimate_junction,
                     "55 nt threshold (nt)": penultimate_junction - 55,
                     "n DMS PTCs": len(obs_df_plot), "n TCGA PTCs": len(genomic_ptc_plot),
                     "NMDetective-AI ρ": corr_ai, "NMDetective-AI shape r²": shape_r2_ai,
                     "NMDetective-B (refit) ρ": corr_b, "NMDetective-B (refit) shape r²": shape_r2_b,
                     "TCGA LOESS ρ": corr_tcga, "TCGA LOESS shape r²": shape_r2_tcga,
                     "DMS LOESS R²": dms_loess_r_squared}

        sigmoid_label = None
        try:
            popt_sig, x_range = _fit_4pl(pred_points, pe_start, pe_end)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Sigmoid fit failed for {gene_name}: {e}")
            popt_sig = None
        if popt_sig is not None:
            x_sig_norm = np.linspace(0.0, 1.0, 300)
            y_sig = four_param_logistic(x_sig_norm, *popt_sig)
            ax.plot(pe_start + x_sig_norm * x_range, y_sig, color=MODEL_AI_COLOR, lw=1.0, alpha=0.95, zorder=4)
            sig_at_obs = np.interp((obs_positions - pe_start) / x_range, x_sig_norm, y_sig)
            corr_sig = stats.spearmanr(sig_at_obs, dms_target)[0]
            shape_r2_sig = stats.pearsonr(sig_at_obs, dms_loess_at_obs)[0] ** 2
            sigmoid_label = f"NMDetective-AI 4PL fit (ρ = {corr_sig:.3f}, shape r² = {shape_r2_sig:.3f})"

            a_val, d_val, c_val, b_val = popt_sig
            sheets[f"2{letter} 4PL fit"] = pd.DataFrame({
                "PTC position (nt)": pe_start + x_sig_norm * x_range,
                "x (position scaled to 0-1 across the window)": x_sig_norm,
                "NMDetective-AI 4PL fit": y_sig,
            })
            stats_row.update({"NMDetective-AI 4PL fit ρ": corr_sig, "NMDetective-AI 4PL fit shape r²": shape_r2_sig,
                              "4PL a": a_val, "4PL d": d_val, "4PL c (scaled x)": c_val, "4PL b": b_val,
                              "4PL a - d (printed numerator)": a_val - d_val,
                              "Window start (nt)": pe_start, "Window end (nt)": pe_end})
            # y = d + (a - d) / (1 + (x / c)^b); the numerator is printed as its value, a - d
            _equation_box(ax, a_val, c_val, b_val, d_val)

        # Reference lines and their labels
        ax.axvline(penultimate_junction, color=JUNCTION_COLOR, ls="-", alpha=0.8, lw=0.8, zorder=1)
        ax.axvline(penultimate_junction - 55, color=RULE_55NT_COLOR, ls="--", alpha=0.8, lw=0.7, zorder=1)
        ax.text(penultimate_junction - 2, 1.12, "Last exon junction", fontsize=figstyle.SMALL_PT,
                color=LABEL_RED, ha="right", va="top")
        ax.text(penultimate_junction - 57, 1.12, "55 nt threshold", fontsize=figstyle.SMALL_PT,
                color=LABEL_RED, ha="right", va="top")
        ax.text(0.008, 0.97, gene_name, transform=ax.transAxes, fontsize=figstyle.TITLE_PT,
                fontweight="bold", fontstyle="italic", ha="left", va="top")

        ax.set_xlabel("PTC position in transcript (nt)")
        ax.set_ylabel("NMD efficiency")
        ax.grid(True, alpha=0.3)
        ax.set_ylim(-1.2, 1.2)
        ax.set_xlim(pe_start, pe_end)

        handles = [
            Line2D([0], [0], marker="x", color=MODEL_AI_COLOR, ms=3, mew=0.6, ls="None",
                   label=f"NMDetective-AI (ρ = {corr_ai:.3f}, shape r² = {shape_r2_ai:.3f})"),
        ]
        if sigmoid_label is not None:
            handles.append(Line2D([0], [0], color=MODEL_AI_COLOR, lw=1.0, label=sigmoid_label))
        handles += [
            Line2D([0], [0], color=MODEL_B_COLOR, lw=0.9, ls=":",
                   label=f"NMDetective-B (refit) (ρ = {corr_b:.3f}, shape r² = {shape_r2_b:.3f})"),
            (Line2D([0], [0], color=TCGA_LOESS_COLOR, lw=1.0),
             Patch(facecolor=TCGA_CI_COLOR, alpha=0.5)),
            Line2D([0], [0], color=PE_COLOR, lw=1.2, label=f"DMS LOESS fit (R² = {dms_loess_r_squared:.3f})"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor=PE_COLOR, ms=3,
                   label="DMS observations"),
        ]
        labels = [h.get_label() if not isinstance(h, tuple) else
                  f"TCGA LOESS fit ± 95% CI (ρ = {corr_tcga:.3f}, shape r² = {shape_r2_tcga:.3f})"
                  for h in handles]
        handles = [(h[1], h[0]) if isinstance(h, tuple) else h for h in handles]
        ax.legend(handles, labels, loc="upper right", frameon=True, framealpha=0.9, edgecolor="0.8",
                  fancybox=False, handlelength=1.8, borderaxespad=0.2, labelspacing=0.2)
        # printed values of this panel, one per row
        sheets[f"2{letter} statistics"] = pd.Series(stats_row).rename("Value").rename_axis("Quantity").reset_index()

    figstyle.attach_data(fig, sheets)
    return fig


def main(
    figure_label: str | None = None,
    figure_number: str | None = None,
    regenerate: bool = False,
    model_path: Path | str = MODEL_PATH,
):
    """Generate penultimate exon predictions figure.

    Args:
        figure_label: Panel label when called from the manuscript app.
        figure_number: Figure number when called from the manuscript app.
        regenerate: If False and source data exists, skip processing.
        model_path: NMDetective-AI checkpoint to evaluate.
    """
    paths = get_paths(
        script_name=SCRIPT_NAME,
        figure_label=figure_label,
        figure_number=figure_number,
        source_data_ext=".xlsx",
    )

    # Check if source data already exists
    if not regenerate and paths.source_data.exists():
        logger.info(f"Loading existing source data from {paths.source_data}")
        df_dict = pd.read_excel(paths.source_data, sheet_name=None)
        df = pd.concat(df_dict.values(), ignore_index=True)
    else:
        logger.info("Processing data...")
        df = process_data(model_path=model_path)

        # Save source data as XLSX with separate sheets for each panel (gene)
        paths.source_data.parent.mkdir(parents=True, exist_ok=True)
        with pd.ExcelWriter(paths.source_data, engine="openpyxl") as writer:
            for gene_name in ["BRCA1", "ATP7A"]:
                gene_df = df[df["gene"] == gene_name].copy()
                panel_name = "Panel_A_BRCA1" if gene_name == "BRCA1" else "Panel_B_ATP7A"
                gene_df.to_excel(writer, sheet_name=panel_name, index=False)
        logger.info(f"Source data saved to {paths.source_data}")

    # Generate and save figure
    pdf = figstyle.save(plot_from_table(df), "Fig2", "de")
    logger.info(f"Figure saved to {pdf}")

    logger.success("Penultimate exon predictions complete!")


if __name__ == "__main__":
    main()
