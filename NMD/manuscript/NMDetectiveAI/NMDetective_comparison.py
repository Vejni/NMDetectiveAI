"""
Compare NMDetective-A, NMDetective-B, and NMDetective-AI across multiple datasets.

This script evaluates:
- NMDetective-A: Random Forest Regressor
- NMDetective-B: Simple decision tree
- NMDetective-AI: Deep learning model with Orthrus encoder

on somatic TCGA, germline TCGA, and GTEx datasets.
"""

import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to avoid libstdc++ issues

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
from tqdm import tqdm
from loguru import logger
from sklearn.metrics import r2_score
from scipy.stats import spearmanr
from torch.utils.data import DataLoader
import pickle

from NMD.config import (
    CONTRASTING_3_COLOURS,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    VALIDATION_CHROMOSOME_SPLITS,
)
from NMD.manuscript import figstyle
from NMD.manuscript.output import get_paths
from NMD.modeling.TrainerConfig import TrainerConfig
from NMD.modeling.SequenceDataset import SequenceDataset
from NMD.modeling.models.NMDetectiveB import NMDetectiveB
from NMD.modeling.models.NMDetectiveB_original import NMDetectiveB_original
from NMD.modeling.models.NMDetectiveAI import NMDetectiveAI
from NMD.modeling.models.PublishedNMDetectiveA import (
    lookup_published_nmdetective_a,
)
from NMD.utils import load_model, collate_fn


# ============================================================================
# CONFIGURATION
# ============================================================================

SCRIPT_NAME = "NMDetective_comparison"

# Target column selection
NMD_COLUMN = "NMDeff_Norm" 

# Input data paths
SOMATIC_TCGA_CSV = PROCESSED_DATA_DIR / "PTC" / "somatic_TCGA.csv"
SOMATIC_TCGA_PKL = PROCESSED_DATA_DIR / "PTC" / "somatic_TCGA.pkl"
GERMLINE_TCGA_CSV = PROCESSED_DATA_DIR / "PTC" / "germline_TCGA.csv"
GERMLINE_TCGA_PKL = PROCESSED_DATA_DIR / "PTC" / "germline_TCGA.pkl"
GTEX_CSV = PROCESSED_DATA_DIR / "PTC" / "GTEx.csv"
GTEX_PKL = PROCESSED_DATA_DIR / "PTC" / "GTEx.pkl"

# NMDetective-AI checkpoints for each chromosome holdout. The chr1+chr17 model
# remains the primary model used elsewhere in the project.
MODEL_PATHS = {
    "chr1_chr17": MODELS_DIR / "NMDetectiveAI.pt",
    "chr19": MODELS_DIR / "NMDetectiveAI_chr19.pt",
    "chr12_chr21": MODELS_DIR / "NMDetectiveAI_chr12_chr21.pt",
    "chr6_chr17": MODELS_DIR / "NMDetectiveAI_chr6_chr17.pt",
    "chr3_chr18": MODELS_DIR / "NMDetectiveAI_chr3_chr18.pt",
}

# Plot aesthetics
NMDETECTIVE_A_COLOR = CONTRASTING_3_COLOURS[1]  # Model A color
NMDETECTIVE_B_COLOR = CONTRASTING_3_COLOURS[0]  # Model B color
NMDETECTIVE_B_ORIGINAL_COLOR = '#9b59b6'  # Model B_original color (purple)
NMDETECTIVE_AI_COLOR = CONTRASTING_3_COLOURS[2]  # Model AI color
DATASET_TICKS = {
    "TCGA somatic\n(validation set)": "TCGA somatic\n(validation)",
    "TCGA germline\n(validation set)": "TCGA germline\n(validation)",
    "GTEx": "GTEx\n(test)",
}
MODEL_ORDER = [
    "NMDetective-A",
    "NMDetective-B (original)",
    "NMDetective-B (refit)",
    "NMDetective-AI",
]
MODEL_COLORS = {
    "NMDetective-A": NMDETECTIVE_A_COLOR,
    "NMDetective-B (original)": NMDETECTIVE_B_ORIGINAL_COLOR,
    "NMDetective-B (refit)": NMDETECTIVE_B_COLOR,
    "NMDetective-AI": NMDETECTIVE_AI_COLOR,
}


# ============================================================================
# HELPER FUNCTIONS - NMDEtective-AI Model
# ============================================================================

def setup_model(config: TrainerConfig, device: torch.device):
    """Setup and return the NMDetectiveAI model."""
    model = NMDetectiveAI(
        hidden_dims=config.dnn_hidden_dims,
        dropout=config.dnn_dropout,
        random_init=config.random_init,
        use_mlm=config.Orthrus_MLM,
        activation_function=config.activation_function,
        use_layer_norm=config.use_layer_norm,
    ).to(device)
    return model


def predict_nmdetective_ai(df, sequences, model, device):
    """
    Generate NMDEtective-AI predictions using the finetuned Orthrus model.
    
    Args:
        df: DataFrame with metadata
        sequences: List of sequence tensors
        model: Trained NMDOrthrus model
        device: torch device
        
    Returns:
        Array of predictions
    """
    eval_dataset = SequenceDataset(df, sequences, label_col="NMD")
    eval_loader = DataLoader(eval_dataset, batch_size=1, collate_fn=collate_fn)
    
    predictions = []
    model.eval()
    
    with torch.no_grad():
        for batch_sequences, batch_lengths, _ in tqdm(eval_loader):
            batch_sequences, batch_lengths = [
                x.to(device) for x in (batch_sequences, batch_lengths)
            ]
            outputs = model(batch_sequences, batch_lengths)
            predictions.extend(outputs.cpu().numpy())
    
    return np.array(predictions)


# ============================================================================
# DATA LOADING AND PREPARATION
# ============================================================================

def load_and_prepare_data(csv_path, pkl_path, dataset_name, col):
    """
    Load and prepare a dataset for evaluation.
    
    Args:
        csv_path: Path to CSV file with metadata
        pkl_path: Path to pickle file with sequences
        dataset_name: Name of the dataset for logging
        col: Name of the target column (e.g., 'NMDeff' or 'NMDeff_Norm')
        
    Returns:
        Tuple of (df, sequences) where df has standardized column names
    """
    logger.info(f"Loading {dataset_name} from {csv_path}")
    df = pd.read_csv(csv_path)
    
    # Rename target column to NMD for consistency
    df.rename(columns={col: "NMD"}, inplace=True)
    
    # Load sequences
    logger.info(f"Loading sequences from {pkl_path}")

    with open(pkl_path, "rb") as f:
        sequences = pickle.load(f)
    
    logger.info(f"Loaded {len(df)} samples and {len(sequences)} sequences from {dataset_name}")

    
    return df, sequences


# ============================================================================
# DATA PROCESSING
def process_data():
    """Compute plotted metrics for all models and chromosome holdouts."""
    logger.info("Starting data processing...")
    logger.info(f"Using NMD column: {NMD_COLUMN}")
    
    # Load TCGA datasets before building the shared chromosome-based split.
    df_somatic, seq_somatic = load_and_prepare_data(
        SOMATIC_TCGA_CSV, SOMATIC_TCGA_PKL, "somatic TCGA", col=NMD_COLUMN
    )
    df_germline, seq_germline = load_and_prepare_data(
        GERMLINE_TCGA_CSV, GERMLINE_TCGA_PKL, "germline TCGA", col=NMD_COLUMN
    )
    df_gtex, seq_gtex = load_and_prepare_data(
        GTEX_CSV, GTEX_PKL, "GTEx", col=NMD_COLUMN
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    results = []

    for split_name, validation_chromosomes in VALIDATION_CHROMOSOME_SPLITS.items():
        logger.info(f"Processing validation split {split_name}: {validation_chromosomes}")
        model_path = MODEL_PATHS[split_name]
        if not model_path.exists():
            raise FileNotFoundError(
                f"NMDetective-AI checkpoint for {split_name} is missing: {model_path}"
            )

        somatic_val_mask = df_somatic["chr"].isin(validation_chromosomes)
        germline_val_mask = df_germline["chr"].isin(validation_chromosomes)
        df_train = pd.concat(
            [
                df_somatic.loc[~somatic_val_mask],
                df_germline.loc[~germline_val_mask],
            ],
            ignore_index=True,
        )
        df_somatic_val = df_somatic.loc[somatic_val_mask].copy().reset_index(drop=True)
        df_germline_val = df_germline.loc[germline_val_mask].copy().reset_index(drop=True)
        seq_somatic_val = [
            sequence
            for sequence, is_validation in zip(seq_somatic, somatic_val_mask)
            if is_validation
        ]
        seq_germline_val = [
            sequence
            for sequence, is_validation in zip(seq_germline, germline_val_mask)
            if is_validation
        ]
        logger.info(
            "Training: {} somatic + {} germline; validation: {} somatic + {} germline",
            int((~somatic_val_mask).sum()),
            int((~germline_val_mask).sum()),
            len(df_somatic_val),
            len(df_germline_val),
        )

        nmdetective_b = NMDetectiveB()
        nmdetective_b.fit(df_train, label_col="NMD")
        nmdetective_b_original = NMDetectiveB_original()
        nmdetective_b_original.fit(df_train, label_col="NMD")

        model_ai = setup_model(TrainerConfig(), device)
        load_model(model_ai, model_path, device=device)
        datasets = [
            ("TCGA somatic\n(validation set)", df_somatic_val, seq_somatic_val),
            ("TCGA germline\n(validation set)", df_germline_val, seq_germline_val),
            ("GTEx", df_gtex, seq_gtex),
        ]

        for dataset_name, df, sequences in datasets:
            logger.info(f"Evaluating {dataset_name} for {split_name}")
            legacy_a = lookup_published_nmdetective_a(df)
            eligible_mask = legacy_a["legacy_a_status"].str.startswith("matched_")
            if not eligible_mask.any():
                raise ValueError(
                    f"{dataset_name}: no variants have an unambiguous published "
                    "NMDetective-A score"
                )
            if legacy_a.loc[eligible_mask, "legacy_a_prediction"].isna().any():
                raise ValueError(f"{dataset_name}: a matched NMDetective-A score is missing")

            predictions = {
                "NMDetective-A": (
                    df.loc[eligible_mask, "NMD"],
                    legacy_a.loc[eligible_mask, "legacy_a_prediction"].to_numpy(),
                ),
                "NMDetective-B (original)": (
                    df["NMD"],
                    nmdetective_b_original.predict(df),
                ),
                "NMDetective-B (refit)": (df["NMD"], nmdetective_b.predict(df)),
                "NMDetective-AI": (
                    df["NMD"],
                    predict_nmdetective_ai(df, sequences, model_ai, device).flatten(),
                ),
            }
            for model_name, (observed, predicted) in predictions.items():
                results.append(
                    {
                        "Dataset": dataset_name,
                        "Validation split": split_name,
                        "Model": model_name,
                        "R²": r2_score(observed, predicted),
                        "Spearman ρ": spearmanr(observed, predicted)[0],
                    }
                )

        del model_ai
        if device.type == "cuda":
            torch.cuda.empty_cache()
    
    logger.info("Data processing complete!")
    return pd.DataFrame(results)


# ============================================================================
# PLOTTING
# ============================================================================

def plot_from_table(results_df):
    """Model comparison at final size (Fig. 1c).

    Bars: chr1+chr17 holdout (final model); dark segment = Spearman rho, light =
    R² (negative R² drawn as 0 and labelled ~0). Points: the four other
    chromosome holdouts. Values are centred on each bar, above that bar's points.
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.legend_handler import HandlerTuple

    logger.info("Creating comparison stacked bar plot...")
    fig, ax = figstyle.figure("Fig1", "c")
    datasets = results_df["Dataset"].drop_duplicates().tolist()
    x = np.arange(len(datasets))
    width = 0.21
    other_splits = [s for s in VALIDATION_CHROMOSOME_SPLITS if s != "chr1_chr17"]
    split_offsets = np.linspace(-width * 0.3, width * 0.3, len(other_splits))
    point_kw = dict(s=5, facecolor="white", edgecolor="black", linewidth=0.4, zorder=3)
    plotted = []  # rows of Source Data: one per bar and per point

    for model_index, model_name in enumerate(MODEL_ORDER):
        offset = (model_index - 1.5) * width
        color = MODEL_COLORS[model_name]
        final = (
            results_df[(results_df["Model"] == model_name) & (results_df["Validation split"] == "chr1_chr17")]
            .set_index("Dataset")[["R²", "Spearman ρ"]].reindex(datasets)
        )
        r2 = final["R²"].to_numpy()
        rho = final["Spearman ρ"].to_numpy()
        r2_bar = np.maximum(r2, 0)
        ax.bar(x + offset, r2_bar, width, color=color, alpha=0.55, linewidth=0)
        ax.bar(x + offset, rho - r2_bar, width, bottom=r2_bar, color=color, linewidth=0)
        for i, dataset_name in enumerate(datasets):
            plotted.append({"Dataset": dataset_name, "Model": model_name, "Shown as": "bar",
                            "Training holdout": "chr1, chr17 (final model)",
                            "Spearman ρ": rho[i], "R²": r2[i]})

        for i, dataset_name in enumerate(datasets):
            rho_top, r2_top = rho[i], r2_bar[i]
            # NMDetective-A and -B (original) on GTEx do not depend on the training split
            if not (dataset_name == "GTEx" and model_name in {"NMDetective-A", "NMDetective-B (original)"}):
                obs = results_df[(results_df["Dataset"] == dataset_name) & (results_df["Model"] == model_name)]
                obs = obs.set_index("Validation split").reindex(other_splits)
                px = i + offset + split_offsets
                ax.scatter(px, obs["Spearman ρ"], marker="o", **point_kw)
                ax.scatter(px, obs["R²"].clip(lower=0), marker="^", **point_kw)
                for split, row in obs.iterrows():
                    plotted.append({"Dataset": dataset_name, "Model": model_name, "Shown as": "point",
                                    "Training holdout": split.replace("_", ", "),
                                    "Spearman ρ": row["Spearman ρ"], "R²": row["R²"]})
                rho_top = max(rho_top, obs["Spearman ρ"].max())
                r2_top = max(r2_top, obs["R²"].max())
            ax.text(i + offset, rho_top + 0.012, f"{rho[i]:.2f}", ha="center", va="bottom",
                    fontsize=figstyle.SMALL_PT)
            r2_text = "~0" if r2[i] < 0 else f"{r2[i]:.2f}"
            ax.text(i + offset, r2_top + 0.012, r2_text, ha="center", va="bottom",
                    fontsize=figstyle.SMALL_PT,
                    color="black" if model_name == "NMDetective-B (refit)" else "white")

    ax.set_ylabel("Spearman ρ; R²")
    ax.set_xticks(x)
    ax.set_xticklabels([DATASET_TICKS.get(d, d) for d in datasets])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 0.82)
    ax.set_xlim(-0.5, len(datasets) - 0.5)
    ax.yaxis.grid(True, alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)
    ax.text(0.995, 0.995, "Bars: chr1, chr17 holdout (final model)\nPoints: four other chromosome holdouts",
            transform=ax.transAxes, ha="right", va="top", fontsize=figstyle.SMALL_PT)

    marker_kw = dict(color="black", markerfacecolor="white", linestyle="None", markersize=2.5, markeredgewidth=0.4)
    handles = [Patch(facecolor=MODEL_COLORS[m]) for m in MODEL_ORDER] + [
        (Patch(facecolor="0.35"), Line2D([], [], marker="o", **marker_kw)),
        (Patch(facecolor="0.75"), Line2D([], [], marker="^", **marker_kw)),
    ]
    labels = MODEL_ORDER + ["Spearman ρ", "R²"]
    fig.legend(handles, labels, loc="outside upper center", ncol=3, columnspacing=1.0,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)})
    table = pd.DataFrame(plotted)
    table["Note"] = np.where(table["R²"] < 0, "negative R² drawn as 0, labelled ~0", "")
    figstyle.attach_data(fig, {"1c": table})
    return fig


# ============================================================================
# MAIN FUNCTION
# ============================================================================

def main(
    figure_label: str | None = None,
    figure_number: str | None = None,
    regenerate: bool = False,
):
    """Generate NMDetective model comparison bar plot.

    Args:
        figure_label: Panel label when called from the manuscript app.
        figure_number: Figure number when called from the manuscript app.
        regenerate: If False and source data exists, skip processing.
    """
    paths = get_paths(
        script_name=SCRIPT_NAME,
        figure_label=figure_label,
        figure_number=figure_number,
    )
    logger.info("Starting NMDEtective comparison analysis")

    # Check if source data already exists
    if not regenerate and paths.source_data.exists():
        logger.info(f"Loading existing source data from {paths.source_data}")
        results_df = pd.read_csv(paths.source_data)
    else:
        results_df = process_data()
        paths.source_data.parent.mkdir(parents=True, exist_ok=True)
        results_df.to_csv(paths.source_data, index=False)
        logger.info(f"Source data saved to {paths.source_data}")

    # Create and save figure
    fig = plot_from_table(results_df)
    pdf = figstyle.save(fig, "Fig1", "c")
    logger.info(f"Figure saved to {pdf}")

    logger.success("NMDetective comparison complete!")


if __name__ == "__main__":
    main()
