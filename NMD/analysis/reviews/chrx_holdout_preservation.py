#!/usr/bin/env python
"""Evaluate the chrX-excluded NMDetective-AI model on excluded chrX examples.

The analysis has two independent checks:
1. Raw chrX PTCs in the quality-controlled datasets immediately before chrX
   exclusion are treated as an external ASE holdout.
2. The endogenous-locus-independent DMS measurements for ATP7A, KDM6A, and
   CDKL5 test whether agreement with experimental NMD profiles is preserved.
"""

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from loguru import logger
from scipy.stats import pearsonr, spearmanr

from NMD.config import MODELS_DIR, PROCESSED_DATA_DIR, PROJ_ROOT
from NMD.modeling.TrainerConfig import TrainerConfig
from NMD.modeling.evaluation import load_ptc_model, predict_on_dataset
from NMD.modeling.features import load_data


OUTPUT_FIGURE = PROJ_ROOT / "manuscript/figures/review_figs/chrx_holdout_preservation.png"
OUTPUT_TABLE = OUTPUT_FIGURE.with_suffix(".csv")
LABEL_COL = "NMDeff_Norm"
CHECKPOINTS = {
    "NMDetective-AI-original": MODELS_DIR / "NMDetectiveAI.pt",
    "NMDetective-AI chrX-excluded": MODELS_DIR / "NMDetectiveAI_fin.pt",
}
CHR_X_DATASETS = {
    "somatic TCGA": PROCESSED_DATA_DIR / "PTC/somatic_TCGA_cv_phase2_retain_singletons",
    "germline TCGA": PROCESSED_DATA_DIR / "PTC/germline_TCGA_cv_phase2_retain_singletons",
}
DMS_COHORTS = {
    "ATP7A\npenultimate exon": ("DMS_PE", "ATP7A"),
    "KDM6A\nstart-proximal": ("DMS_SP", "KDM6A"),
    "CDKL5\nstart-proximal": ("DMS_SP", "CDKL5"),
}
MODEL_COLORS = {
    "NMDetective-AI-original": "#7a7a7a",
    "NMDetective-AI chrX-excluded": "#1f5a88",
}
SOURCE_COLORS = {"somatic TCGA": "#d06b3c", "germline TCGA": "#5a8f6b"}


def subset_sequences(sequences, mask: np.ndarray) -> list:
    """Keep encoded sequences whose aligned metadata rows are selected by ``mask``."""
    return [sequence for sequence, keep in zip(sequences, mask) if keep]


def load_chrx_holdout() -> tuple[list, pd.DataFrame]:
    """Load QC-passing chrX PTCs immediately before the chrX exclusion step."""
    sequence_sets = []
    tables = []
    for source, dataset_path in CHR_X_DATASETS.items():
        sequences, metadata = load_data(dataset_path)
        mask = metadata["chr"].isin(["chrX", "X"]).to_numpy()
        selected = metadata.loc[mask].copy().reset_index(drop=True)
        selected["source"] = source
        sequence_sets.extend(subset_sequences(sequences, mask))
        tables.append(selected)

    holdout = pd.concat(tables, ignore_index=True)
    valid = holdout[LABEL_COL].replace([np.inf, -np.inf], np.nan).notna().to_numpy()
    holdout = holdout.loc[valid].reset_index(drop=True)
    sequence_sets = subset_sequences(sequence_sets, valid)
    if holdout.empty:
        raise ValueError("No finite-label chrX variants were available for evaluation")
    return sequence_sets, holdout


def load_dms_cohorts() -> dict[str, tuple[list, pd.DataFrame]]:
    """Load encoded DMS sequences and observations for the requested chrX genes."""
    cohorts = {}
    for cohort_name, (dataset_name, gene_name) in DMS_COHORTS.items():
        data_dir = PROCESSED_DATA_DIR / dataset_name
        with open(data_dir / "processed_sequences.pkl", "rb") as handle:
            sequences = pickle.load(handle)
        metadata = pd.read_csv(data_dir / "fitness.csv")
        mask = metadata["gene"].eq(gene_name).to_numpy()
        selected = metadata.loc[mask].copy().reset_index(drop=True)
        selected["cohort"] = cohort_name.replace("\n", " ")
        cohorts[cohort_name] = (subset_sequences(sequences, mask), selected)
    return cohorts


def predict_both_models(
    sequences: list,
    metadata: pd.DataFrame,
    device: torch.device,
) -> pd.DataFrame:
    """Attach paired original and chrX-excluded predictions to one cohort."""
    config = TrainerConfig()
    config.normalize = True
    predicted = metadata.copy()
    for model_label, checkpoint_path in CHECKPOINTS.items():
        if not checkpoint_path.exists():
            raise FileNotFoundError(checkpoint_path)
        model = load_ptc_model(checkpoint_path, config, device)
        predictions, _ = predict_on_dataset(model, sequences, predicted, LABEL_COL, device)
        predicted[model_label] = predictions
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return predicted


def correlation_metrics(
    data: pd.DataFrame,
    cohort: str,
    source: str,
) -> list[dict]:
    """Calculate observed-versus-predicted correlations for both checkpoints."""
    rows = []
    for model_label in CHECKPOINTS:
        valid = data[[LABEL_COL, model_label]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(valid) < 3:
            raise ValueError(f"{cohort} has fewer than three finite observations")
        rows.append(
            {
                "cohort": cohort,
                "source": source,
                "model": model_label,
                "n": len(valid),
                "pearson_r": pearsonr(valid[LABEL_COL], valid[model_label]).statistic,
                "spearman_rho": spearmanr(valid[LABEL_COL], valid[model_label]).statistic,
            }
        )
    return rows


def plot_results(
    holdout: pd.DataFrame,
    dms_predictions: dict[str, pd.DataFrame],
    metrics: pd.DataFrame,
) -> None:
    """Plot paired chrX holdout and DMS agreement for original and revised models."""
    figure, axes = plt.subplots(1, 3, figsize=(19, 5.8))
    limits = np.array(
        [
            holdout[LABEL_COL].min(),
            holdout[LABEL_COL].max(),
            *[holdout[model].min() for model in CHECKPOINTS],
            *[holdout[model].max() for model in CHECKPOINTS],
        ]
    )
    padding = 0.05 * np.ptp(limits)
    lower, upper = limits.min() - padding, limits.max() + padding

    for axis, model_label in zip(axes[:2], CHECKPOINTS):
        for source, color in SOURCE_COLORS.items():
            source_data = holdout.loc[holdout["source"].eq(source)]
            axis.scatter(
                source_data[LABEL_COL],
                source_data[model_label],
                s=32,
                alpha=0.75,
                color=color,
                edgecolor="none",
                label=source,
            )
        overall = metrics.loc[
            (metrics["cohort"] == "chrX ASE holdout")
            & (metrics["source"] == "combined")
            & (metrics["model"] == model_label)
        ].iloc[0]
        axis.plot([lower, upper], [lower, upper], color="0.35", linestyle="--", linewidth=1)
        axis.set_xlim(lower, upper)
        axis.set_ylim(lower, upper)
        axis.set_aspect("equal", adjustable="box")
        axis.set_title(model_label, fontsize=13, fontweight="bold")
        axis.set_xlabel("Observed NMD efficiency")
        axis.text(
            0.04,
            0.96,
            f"n={overall.n}\nPearson r={overall.pearson_r:.2f}\nSpearman $\\rho$={overall.spearman_rho:.2f}",
            transform=axis.transAxes,
            va="top",
            fontsize=10,
            bbox={"facecolor": "white", "edgecolor": "0.75", "alpha": 0.9},
        )
    axes[0].set_ylabel("Predicted NMD efficiency")
    axes[0].legend(title="Pre-exclusion source", fontsize=9, title_fontsize=9, loc="lower right")

    dms_metrics = metrics.loc[metrics["source"].eq("DMS")].copy()
    cohort_order = list(DMS_COHORTS)
    x_positions = np.arange(len(cohort_order))
    width = 0.34
    for index, model_label in enumerate(CHECKPOINTS):
        values = (
            dms_metrics.loc[dms_metrics["model"].eq(model_label)]
            .set_index("cohort")
            .reindex([name.replace("\n", " ") for name in cohort_order])
        )
        bars = axes[2].bar(
            x_positions + (index - 0.5) * width,
            values["spearman_rho"],
            width,
            color=MODEL_COLORS[model_label],
            label=model_label,
        )
        for bar, count in zip(bars, values["n"]):
            axes[2].annotate(
                f"{bar.get_height():.2f}",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                ha="center",
                va="bottom" if bar.get_height() >= 0 else "top",
                fontsize=9,
                xytext=(0, 3 if bar.get_height() >= 0 else -3),
                textcoords="offset points",
            )
            axes[2].annotate(
                f"n={count}",
                (bar.get_x() + bar.get_width() / 2, -0.08),
                ha="center",
                va="top",
                fontsize=8,
            )
    axes[2].set_title("chrX DMS agreement", fontsize=13, fontweight="bold")
    axes[2].set_ylabel("Spearman $\\rho$ with observed NMD efficiency")
    axes[2].set_xticks(x_positions)
    axes[2].set_xticklabels(cohort_order)
    axes[2].set_ylim(min(-0.15, dms_metrics["spearman_rho"].min() - 0.1), 1.0)
    axes[2].axhline(0, color="0.35", linewidth=0.8)
    axes[2].legend(fontsize=9, loc="upper right")
    axes[2].grid(axis="y", alpha=0.25)

    figure.suptitle("ChrX-excluded model performance on held-out chrX variants and DMS", fontweight="bold")
    figure.tight_layout()
    figure.savefig(OUTPUT_FIGURE, dpi=300, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    """Generate the reviewer-response chrX holdout preservation figure and metrics."""
    OUTPUT_FIGURE.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Loading the pre-exclusion chrX ASE holdout")
    chr_x_sequences, chr_x_holdout = load_chrx_holdout()
    chr_x_holdout = predict_both_models(chr_x_sequences, chr_x_holdout, device)

    metric_rows = correlation_metrics(chr_x_holdout, "chrX ASE holdout", "combined")
    for source, source_data in chr_x_holdout.groupby("source"):
        metric_rows.extend(correlation_metrics(source_data, "chrX ASE holdout", source))

    dms_predictions = {}
    for cohort, (sequences, metadata) in load_dms_cohorts().items():
        logger.info(f"Scoring {cohort.replace(chr(10), ' ')} DMS variants")
        predicted = predict_both_models(sequences, metadata, device)
        dms_predictions[cohort] = predicted
        metric_rows.extend(correlation_metrics(predicted, cohort.replace("\n", " "), "DMS"))

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(OUTPUT_TABLE, index=False)
    plot_results(chr_x_holdout, dms_predictions, metrics)
    logger.success(f"Saved figure to {OUTPUT_FIGURE}")
    logger.success(f"Saved metrics to {OUTPUT_TABLE}")


if __name__ == "__main__":
    main()