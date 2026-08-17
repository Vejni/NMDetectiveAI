#!/usr/bin/env python
"""Plot filter-trajectory, prediction-agreement, and PE sensitivity metrics."""

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from scipy.optimize import curve_fit

from NMD.config import MODELS_DIR, PROCESSED_DATA_DIR, PROJ_ROOT
from NMD.modeling.SequenceDataset import SequenceDataset
from NMD.modeling.TrainerConfig import TrainerConfig
from NMD.modeling.evaluation import (
    calculate_metrics,
    load_ptc_model,
    predict_on_dataset,
)
from NMD.modeling.features import load_data
from NMD.utils import collate_fn


OUTPUT_PATH = PROJ_ROOT / "manuscript/figures/review_figs/filters_metrics.png"
TRAJECTORY_METRICS = PROJ_ROOT / "reviews/sensitivity/phase2_to_purity_source_metrics.csv"
DMS_PE_DIR = PROCESSED_DATA_DIR / "DMS_PE"
FINAL_CHECKPOINT = (
    PROJ_ROOT
    / "out/PTC/sensitivity_phase2/fixed_chr1_17_phase3_profile_aware_no_tpm_chr1_chr17_normalize_ihbzg81o/ihbzg81o.pt"
)

RUN_ORDER = [
    "nmdetectiveai_baseline",
    "phase2_add_germline",
    "phase2_cancer_gene_exclusion",
    "phase2_retain_singletons",
    "phase2_chrX_exclusion",
    "phase2_mappability_filter",
    "phase3_purity_regression_no_pangolin",
    "phase3_profile_aware_no_tpm",
]
RUN_LABELS = {
    "nmdetectiveai_baseline": "NMDetective-AI-original",
    "phase2_add_germline": "germline inclusion",
    "phase2_cancer_gene_exclusion": "cancer-gene exclusion",
    "phase2_retain_singletons": "retain singletons",
    "phase2_chrX_exclusion": "chrX exclusion",
    "phase2_mappability_filter": "mappability filter",
    "phase3_purity_regression_no_pangolin": "purity/ploidy regression",
    "phase3_profile_aware_no_tpm": "no TPM regression",
}
SOURCE_ORDER = ["somatic holdout", "germline holdout", "GTEx"]
SOURCE_COLORS = {
    "somatic holdout": "#1b9e77",
    "germline holdout": "#d95f02",
    "GTEx": "#7570b3",
}
CHECKPOINTS = {
    "nmdetectiveai_baseline": MODELS_DIR / "NMDetectiveAI.pt",
    "phase2_add_germline": PROJ_ROOT
    / "out/PTC/sensitivity_phase2/fixed_chr1_chr17_phase2_add_germline_normalize_ojpux4ox/ojpux4ox.pt",
    "phase2_cancer_gene_exclusion": PROJ_ROOT
    / "out/PTC/sensitivity_phase2/fixed_chr1_chr17_phase2_cancer_gene_exclusion_normalize_nbxqt2tu/nbxqt2tu.pt",
    "phase2_retain_singletons": PROJ_ROOT
    / "out/PTC/sensitivity_phase2/fixed_chr1_chr17_phase2_retain_singletons_normalize_i27z6awr/i27z6awr.pt",
    "phase2_chrX_exclusion": PROJ_ROOT
    / "out/PTC/sensitivity_phase2/fixed_chr1_chr17_phase2_chrX_exclusion_normalize_pt01781x/pt01781x.pt",
    "phase2_mappability_filter": PROJ_ROOT
    / "out/PTC/sensitivity_phase2/fixed_chr1_chr17_phase2_mappability_filter_normalize_tr2ds0g5/tr2ds0g5.pt",
    "phase3_purity_regression_no_pangolin": PROJ_ROOT
    / "out/PTC/sensitivity_phase2/fixed_chr1_chr17_phase3_purity_regression_no_pangolin_normalize_zbkp808m/zbkp808m.pt",
    "phase3_profile_aware_no_tpm": FINAL_CHECKPOINT,
}
PE_GENE_ADJUSTMENT = {"BRCA1": 0, "ATP7A": -1}


def _predict(model, sequences, metadata, device):
    """Predict an ordered sequence collection."""
    dummy = metadata.copy()
    dummy["label"] = 0.0
    dataset = SequenceDataset(dummy, sequences, label_col="label")
    loader = torch.utils.data.DataLoader(dataset, batch_size=4, collate_fn=collate_fn)
    predictions = []
    model.eval()
    with torch.no_grad():
        for batch_sequences, batch_lengths, _ in loader:
            batch_sequences = batch_sequences.to(device)
            batch_lengths = batch_lengths.to(device)
            values = model(batch_sequences, batch_lengths).squeeze()
            predictions.extend(np.atleast_1d(values.cpu().numpy()))
    return np.asarray(predictions)


def _four_parameter_logistic(x, upper, lower, midpoint, slope):
    """Evaluate the bounded four-parameter PE curve."""
    midpoint = midpoint if midpoint != 0 else 1e-8
    return lower + (upper - lower) / (1.0 + (x / midpoint) ** slope)


def _fit_lower_asymptote(positions, predictions):
    """Fit the established PE 4PL and return its lower asymptote."""
    positions = np.asarray(positions, dtype=float)
    predictions = np.asarray(predictions, dtype=float)
    normalized = (positions - positions.min()) / (positions.max() - positions.min())
    minimum = float(predictions.min())
    maximum = float(predictions.max())
    parameters, _ = curve_fit(
        _four_parameter_logistic,
        normalized,
        predictions,
        p0=[maximum, minimum, 0.5, 1.0],
        bounds=(
            [minimum - abs(minimum), minimum - abs(minimum), 1e-6, 0.01],
            [maximum + abs(maximum), maximum + abs(maximum), 1.0, 20.0],
        ),
        maxfev=20_000,
    )
    return float(min(parameters[0], parameters[1]))


def _pe_metrics(device):
    """Evaluate PE DMS curve-shape agreement and gene-specific lower asymptotes."""
    metadata = pd.read_csv(DMS_PE_DIR / "fitness.csv")
    with open(DMS_PE_DIR / "processed_sequences.pkl", "rb") as handle:
        sequences = pickle.load(handle)
    rows = []
    config = TrainerConfig()
    config.normalize = True

    for run in RUN_ORDER:
        checkpoint = CHECKPOINTS[run]
        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)
        model = load_ptc_model(checkpoint, config, device)
        predictions = _predict(model, sequences, metadata, device)
        predicted = metadata.copy()
        predicted["prediction"] = predictions
        dms_curve_spearman = []
        lower_asymptotes = {}

        for gene, adjustment in PE_GENE_ADJUSTMENT.items():
            gene_data = predicted.loc[predicted["gene"].eq(gene)].copy()
            observed_curve = gene_data.groupby("PTC_pos_rev", as_index=False).agg(
                observed=("NMDeff_Norm", "median"),
                prediction=("prediction", "median"),
            )
            observed_curve["relative_position"] = (
                observed_curve["PTC_pos_rev"] * 3 + adjustment - 1
            )
            observed_curve = observed_curve.loc[
                observed_curve["relative_position"].between(-200, -1)
            ]
            observed_curve["position_bin"] = pd.cut(
                observed_curve["relative_position"],
                bins=np.arange(-200, 10, 10),
                include_lowest=True,
            )
            binned = observed_curve.groupby("position_bin", observed=True).agg(
                observed=("observed", "median"),
                prediction=("prediction", "median"),
            )
            dms_curve_spearman.append(
                binned["observed"].corr(binned["prediction"], method="spearman")
            )
            lower_asymptotes[gene] = _fit_lower_asymptote(
                observed_curve["relative_position"], observed_curve["prediction"]
            )

        rows.append(
            {
                "run": run,
                "pe_dms_curve_spearman": float(np.mean(dms_curve_spearman)),
                "brca1_lower_asymptote": lower_asymptotes["BRCA1"],
                "atp7a_lower_asymptote": lower_asymptotes["ATP7A"],
            }
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return pd.DataFrame(rows)


def _final_source_metrics(device):
    """Evaluate the final checkpoint and its agreement with NMDetective-AI-original."""
    config = TrainerConfig()
    config.normalize = True
    final_model = load_ptc_model(FINAL_CHECKPOINT, config, device)
    original_model = load_ptc_model(MODELS_DIR / "NMDetectiveAI.pt", config, device)
    rows = []

    datasets = {
        "combined": "combined_train_soma_germline_phase3_profile_aware_no_tpm_chr1_chr17",
        "GTEx": "GTEx_cv_phase3_profile_aware_no_tpm_chr1_chr17",
    }
    combined_sequences, combined = load_data(PROCESSED_DATA_DIR / "PTC" / datasets["combined"])
    holdout = combined["chr"].isin(["chr1", "chr17"]).to_numpy()
    combined = combined.loc[holdout].reset_index(drop=True)
    combined_sequences = [sequence for sequence, keep in zip(combined_sequences, holdout) if keep]

    frames = [("combined", combined_sequences, combined)]
    gtex_sequences, gtex = load_data(PROCESSED_DATA_DIR / "PTC" / datasets["GTEx"])
    frames.append(("GTEx", gtex_sequences, gtex))

    for dataset, sequences, metadata in frames:
        final_predictions, _ = predict_on_dataset(
            final_model, sequences, metadata, "NMDeff_Norm", device
        )
        original_predictions, _ = predict_on_dataset(
            original_model, sequences, metadata, "NMDeff_Norm", device
        )
        scored = metadata.copy()
        scored["prediction"] = final_predictions
        scored["original_prediction"] = original_predictions
        source_frames = (
            [("GTEx", scored)]
            if dataset == "GTEx"
            else [
                ("somatic holdout", scored.loc[scored["source"].eq("somatic")]),
                ("germline holdout", scored.loc[scored["source"].eq("germline")]),
            ]
        )
        for source, source_data in source_frames:
            metrics = calculate_metrics(
                source_data["NMDeff_Norm"].to_numpy(),
                source_data["prediction"].to_numpy(),
            )
            agreement = source_data[["prediction", "original_prediction"]].corr(
                method="spearman"
            ).iloc[0, 1]
            rows.append(
                {
                    "run": "phase3_profile_aware_no_tpm",
                    "source": source,
                    "correlation": metrics["correlation"],
                    "r_squared": metrics["r_squared"],
                    "mse": metrics["mse"],
                    "spearman_vs_reference_model": agreement,
                }
            )
    return pd.DataFrame(rows)


def _plot_trajectory(axis, data, metric, title, ylabel, show_legend=False):
    """Plot one source-stratified model trajectory and highlight the final model."""
    for source in SOURCE_ORDER:
        source_data = data.loc[data["source"].eq(source)].set_index("run").reindex(RUN_ORDER)
        axis.plot(
            range(len(RUN_ORDER)),
            source_data[metric],
            marker="o",
            linewidth=1.8,
            color=SOURCE_COLORS[source],
            label=source,
        )
        axis.scatter(
            len(RUN_ORDER) - 1,
            source_data[metric].iloc[-1],
            marker="*",
            s=190,
            color=SOURCE_COLORS[source],
            edgecolor="black",
            linewidth=0.7,
            zorder=10,
        )
    axis.set_title(title)
    axis.set_ylabel(ylabel)
    if show_legend:
        axis.legend(title="Evaluation set", fontsize=8, title_fontsize=9)


def _plot_pe_metric(axis, pe_metrics, column, title, ylabel):
    """Plot one PE agreement trajectory with the final model marked by a star."""
    ordered = pe_metrics.set_index("run").reindex(RUN_ORDER)
    axis.plot(range(len(RUN_ORDER)), ordered[column], color="#3f6b8a", marker="o", linewidth=1.8)
    axis.scatter(
        len(RUN_ORDER) - 1,
        ordered[column].iloc[-1],
        marker="*",
        s=210,
        color="#f2b134",
        edgecolor="black",
        linewidth=0.8,
        zorder=10,
    )
    axis.set_title(title)
    axis.set_ylabel(ylabel)


def _plot_lower_asymptotes(axis, pe_metrics, tcga_last_exon_mean):
    """Plot BRCA1 and ATP7A PE lower asymptotes with a TCGA last-exon reference."""
    ordered = pe_metrics.set_index("run").reindex(RUN_ORDER)
    gene_colors = {"BRCA1": "#c65d4b", "ATP7A": "#3f6b8a"}
    for gene, color in gene_colors.items():
        column = f"{gene.lower()}_lower_asymptote"
        axis.plot(
            range(len(RUN_ORDER)),
            ordered[column],
            color=color,
            marker="o",
            linewidth=1.8,
            label=gene,
        )
        axis.scatter(
            len(RUN_ORDER) - 1,
            ordered[column].iloc[-1],
            marker="*",
            s=190,
            color=color,
            edgecolor="black",
            linewidth=0.7,
            zorder=10,
        )
    axis.axhline(
        tcga_last_exon_mean,
        color="0.45",
        linewidth=1.8,
        linestyle="--",
        label="TCGA last-exon mean",
    )
    axis.set_title("Penultimate-exon lower asymptote")
    axis.set_ylabel("Predicted NMD efficiency")
    axis.legend(frameon=True, fontsize=8, loc="best")


def main():
    """Generate the retained six-panel review figure."""
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    existing = pd.read_csv(TRAJECTORY_METRICS)
    existing["source"] = existing["source"].replace(
        {"somatic_holdout": "somatic holdout", "germline_holdout": "germline holdout"}
    )
    existing = existing.loc[existing["run"].isin(RUN_ORDER[:-1])]
    source_metrics = pd.concat([existing, _final_source_metrics(device)], ignore_index=True)
    pe_metrics = _pe_metrics(device)
    final_tcga = pd.read_csv(
        PROCESSED_DATA_DIR / "PTC" / "somatic_TCGA_cv_phase3_profile_aware_no_tpm_chr1_chr17.csv"
    )
    tcga_last_exon_mean = final_tcga.loc[final_tcga["Last_Exon"].eq(1), "NMDeff_Norm"].mean()

    sns.set_theme(style="whitegrid", context="talk")
    figure, axes = plt.subplots(3, 2, figsize=(15, 15), sharex=True)
    panels = [
        ("correlation", "Pearson r (higher is better)", "Pearson r"),
        ("r_squared", r"$R^2$ (higher is better)", r"$R^2$"),
        ("mse", "Mean squared error (lower is better)", "MSE"),
        (
            "spearman_vs_reference_model",
            "Agreement with NMDetective-AI-original",
            r"Spearman $\rho$",
        ),
    ]
    for index, (metric, title, ylabel) in enumerate(panels):
        _plot_trajectory(
            axes.flat[index],
            source_metrics,
            metric,
            title,
            ylabel,
            show_legend=index == 0,
        )
    _plot_pe_metric(
        axes[2, 0],
        pe_metrics,
        "pe_dms_curve_spearman",
        "Penultimate-exon DMS curve-shape agreement\n(higher is better)",
        r"Mean binned Spearman $\rho$",
    )
    _plot_lower_asymptotes(axes[2, 1], pe_metrics, tcga_last_exon_mean)

    for axis in axes.flat:
        axis.set_xticks(range(len(RUN_ORDER)))
    for axis in axes[:-1].flat:
        axis.tick_params(axis="x", labelbottom=False)
    for axis in axes[-1]:
        axis.set_xticklabels(
            [RUN_LABELS[run] for run in RUN_ORDER],
            rotation=90,
            ha="center",
            fontsize=12,
        )
        axis.set_xlabel("")
    figure.tight_layout()
    figure.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
