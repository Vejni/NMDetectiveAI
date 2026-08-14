#!/usr/bin/env python
"""Plot ASE NMD efficiency and final-model predictions by transcript expression."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch

from NMD.config import (
    DEFAULT_MODEL_PATH,
    INTERIM_DATA_DIR,
    PROCESSED_DATA_DIR,
    PROJ_ROOT,
    RAW_DATA_DIR,
    VAL_CHRS,
)
from NMD.modeling.TrainerConfig import TrainerConfig
from NMD.modeling.evaluation import load_ptc_model, predict_on_dataset
from NMD.modeling.features import load_data


OUTPUT_PATH = PROJ_ROOT / "manuscript/figures/review_figs/expression_nmd_efficiency.png"
DATASETS = {
    "somatic": "somatic_TCGA",
    "germline": "germline_TCGA",
    "GTEx": "GTEx",
}
EXPRESSION_BINS = [-np.inf, 10, 25, 50, np.inf]
EXPRESSION_LABELS = ["<10", "10-25", "25-50", ">=50"]
PREDICTION_COLUMN = "prediction"
KEYS = ["chr", "start_pos", "Ref", "Alt", "transcript_id"]
QUANTITY_LABELS = {
    "NMDeff": "Raw ASE NMD efficiency",
    "NMDeff_Norm": "Processed ASE NMD efficiency",
    PREDICTION_COLUMN: "NMDetective-AI_fin prediction",
}


def _load_expression(source, dataset_name):
    """Load median transcript TPM values for a cohort's variant-transcript rows."""
    expression = pd.read_csv(
        RAW_DATA_DIR / "PTC" / f"{dataset_name}.txt",
        sep="\t",
        usecols=[*KEYS, "median_TPM_exp_transcript"],
        low_memory=False,
    )
    expression = expression.groupby(KEYS, as_index=False)["median_TPM_exp_transcript"].median()
    expression["source"] = source
    return expression


def _load_evaluation_data():
    """Load final-model evaluation metadata and the aligned sequence encodings."""
    frames = []
    for source, dataset_name in DATASETS.items():
        sequences, _ = load_data(PROCESSED_DATA_DIR / "PTC" / dataset_name)
        metadata = pd.read_csv(INTERIM_DATA_DIR / "PTC" / f"{dataset_name}.csv")
        evaluation_mask = (
            metadata["chr"].isin(VAL_CHRS).to_numpy()
            if source == "somatic"
            else np.ones(len(metadata), dtype=bool)
        )
        frames.append(
            (
                source,
                [sequence for sequence, keep in zip(sequences, evaluation_mask) if keep],
                metadata.loc[evaluation_mask].reset_index(drop=True),
            )
        )
    return frames


def _predict_final_model(evaluation_data):
    """Predict the final checkpoint for each held-out cohort."""
    config = TrainerConfig()
    config.normalize = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_ptc_model(DEFAULT_MODEL_PATH, config, device)
    frames = []
    for source, sequences, metadata in evaluation_data:
        predictions, _ = predict_on_dataset(
            model, sequences, metadata, "NMDeff_Norm", device
        )
        predicted = metadata.copy()
        predicted[PREDICTION_COLUMN] = predictions
        predicted["source"] = source
        frames.append(predicted)
    return pd.concat(frames, ignore_index=True)


def _add_expression_bins(data):
    """Annotate evaluation rows with transcript TPM bins."""
    expression = pd.concat(
        [_load_expression(source, dataset_name) for source, dataset_name in DATASETS.items()],
        ignore_index=True,
    )
    annotated = data.merge(
        expression, on=[*KEYS, "source"], how="left", validate="many_to_one"
    )
    if annotated["median_TPM_exp_transcript"].isna().any():
        raise ValueError("Some evaluated rows could not be annotated with expression.")
    annotated["expression_bin"] = pd.cut(
        annotated["median_TPM_exp_transcript"],
        bins=EXPRESSION_BINS,
        labels=EXPRESSION_LABELS,
        right=False,
    )
    return annotated


def main():
    """Generate the final expression-stratified NMD-efficiency review figure."""
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    data = _add_expression_bins(_predict_final_model(_load_evaluation_data()))
    long_data = data.melt(
        id_vars=["source", "expression_bin"],
        value_vars=list(QUANTITY_LABELS),
        var_name="quantity",
        value_name="value",
    )
    long_data["quantity"] = long_data["quantity"].replace(QUANTITY_LABELS)

    sns.set_theme(style="whitegrid", context="notebook")
    figure, axes = plt.subplots(1, 3, figsize=(19, 6), sharey=True)
    legend_handles = None
    for axis, source in zip(axes, DATASETS):
        sns.boxplot(
            data=long_data.loc[long_data["source"].eq(source)],
            x="expression_bin",
            y="value",
            hue="quantity",
            hue_order=list(QUANTITY_LABELS.values()),
            order=EXPRESSION_LABELS,
            showfliers=False,
            ax=axis,
        )
        axis.set_title(source)
        axis.set_xlabel("Median transcript TPM")
        axis.set_ylabel("NMD efficiency / prediction" if axis is axes[0] else "")
        axis.tick_params(axis="x", rotation=30)
        legend_handles, _ = axis.get_legend_handles_labels()
        axis.legend_.remove()
    figure.legend(
        legend_handles,
        list(QUANTITY_LABELS.values()),
        title="Quantity",
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        fontsize=12,
        title_fontsize=13,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.88))
    figure.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()