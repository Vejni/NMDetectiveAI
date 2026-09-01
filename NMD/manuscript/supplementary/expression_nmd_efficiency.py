#!/usr/bin/env python
"""Generate FigS3c: NMD efficiency and predictions by transcript expression."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch

from NMD.config import DEFAULT_MODEL_PATH, INTERIM_DATA_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR, VAL_CHRS
from NMD.manuscript.output import get_paths
from NMD.modeling.TrainerConfig import TrainerConfig
from NMD.modeling.evaluation import load_ptc_model, predict_on_dataset
from NMD.modeling.features import load_data


SCRIPT_NAME = "expression_nmd_efficiency"
DATASETS = {"somatic": "somatic_TCGA", "germline": "germline_TCGA", "GTEx": "GTEx"}
EXPRESSION_BINS = [-np.inf, 5, 10, 25, 50, np.inf]
EXPRESSION_LABELS = ["1-5", "5-10", "10-25", "25-50", ">=50"]
PREDICTION_COLUMN = "prediction"
KEYS = ["chr", "start_pos", "Ref", "Alt", "transcript_id"]
QUANTITY_LABELS = {"NMDeff": "Raw ASE NMD efficiency", "NMDeff_Norm": "Processed ASE NMD efficiency", PREDICTION_COLUMN: "NMDetective-AI prediction"}
FIGURE_SIZE = (16, 6)
DPI = 300


def _load_expression(source, dataset_name):
    expression = pd.read_csv(RAW_DATA_DIR / "PTC" / f"{dataset_name}.txt", sep="\t", usecols=[*KEYS, "median_TPM_exp_transcript"], low_memory=False)
    expression = expression.groupby(KEYS, as_index=False)["median_TPM_exp_transcript"].median()
    expression["source"] = source
    return expression


def _load_evaluation_data():
    frames = []
    for source, dataset_name in DATASETS.items():
        sequences, _ = load_data(PROCESSED_DATA_DIR / "PTC" / dataset_name)
        metadata = pd.read_csv(INTERIM_DATA_DIR / "PTC" / f"{dataset_name}.csv")
        evaluation_mask = metadata["chr"].isin(VAL_CHRS).to_numpy() if source == "somatic" else np.ones(len(metadata), dtype=bool)
        frames.append((source, [sequence for sequence, keep in zip(sequences, evaluation_mask) if keep], metadata.loc[evaluation_mask].reset_index(drop=True)))
    return frames


def process_data():
    """Predict held-out cohorts and add median transcript-expression bins."""
    config = TrainerConfig()
    config.normalize = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_ptc_model(DEFAULT_MODEL_PATH, config, device)
    frames = []
    for source, sequences, metadata in _load_evaluation_data():
        predictions, _ = predict_on_dataset(model, sequences, metadata, "NMDeff_Norm", device)
        data = metadata.copy()
        data[PREDICTION_COLUMN] = predictions
        data["source"] = source
        frames.append(data)
    data = pd.concat(frames, ignore_index=True)
    expression = pd.concat([_load_expression(source, dataset_name) for source, dataset_name in DATASETS.items()], ignore_index=True)
    data = data.merge(expression, on=[*KEYS, "source"], how="left", validate="many_to_one")
    if data["median_TPM_exp_transcript"].isna().any():
        raise ValueError("Some evaluated rows could not be annotated with expression.")
    data["expression_bin"] = pd.cut(data["median_TPM_exp_transcript"], bins=EXPRESSION_BINS, labels=EXPRESSION_LABELS, right=False)
    return data


def save_source_data(data, source_path):
    """Save plotted processed efficiencies, predictions, and expression values."""
    data[["source", "expression_bin", "median_TPM_exp_transcript", "NMDeff", "NMDeff_Norm", PREDICTION_COLUMN]].to_csv(source_path, index=False)


def load_source_data(source_path):
    """Load FigS3c source data."""
    data = pd.read_csv(source_path)
    data["expression_bin"] = pd.Categorical(data["expression_bin"], categories=EXPRESSION_LABELS, ordered=True)
    return data


def plot_from_table(data, container=None, panel_label=None, panel_labels=None):
    """Plot raw and processed observations alongside final-model predictions."""
    long_data = data.melt(id_vars=["source", "expression_bin"], value_vars=list(QUANTITY_LABELS), var_name="quantity", value_name="value")
    long_data["quantity"] = long_data["quantity"].replace(QUANTITY_LABELS)
    sns.set_theme(style="whitegrid", context="notebook")
    owns_figure = container is None
    figure = plt.figure(figsize=FIGURE_SIZE) if owns_figure else container
    axes = figure.subplots(1, 3, sharey=True)
    legend_handles = None
    for index, (axis, source) in enumerate(zip(axes, DATASETS)):
        sns.boxplot(data=long_data.loc[long_data["source"].eq(source)], x="expression_bin", y="value", hue="quantity", hue_order=list(QUANTITY_LABELS.values()), order=EXPRESSION_LABELS, showfliers=False, ax=axis)
        title = f"{source}: expression dependence"
        if panel_labels is not None:
            title = f"{panel_labels[index]}  {title}"
        elif panel_label is not None and source == next(iter(DATASETS)):
            title = f"{panel_label}  {title}"
        axis.set_title(title, loc="left", fontweight="bold")
        axis.set_xlabel("Median transcript TPM")
        axis.set_ylabel("Normalized NMD efficiency" if axis is axes[0] else "")
        axis.tick_params(axis="x", rotation=30)
        legend_handles, _ = axis.get_legend_handles_labels()
        axis.legend_.remove()
    figure.legend(legend_handles, list(QUANTITY_LABELS.values()), title="Quantity", loc="lower center", bbox_to_anchor=(0.5, -0.04), ncol=3, fontsize=12, title_fontsize=13)
    if owns_figure:
        figure.tight_layout(rect=(0, 0, 1, 0.88))
    else:
        figure.subplots_adjust(left=0.07, right=0.98, bottom=0.38, top=0.9, wspace=0.18)
    return figure


def main(figure_label=None, figure_number=None, regenerate=False):
    """Generate FigS3c through the manuscript figure API."""
    paths = get_paths(SCRIPT_NAME, figure_label, figure_number, ".csv")
    data = load_source_data(paths.source_data) if paths.is_manuscript_mode and paths.source_data.exists() and not regenerate else process_data()
    if paths.is_manuscript_mode and (regenerate or not paths.source_data.exists()):
        save_source_data(data, paths.source_data)
    figure = plot_from_table(data)
    figure.savefig(paths.figure_png, dpi=DPI)
    figure.savefig(paths.figure_pdf)
    plt.close(figure)


if __name__ == "__main__":
    main()