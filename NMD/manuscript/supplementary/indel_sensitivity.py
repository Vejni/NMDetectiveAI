#!/usr/bin/env python
"""Generate FigS4b: NMDetective-AI performance across indel classes."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch

from NMD.config import GENCODE_VERSION, MODELS_DIR, PROCESSED_DATA_DIR
from NMD.data.transcripts import create_six_track_encoding, seq_to_oh
from NMD.manuscript.output import get_paths
from NMD.modeling.TrainerConfig import TrainerConfig
from NMD.modeling.evaluation import load_ptc_model, predict_on_dataset
from NMD.modeling.features import load_data


SCRIPT_NAME = "indel_sensitivity"
FINAL_DATASET = "somatic_TCGA_cv_phase3_profile_aware_no_tpm_chr1_chr17"
FINAL_MODEL_PATH = MODELS_DIR / "NMDetectiveAI.pt"
LABEL_COL = "NMDeff_Norm"
FIGURE_SIZE = (10, 6)
DPI = 300


def variant_class(ref, alt):
    """Classify a variant using the project's Ref/Alt representation."""
    if ref == "-":
        return "FS insertions"
    if alt == "-":
        return "FS deletions"
    if len(ref) == 1 and len(alt) == 1:
        return "SNV"
    return "other"


def indel_frame_class(ref, alt):
    """Group one- and two-base indels by their equivalent shifted frame."""
    if ref == "-" and len(alt) in (1, 2):
        return "+1 / -2" if len(alt) == 1 else "-1 / +2"
    if alt == "-" and len(ref) in (1, 2):
        return "-1 / +2" if len(ref) == 1 else "+1 / -2"
    return np.nan


def heldout_final_data():
    """Load the final model's chromosome 1/17 holdout and sequences."""
    sequences, metadata = load_data(PROCESSED_DATA_DIR / "PTC" / FINAL_DATASET)
    heldout = metadata["chr"].isin(["chr1", "chr17"]).to_numpy()
    return [sequence for sequence, keep in zip(sequences, heldout) if keep], metadata.loc[heldout].reset_index(drop=True)


def final_model():
    """Load NMDetective-AI_fin on the available accelerator."""
    config = TrainerConfig()
    config.normalize = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return load_ptc_model(FINAL_MODEL_PATH, config, device), device


def indel_stratified_metrics(model, sequences, metadata, device):
    """Calculate held-out somatic correlations for indel-defined subsets."""
    predictions, _ = predict_on_dataset(model, sequences, metadata, LABEL_COL, device)
    data = metadata.copy()
    data["prediction"] = predictions
    data["variant_class"] = [variant_class(ref, alt) for ref, alt in zip(data["Ref"], data["Alt"])]
    data["indel_frame_class"] = [indel_frame_class(ref, alt) for ref, alt in zip(data["Ref"], data["Alt"])]
    subsets = {"overall": data, "SNV": data.loc[data["variant_class"].eq("SNV")], "FS insertions": data.loc[data["variant_class"].eq("FS insertions")], "FS deletions": data.loc[data["variant_class"].eq("FS deletions")]}
    metrics = pd.DataFrame({"subset": name, "n": len(frame), "spearman": frame[[LABEL_COL, "prediction"]].corr(method="spearman").iloc[0, 1]} for name, frame in subsets.items())
    frame_metrics = pd.DataFrame({"subset": name, "n": len(frame := data.loc[data["indel_frame_class"].eq(name)]), "spearman": frame[[LABEL_COL, "prediction"]].corr(method="spearman").iloc[0, 1]} for name in ["+1 / -2", "-1 / +2"])
    return metrics, frame_metrics


def _coding_sequence(six_track, cds_length):
    bases = np.array(["A", "C", "G", "T"])
    return "".join(bases[six_track[:, :4].argmax(axis=1)[:cds_length]])


def _make_in_frame_indel(wild_type, position, insertion):
    if insertion:
        inserted = np.concatenate([seq_to_oh("GCC"), np.array([[1, 0], [0, 0], [0, 0]], dtype=int)], axis=1)
        return np.concatenate([wild_type[:position], inserted, wild_type[position:]], axis=0)
    return np.concatenate([wild_type[:position], wild_type[position + 3:]], axis=0)


def artificial_indel_predictions(model, metadata, device):
    """Predict matched artificial in-frame indels with NMDetective-AI_fin."""
    candidates = []
    for _, row in metadata.drop_duplicates("transcript_id").iterrows():
        try:
            wild_type = create_six_track_encoding(row["transcript_id"], gencode_version=GENCODE_VERSION)
        except Exception:
            continue
        cds_length = int(row["normal_stop_codon_CDS_pos"])
        position = ((cds_length // 2) // 3) * 3
        if cds_length <= 60 or position + 3 >= len(wild_type):
            continue
        constructs = [("wild type", wild_type, 0), ("3-bp insertion", _make_in_frame_indel(wild_type, position, True), 3), ("3-bp deletion", _make_in_frame_indel(wild_type, position, False), -3)]
        rows = []
        for label, sequence, length_change in constructs:
            coding = _coding_sequence(sequence, cds_length + length_change)
            if any(coding[index:index + 3] in {"TAA", "TAG", "TGA"} for index in range(0, max(0, len(coding) - 3), 3)):
                rows = []
                break
            rows.append({"transcript_id": row["transcript_id"], "construct": label, "sequence": sequence})
        candidates.extend(rows)
        if len(candidates) >= 90:
            break
    if not candidates:
        raise RuntimeError("No suitable artificial indel constructs could be generated")
    predictions, _ = predict_on_dataset(model, [candidate["sequence"] for candidate in candidates], pd.DataFrame({"label": np.zeros(len(candidates))}), "label", device)
    artificial = pd.DataFrame([{key: value for key, value in candidate.items() if key != "sequence"} for candidate in candidates])
    artificial["prediction"] = predictions
    return artificial


def process_data():
    """Calculate indel-stratified performance and artificial-indel predictions."""
    sequences, metadata = heldout_final_data()
    model, device = final_model()
    metrics, frame_metrics = indel_stratified_metrics(model, sequences, metadata, device)
    return metrics, frame_metrics, artificial_indel_predictions(model, metadata, device)


def save_source_data(metrics, frame_metrics, artificial, source_path):
    """Save the source data used in the three FigS4b plot regions."""
    with pd.ExcelWriter(source_path, engine="openpyxl") as writer:
        metrics.to_excel(writer, sheet_name="indel_class_metrics", index=False)
        frame_metrics.to_excel(writer, sheet_name="frame_metrics", index=False)
        artificial.to_excel(writer, sheet_name="artificial_indels", index=False)


def load_source_data(source_path):
    """Load FigS4b source data."""
    sheets = pd.read_excel(source_path, sheet_name=None)
    return sheets["indel_class_metrics"], sheets["frame_metrics"], sheets["artificial_indels"]


def plot_on_axes(metrics, frame_metrics, artificial, axes, panel_labels=None):
    """Plot indel sensitivity results on three existing axes."""
    sns.set_theme(style="whitegrid", context="notebook")
    titles = ["Held-out somatic PTCs", "Frameshift reading frame", "Artificial in-frame indels"]
    if panel_labels is not None:
        titles = [f"{label}  {title}" for label, title in zip(panel_labels, titles)]
    sns.barplot(data=metrics, x="subset", y="spearman", color="#2f7f73", ax=axes[0])
    axes[0].set_title(titles[0], loc="left", fontweight="bold")
    axes[0].set_ylabel(r"Spearman $\rho$")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=25)
    sns.barplot(data=frame_metrics, x="subset", y="spearman", color="#6273a8", ax=axes[1])
    axes[1].set_title(titles[1], loc="left", fontweight="bold")
    axes[1].set_ylabel(r"Spearman $\rho$")
    axes[1].set_xlabel("")
    axes[1].set_ylim(0, 0.85)
    for patch, row in zip(axes[1].patches, frame_metrics.itertuples(index=False)):
        axes[1].annotate(f"$\\rho$={row.spearman:.3f}\nn={row.n}", (patch.get_x() + patch.get_width() / 2, patch.get_height()), ha="center", va="bottom", fontsize=8, xytext=(0, 4), textcoords="offset points")
    sns.boxplot(data=artificial, x="construct", y="prediction", color="#d06b3c", ax=axes[2])
    sns.stripplot(data=artificial, x="construct", y="prediction", color="#202a44", size=3, ax=axes[2])
    axes[2].set_title(titles[2], loc="left", fontweight="bold")
    axes[2].set_ylabel("NMDetective-AI prediction")
    axes[2].set_xlabel("")
    axes[2].tick_params(axis="x", rotation=25)


def plot_from_table(metrics, frame_metrics, artificial):
    """Plot performance by indel class, frameshift phase, and artificial indels."""
    figure, axes = plt.subplots(1, 3, figsize=FIGURE_SIZE)
    plot_on_axes(metrics, frame_metrics, artificial, axes)
    figure.tight_layout()
    return figure


def main(figure_label=None, figure_number=None, regenerate=False):
    """Generate FigS4b through the manuscript figure API."""
    paths = get_paths(SCRIPT_NAME, figure_label, figure_number, ".xlsx")
    metrics, frame_metrics, artificial = load_source_data(paths.source_data) if paths.is_manuscript_mode and paths.source_data.exists() and not regenerate else process_data()
    if paths.is_manuscript_mode and (regenerate or not paths.source_data.exists()):
        save_source_data(metrics, frame_metrics, artificial, paths.source_data)
    figure = plot_from_table(metrics, frame_metrics, artificial)
    figure.savefig(paths.figure_png, dpi=DPI)
    figure.savefig(paths.figure_pdf)
    plt.close(figure)


if __name__ == "__main__":
    main()