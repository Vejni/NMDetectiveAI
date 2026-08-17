#!/usr/bin/env python
"""Plot NMDetective-AI_fin performance across indel classes and artificial indels."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch

from NMD.config import GENCODE_VERSION, MODELS_DIR, PROCESSED_DATA_DIR, PROJ_ROOT
from NMD.data.transcripts import create_six_track_encoding, seq_to_oh
from NMD.modeling.TrainerConfig import TrainerConfig
from NMD.modeling.evaluation import load_ptc_model, predict_on_dataset
from NMD.modeling.features import load_data


OUTPUT_PATH = PROJ_ROOT / "manuscript/figures/review_figs/indel_sensitivity.png"
FINAL_DATASET = "somatic_TCGA_cv_phase3_profile_aware_no_tpm_chr1_chr17"
FINAL_MODEL_PATH = MODELS_DIR / "NMDetectiveAI_fin.pt"
LABEL_COL = "NMDeff_Norm"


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
    if ref == "-" and alt != "-":
        length = len(alt)
        if length == 1:
            return "+1 / -2"
        if length == 2:
            return "-1 / +2"
    if alt == "-" and ref != "-":
        length = len(ref)
        if length == 1:
            return "-1 / +2"
        if length == 2:
            return "+1 / -2"
    return np.nan


def heldout_final_data():
    """Load the final model's chromosome 1/17 holdout with its sequences."""
    sequences, metadata = load_data(PROCESSED_DATA_DIR / "PTC" / FINAL_DATASET)
    heldout = metadata["chr"].isin(["chr1", "chr17"]).to_numpy()
    metadata = metadata.loc[heldout].reset_index(drop=True)
    sequences = [sequence for sequence, keep in zip(sequences, heldout) if keep]
    return sequences, metadata


def final_model():
    """Load NMDetective-AI_fin on the available accelerator."""
    config = TrainerConfig()
    config.normalize = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return load_ptc_model(FINAL_MODEL_PATH, config, device), device


def indel_stratified_metrics(model, sequences, metadata, device):
    """Calculate final-model Spearman correlations on held-out somatic PTCs."""
    predictions, _ = predict_on_dataset(model, sequences, metadata, LABEL_COL, device)
    data = metadata.copy()
    data["prediction"] = predictions
    data["variant_class"] = [
        variant_class(ref, alt) for ref, alt in zip(data["Ref"], data["Alt"])
    ]
    data["indel_frame_class"] = [
        indel_frame_class(ref, alt) for ref, alt in zip(data["Ref"], data["Alt"])
    ]
    subsets = {
        "overall": data,
        "SNV": data.loc[data["variant_class"].eq("SNV")],
        "FS insertions": data.loc[data["variant_class"].eq("FS insertions")],
        "FS deletions": data.loc[data["variant_class"].eq("FS deletions")],
    }
    broad_metrics = pd.DataFrame(
        {
            "subset": subset,
            "spearman": frame[[LABEL_COL, "prediction"]].corr(method="spearman").iloc[0, 1],
        }
        for subset, frame in subsets.items()
    )
    frame_order = ["+1 / -2", "-1 / +2"]
    frame_metrics = pd.DataFrame(
        {
            "subset": subset,
            "n": len(frame := data.loc[data["indel_frame_class"].eq(subset)]),
            "spearman": frame[[LABEL_COL, "prediction"]].corr(method="spearman").iloc[0, 1],
        }
        for subset in frame_order
    )
    return broad_metrics, frame_metrics


def coding_sequence(six_track, utr5_length, cds_length):
    """Decode the coding portion of a six-track sequence."""
    bases = np.array(["A", "C", "G", "T"])
    sequence = six_track[:, :4].argmax(axis=1)
    return "".join(bases[sequence[utr5_length : utr5_length + cds_length]])


def make_in_frame_indel(wild_type, position, insertion):
    """Insert or delete one codon while preserving six-track frame context."""
    if insertion:
        inserted = np.concatenate(
            [seq_to_oh("GCC"), np.array([[1, 0], [0, 0], [0, 0]], dtype=int)], axis=1
        )
        return np.concatenate([wild_type[:position], inserted, wild_type[position:]], axis=0)
    return np.concatenate([wild_type[:position], wild_type[position + 3 :]], axis=0)


def artificial_indel_predictions(model, metadata, device):
    """Predict matched artificial in-frame indels with NMDetective-AI_fin."""
    candidates = []
    for _, row in metadata.drop_duplicates("transcript_id").iterrows():
        try:
            wild_type = create_six_track_encoding(row["transcript_id"], gencode_version=GENCODE_VERSION)
        except Exception:
            continue
        utr5_length = 0
        cds_length = int(row["normal_stop_codon_CDS_pos"])
        position = utr5_length + ((cds_length // 2) // 3) * 3
        if cds_length <= 60 or position + 3 >= len(wild_type):
            continue
        constructs = [
            ("wild type", wild_type, 0),
            ("3-bp insertion", make_in_frame_indel(wild_type, position, True), 3),
            ("3-bp deletion", make_in_frame_indel(wild_type, position, False), -3),
        ]
        rows = []
        for label, sequence, length_change in constructs:
            coding = coding_sequence(sequence, utr5_length, cds_length + length_change)
            premature_codons = range(0, max(0, len(coding) - 3), 3)
            if any(coding[index : index + 3] in {"TAA", "TAG", "TGA"} for index in premature_codons):
                rows = []
                break
            rows.append({"transcript_id": row["transcript_id"], "construct": label, "sequence": sequence})
        candidates.extend(rows)
        if len(candidates) >= 90:
            break
    if not candidates:
        raise RuntimeError("No suitable artificial indel constructs could be generated")
    dummy = pd.DataFrame({"label": np.zeros(len(candidates))})
    predictions, _ = predict_on_dataset(
        model,
        [candidate["sequence"] for candidate in candidates],
        dummy,
        "label",
        device,
    )
    result = pd.DataFrame(
        [{key: value for key, value in candidate.items() if key != "sequence"} for candidate in candidates]
    )
    result["prediction"] = predictions
    return result


def main():
    """Generate the retained final-model indel-sensitivity figure."""
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    sequences, metadata = heldout_final_data()
    model, device = final_model()
    metrics, frame_metrics = indel_stratified_metrics(model, sequences, metadata, device)
    artificial = artificial_indel_predictions(model, metadata, device)

    sns.set_theme(style="whitegrid", context="talk")
    figure, axes = plt.subplots(1, 3, figsize=(21, 6))
    sns.barplot(data=metrics, x="subset", y="spearman", color="#2f7f73", ax=axes[0])
    axes[0].set_title("Held-out somatic PTCs")
    axes[0].set_ylabel(r"Spearman $\rho$")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=20)
    sns.barplot(data=frame_metrics, x="subset", y="spearman", color="#6273a8", ax=axes[1])
    axes[1].set_title("Frameshift reading frame")
    axes[1].set_ylabel(r"Spearman $\rho$")
    axes[1].set_xlabel("")
    axes[1].set_ylim(0, 0.85)
    for patch, row in zip(axes[1].patches, frame_metrics.itertuples(index=False)):
        axes[1].annotate(
            f"$\\rho$={row.spearman:.3f}\nn={row.n}",
            (patch.get_x() + patch.get_width() / 2, patch.get_height()),
            ha="center",
            va="bottom",
            fontsize=11,
            xytext=(0, 4),
            textcoords="offset points",
        )
    sns.boxplot(data=artificial, x="construct", y="prediction", color="#d06b3c", ax=axes[2])
    sns.stripplot(data=artificial, x="construct", y="prediction", color="#202a44", size=4, ax=axes[2])
    axes[2].set_title("Artificial in-frame indels")
    axes[2].set_ylabel("NMDetective-AI_fin prediction")
    axes[2].set_xlabel("")
    axes[2].tick_params(axis="x", rotation=15)
    figure.tight_layout()
    figure.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
