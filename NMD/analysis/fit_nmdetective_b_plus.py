#!/usr/bin/env python
"""Fit and evaluate NMDetective-B+ on genomic and DMS observations."""

import json
import pickle
from typing import Dict

import numpy as np
import pandas as pd
import torch
from genome_kit import Genome
from scipy.stats import pearsonr, spearmanr
from statsmodels.nonparametric.smoothers_lowess import lowess
from torch.utils.data import DataLoader

from NMD.config import GENCODE_VERSION, MODELS_DIR, PROCESSED_DATA_DIR, TABLES_DIR, VAL_CHRS
from NMD.modeling.SequenceDataset import SequenceDataset
from NMD.modeling.TrainerConfig import TrainerConfig
from NMD.modeling.models.NMDetectiveB import NMDetectiveB
from NMD.modeling.models.NMDetectiveAI import NMDetectiveAI
from NMD.modeling.models.NMDetectiveBPlus import NMDetectiveBPlus
from NMD.utils import collate_fn, load_model


PTC_DIR = PROCESSED_DATA_DIR / "PTC"
ANNOTATION_DIR = PTC_DIR / "nmd_shape_annotations"
OUTPUT_DIR = TABLES_DIR / "analysis" / "nmdetective_b_plus"
TARGET_COLUMN = "NMDeff_Norm"
VARIANT_KEY = ["gene_id", "transcript_id", "chr", "start_pos", "Ref", "Alt", "PTC_CDS_pos"]
SOURCE_PATHS = {
    "somatic": PTC_DIR / "somatic_TCGA.csv",
    "germline": PTC_DIR / "germline_TCGA.csv",
    "GTEx": PTC_DIR / "GTEx.csv",
}
ANNOTATION_PATHS = {
    "somatic": ANNOTATION_DIR / "somatic_TCGA_gencode_v26_features.csv",
    "germline": ANNOTATION_DIR / "germline_TCGA_gencode_v26_features.csv",
    "GTEx": ANNOTATION_DIR / "GTEx_gencode_v26_features.csv",
}
PE_TRANSCRIPTS = {
    "BRCA1": ("ENST00000357654.7", 0),
    "ATP7A": ("ENST00000341514.10", -1),
}
RULE_ABLATIONS = {
    "Last exon": {"use_last_exon": False},
    "Start-proximal": {"use_start": False},
    "Long exon": {"use_long_exon": False},
    "EJC / penultimate exon": {"use_ejc": False},
}
SMOOTH_LEAVES = {
    "Start-proximal": "smooth_start",
    "Long exon": "smooth_long_exon",
    "EJC / penultimate exon": "smooth_ejc",
}
AI_MODEL_PATH = MODELS_DIR / "NMDetectiveAI_fin.pt"
DMS_DATASETS = ("DMS_SP", "DMS_PE", "DMS_LE")


def calculate_metrics(observed: pd.Series, predicted: pd.Series) -> Dict[str, float]:
    """Calculate Spearman rho and predictive R2 from SSE/SST."""
    observed_values = observed.to_numpy(dtype=float)
    predicted_values = predicted.to_numpy(dtype=float)
    sse = float(np.sum((observed_values - predicted_values) ** 2))
    sst = float(np.sum((observed_values - observed_values.mean()) ** 2))
    return {
        "n": len(observed_values),
        "spearman_rho": float(spearmanr(observed_values, predicted_values).statistic),
        "r_squared": float(1.0 - sse / sst) if sst else np.nan,
    }


def load_source(source: str) -> pd.DataFrame:
    """Load one PTC table and transfer its GENCODE geometry one-to-one."""
    table = pd.read_csv(SOURCE_PATHS[source])
    annotations = pd.read_csv(ANNOTATION_PATHS[source])
    if annotations.duplicated(VARIANT_KEY).any():
        raise ValueError(f"{source} annotation table has duplicated variant keys")
    annotation_columns = [column for column in annotations if column.startswith("gencode_v26_")]
    merged = table.merge(
        annotations[VARIANT_KEY + annotation_columns],
        on=VARIANT_KEY,
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    if merged["_merge"].ne("both").any():
        raise ValueError(f"{source} contains variants without matched annotations")
    return merged.drop(columns="_merge")


def make_splits() -> Dict[str, pd.DataFrame]:
    """Build the TCGA chromosome holdout and independent GTEx test set."""
    tcga = pd.concat(
        [
            load_source("somatic").assign(source="somatic"),
            load_source("germline").assign(source="germline"),
        ],
        ignore_index=True,
    )
    return {
        "train": tcga.loc[~tcga["chr"].isin(VAL_CHRS)].copy(),
        "validation": tcga.loc[tcga["chr"].isin(VAL_CHRS)].copy(),
        "test_GTex": load_source("GTEx").assign(source="GTEx"),
    }


def transcript_features(transcript, positions: np.ndarray) -> pd.DataFrame:
    """Calculate B and B+ geometry for transcript-coordinate PTC positions."""
    utr5_length = sum(len(interval) for interval in transcript.utr5s) if transcript.utr5s else 0
    exon_bounds = []
    cumulative = 0
    for exon in transcript.exons:
        exon_start = cumulative
        cumulative += len(exon)
        exon_bounds.append((exon_start, cumulative))
    last_exon_start = exon_bounds[-1][0]
    rows = []
    for position in positions:
        exon_start, exon_end = next(
            bounds for bounds in exon_bounds if bounds[0] <= position < bounds[1]
        )
        in_last_exon = position >= last_exon_start
        distance_to_final_junction = max(last_exon_start - position, 0)
        rows.append({
            "InLastExon": in_last_exon,
            "DistanceToStart": min(position - utr5_length, 1000),
            "ExonLength": exon_end - exon_start,
            "50ntToLastEJ": not in_last_exon and distance_to_final_junction <= 55,
            "gencode_v26_distance_from_translation_start_nt": position - utr5_length,
            "gencode_v26_containing_transcript_exon_length_nt": exon_end - exon_start,
            "gencode_v26_distance_to_exon_5prime_end_nt": position - exon_start,
            "gencode_v26_distance_to_final_exon_exon_junction_nt": distance_to_final_junction,
            "gencode_v26_downstream_coding_junction_count": int(not in_last_exon),
        })
    return pd.DataFrame(rows)


def dms_curve_metrics(curve: pd.DataFrame, loess_fraction: float) -> pd.DataFrame:
    """Calculate rank and smoothed-shape agreement for one DMS response curve."""
    position_summary = (
        curve.groupby("position", as_index=False)
        .agg(observed=("observed", "median"), prediction=("prediction", "median"))
        .sort_values("position")
    )
    if len(position_summary) < 5:
        raise ValueError("DMS curve metrics require at least five assayed positions")
    smoothed = lowess(
        position_summary["observed"],
        position_summary["position"],
        frac=loess_fraction,
        return_sorted=True,
    )
    loess_target = np.interp(
        position_summary["position"], smoothed[:, 0], smoothed[:, 1]
    )
    constant_prediction = position_summary["prediction"].nunique() < 2
    return pd.DataFrame([{
        "n_positions": len(position_summary),
        "spearman_rho": 0.0 if constant_prediction else float(spearmanr(
            position_summary["prediction"], position_summary["observed"]
        ).statistic),
        "shape_r_squared": 0.0 if constant_prediction else float(pearsonr(
            position_summary["prediction"], loess_target
        ).statistic ** 2),
        "constant_prediction": constant_prediction,
    }])


def score_dms_with_ai() -> Dict[str, pd.DataFrame]:
    """Score row-aligned SP, PE, and LE DMS sequences with frozen NMDetective-AI."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = TrainerConfig()
    model = NMDetectiveAI(
        hidden_dims=config.dnn_hidden_dims,
        dropout=config.dnn_dropout,
        random_init=config.random_init,
        use_mlm=config.Orthrus_MLM,
        activation_function=config.activation_function,
        use_layer_norm=config.use_layer_norm,
    ).to(device)
    load_model(model, AI_MODEL_PATH, device=device)

    scored = {}
    model.eval()
    for dataset_name in DMS_DATASETS:
        dataset_dir = PROCESSED_DATA_DIR / dataset_name
        metadata = pd.read_csv(dataset_dir / "fitness.csv")
        with open(dataset_dir / "processed_sequences.pkl", "rb") as handle:
            sequences = pickle.load(handle)
        if len(metadata) != len(sequences):
            raise ValueError(
                f"{dataset_name}: {len(metadata)} rows but {len(sequences)} sequences"
            )
        inference_data = SequenceDataset(
            metadata.assign(NMD=metadata["NMDeff"]),
            sequences,
            label_col="NMD",
        )
        loader = DataLoader(inference_data, batch_size=1, collate_fn=collate_fn)
        predictions = []
        with torch.no_grad():
            for batch_sequences, batch_lengths, _ in loader:
                output = model(
                    batch_sequences.to(device),
                    batch_lengths.to(device),
                )
                predictions.extend(output.cpu().numpy().reshape(-1))
        scored[dataset_name] = metadata.assign(
            nmdetective_ai_prediction=np.asarray(predictions, dtype=float)
        )
    return scored


def _score_dms_curve(
    dataset: str,
    cohort: str,
    positions: np.ndarray,
    observed: pd.Series,
    features: pd.DataFrame,
    models: Dict[str, object],
    loess_fraction: float,
    ai_prediction: np.ndarray,
) -> tuple[list[pd.DataFrame], list[pd.DataFrame]]:
    """Score B, B+, and AI on one independently measured DMS curve."""
    prediction_tables = []
    metric_tables = []
    for model_name, model in models.items():
        curve = pd.DataFrame({
            "dataset": dataset,
            "cohort": cohort,
            "model": model_name,
            "position": positions,
            "observed": observed.to_numpy(dtype=float),
            "prediction": model.predict(features),
        })
        metrics = dms_curve_metrics(curve, loess_fraction).assign(
            dataset=dataset,
            cohort=cohort,
            model=model_name,
        )
        prediction_tables.append(curve)
        metric_tables.append(metrics)
    ai_curve = pd.DataFrame({
        "dataset": dataset,
        "cohort": cohort,
        "model": "NMDetectiveAI",
        "position": positions,
        "observed": observed.to_numpy(dtype=float),
        "prediction": ai_prediction,
    })
    prediction_tables.append(ai_curve)
    metric_tables.append(
        dms_curve_metrics(ai_curve, loess_fraction).assign(
            dataset=dataset,
            cohort=cohort,
            model="NMDetectiveAI",
        )
    )
    return prediction_tables, metric_tables


def evaluate_dms(
    models: Dict[str, object],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate frozen B, B+, and AI models on SP, PE, and long-exon DMS curves."""
    genome = Genome(GENCODE_VERSION)
    prediction_tables = []
    metric_tables = []
    ai_tables = score_dms_with_ai()

    start = ai_tables["DMS_SP"]
    for (gene, transcript_id), group in start.groupby(["gene", "transcript_id"]):
        transcript = genome.transcripts[transcript_id]
        utr5_length = sum(len(interval) for interval in transcript.utr5s) if transcript.utr5s else 0
        positions = group["PTCposition_nt"].to_numpy(dtype=float)
        features = transcript_features(transcript, positions + utr5_length)
        predictions, metrics = _score_dms_curve(
            "Start-proximal", gene, positions, group["NMDeff"], features, models,
            0.3, group["nmdetective_ai_prediction"].to_numpy(dtype=float),
        )
        prediction_tables.extend(predictions)
        metric_tables.extend(metrics)

    penultimate = ai_tables["DMS_PE"]
    for gene, group in penultimate.groupby("gene"):
        transcript_id, adjustment = PE_TRANSCRIPTS[gene]
        transcript = genome.transcripts[transcript_id]
        final_junction = np.cumsum([len(exon) for exon in transcript.exons])[-2]
        positions = final_junction - 1 + group["PTC_pos_rev"].to_numpy() * 3 + adjustment
        features = transcript_features(transcript, positions)
        predictions, metrics = _score_dms_curve(
            "EJC / penultimate exon", gene, positions, group["NMDeff"], features,
            models, 0.2, group["nmdetective_ai_prediction"].to_numpy(dtype=float),
        )
        prediction_tables.extend(predictions)
        metric_tables.extend(metrics)

    long_exon = ai_tables["DMS_LE"].copy()
    long_exon["exon_length_nt"] = long_exon["exon_length"].str.replace("bps", "").astype(int)
    motifs = (long_exon["stop_type"] + long_exon["down_123nt"]).str.replace("U", "T")
    long_exon["position"] = [
        sequence.upper().find(motif)
        for sequence, motif in zip(long_exon["nt_seq"], motifs)
    ]
    for exon_length, group in long_exon.groupby("exon_length_nt"):
        if group["position"].nunique() < 5:
            continue
        positions = group["position"].to_numpy(dtype=float)
        distance_to_junction = exon_length - positions
        features = pd.DataFrame({
            "InLastExon": False,
            "DistanceToStart": 1000,
            "ExonLength": exon_length,
            "50ntToLastEJ": distance_to_junction <= 55,
            "gencode_v26_distance_from_translation_start_nt": 1000,
            "gencode_v26_containing_transcript_exon_length_nt": exon_length,
            "gencode_v26_distance_to_exon_5prime_end_nt": positions,
            "gencode_v26_distance_to_final_exon_exon_junction_nt": distance_to_junction,
            "gencode_v26_downstream_coding_junction_count": 1,
        })
        predictions, metrics = _score_dms_curve(
            "Long exon", f"{exon_length:,} nt", positions, group["NMDeff"], features,
            models, 0.3, group["nmdetective_ai_prediction"].to_numpy(dtype=float),
        )
        prediction_tables.extend(predictions)
        metric_tables.extend(metrics)

    return pd.concat(prediction_tables, ignore_index=True), pd.concat(metric_tables, ignore_index=True)


def evaluate_rule_ablation(splits: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Measure each routing rule by refitting after allowing its rows to fall through."""
    full_model = NMDetectiveBPlus().fit(splits["train"], label_col=TARGET_COLUMN)
    rows = []
    for rule, config in RULE_ABLATIONS.items():
        reduced_model = NMDetectiveBPlus(**config).fit(
            splits["train"], label_col=TARGET_COLUMN
        )
        for split_name, table in splits.items():
            full = calculate_metrics(
                table[TARGET_COLUMN], pd.Series(full_model.predict(table))
            )
            reduced = calculate_metrics(
                table[TARGET_COLUMN], pd.Series(reduced_model.predict(table))
            )
            rows.append({
                "rule": rule,
                "split": split_name,
                "spearman_gain": full["spearman_rho"] - reduced["spearman_rho"],
                "r_squared_gain": full["r_squared"] - reduced["r_squared"],
            })
    return pd.DataFrame(rows)


def evaluate_smooth_leaf_gain(splits: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Measure gains from each smooth response over constant predictions in the same leaf."""
    sharp_config = {
        "smooth_start": False,
        "smooth_long_exon": False,
        "smooth_ejc": False,
    }
    sharp_model = NMDetectiveBPlus(**sharp_config).fit(
        splits["train"], label_col=TARGET_COLUMN
    )
    rows = []
    for leaf, option in SMOOTH_LEAVES.items():
        model = NMDetectiveBPlus(**{**sharp_config, option: True}).fit(
            splits["train"], label_col=TARGET_COLUMN
        )
        for split_name, table in splits.items():
            sharp = calculate_metrics(
                table[TARGET_COLUMN], pd.Series(sharp_model.predict(table))
            )
            smooth = calculate_metrics(
                table[TARGET_COLUMN], pd.Series(model.predict(table))
            )
            rows.append({
                "leaf": leaf,
                "split": split_name,
                "spearman_gain": smooth["spearman_rho"] - sharp["spearman_rho"],
                "r_squared_gain": smooth["r_squared"] - sharp["r_squared"],
            })
    return pd.DataFrame(rows)


def main() -> None:
    """Fit B+ on TCGA training data and write genomic and DMS evaluations."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    splits = make_splits()
    b_model = NMDetectiveB().fit(splits["train"], label_col=TARGET_COLUMN)
    b_plus_model = NMDetectiveBPlus().fit(splits["train"], label_col=TARGET_COLUMN)
    models = {"NMDetective-B": b_model, "NMDetective-B+": b_plus_model}

    metric_rows = []
    for split_name, table in splits.items():
        output = table.reset_index(drop=True).copy()
        output["nmdetective_b_prediction"] = b_model.predict(table)
        b_plus = b_plus_model.predict_components(table)
        output["nmdetective_b_plus_prediction"] = b_plus[
            "nmdetective_b_plus_prediction"
        ].to_numpy()
        output["nmdetective_b_plus_leaf"] = b_plus[
            "nmdetective_b_plus_leaf"
        ].to_numpy()
        output.to_csv(OUTPUT_DIR / f"{split_name}_predictions.csv", index=False)
        for model_name, column in (
            ("NMDetective-B", "nmdetective_b_prediction"),
            ("NMDetective-B+", "nmdetective_b_plus_prediction"),
        ):
            metric_rows.append({
                "model": model_name,
                "split": split_name,
                **calculate_metrics(output[TARGET_COLUMN], output[column]),
            })

    pd.DataFrame(metric_rows).to_csv(OUTPUT_DIR / "metrics.csv", index=False)
    dms_predictions, dms_metrics = evaluate_dms(models)
    dms_predictions.to_csv(OUTPUT_DIR / "dms_predictions.csv", index=False)
    dms_metrics.to_csv(OUTPUT_DIR / "dms_metrics.csv", index=False)
    evaluate_rule_ablation(splits).to_csv(
        OUTPUT_DIR / "rule_ablation.csv", index=False
    )
    evaluate_smooth_leaf_gain(splits).to_csv(
        OUTPUT_DIR / "smooth_leaf_gain.csv", index=False
    )
    with open(OUTPUT_DIR / "fitted_parameters.json", "w") as handle:
        json.dump(
            {
                "routing_thresholds": {
                    "start_threshold_nt": b_plus_model.start_threshold_nt,
                    "long_exon_threshold_nt": b_plus_model.long_exon_threshold_nt,
                    "ejc_threshold_nt": b_plus_model.ejc_threshold_nt,
                },
                "training_leaf_counts": b_plus_model.training_leaf_counts_,
                "leaf_means": b_plus_model.leaf_means_,
                "start_sigmoid": b_plus_model.start_parameters_,
                "long_exon_surface": b_plus_model.long_exon_coefficients_,
                "ejc_sigmoid": b_plus_model.ejc_parameters_,
                "ridge_penalty": b_plus_model.ridge_penalty,
            },
            handle,
            indent=2,
        )


if __name__ == "__main__":
    main()
