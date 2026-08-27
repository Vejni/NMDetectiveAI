#!/usr/bin/env python
"""Fit and evaluate the interpretable NMDetective-Shape regression model.

Run from the repository root after regenerating the annotations:
    python -m NMD.analysis.annotate_ptc_genomic_features
    python -m NMD.analysis.fit_nmd_shape
"""

import json
from itertools import chain, combinations
from typing import Dict

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from NMD.config import PROCESSED_DATA_DIR, TABLES_DIR, VAL_CHRS
from NMD.modeling.models.NMDetectiveA import NMDetectiveA
from NMD.modeling.models.NMDetectiveB import NMDetectiveB
from NMD.modeling.models.NMDShape import NMDShapeRegressor


PTC_DIR = PROCESSED_DATA_DIR / "PTC"
ANNOTATION_DIR = PTC_DIR / "nmd_shape_annotations"
OUTPUT_DIR = TABLES_DIR / "analysis" / "nmd_shape"
START_DMS_PARAMETERS_PATH = TABLES_DIR / "SP" / "sigmoid_params_observations.csv"
START_DMS_POSITION_SPAN_NT = 246.0
PE_TRANSITION_NEAR_NT = 42.0
PE_TRANSITION_FAR_NT = 54.0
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
EXTENSIONS = ("dms_start_parameters", "paper_pe_parameters", "gated_reinitiation")


def calculate_metrics(observed: pd.Series, predicted: pd.Series) -> Dict[str, float]:
    """Calculate requested Spearman rho and R2 from the SSE/SST definition."""
    observed_values = observed.to_numpy(dtype=float)
    predicted_values = predicted.to_numpy(dtype=float)
    sse = float(np.sum((observed_values - predicted_values) ** 2))
    sst = float(np.sum((observed_values - observed_values.mean()) ** 2))
    return {
        "n": len(observed_values),
        "spearman_rho": float(spearmanr(observed_values, predicted_values).statistic),
        "r_squared": float(1.0 - sse / sst) if sst else np.nan,
        "sum_squared_errors": sse,
        "total_sum_squares": sst,
    }


def load_source(source: str) -> pd.DataFrame:
    """Load one processed table and verify its one-to-one annotation transfer."""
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
    unmatched = merged.loc[merged["_merge"].ne("both"), VARIANT_KEY]
    if not unmatched.empty:
        raise ValueError(
            f"{source} has {len(unmatched)} unmatched variants. "
            "Regenerate the processed annotations with "
            "python -m NMD.analysis.annotate_ptc_genomic_features."
        )
    missing_structural_features = merged[
        [
            "gencode_v26_distance_to_final_exon_exon_junction_nt",
            "gencode_v26_downstream_coding_junction_count",
            "gencode_v26_containing_transcript_exon_length_nt",
            "gencode_v26_distance_to_exon_5prime_end_nt",
        ]
    ].isna().any(axis=1)
    if missing_structural_features.any():
        statuses = merged.loc[
            missing_structural_features, "gencode_v26_annotation_status"
        ].value_counts()
        raise ValueError(
            f"{source} has annotations without complete structural features: {statuses.to_dict()}"
        )
    return merged.drop(columns="_merge")


def make_splits() -> Dict[str, pd.DataFrame]:
    """Build the published chromosome validation split and independent GTEx test set."""
    somatic = load_source("somatic")
    germline = load_source("germline")
    gtex = load_source("GTEx")
    tcga = pd.concat(
        [somatic.assign(source="somatic"), germline.assign(source="germline")],
        ignore_index=True,
    )
    return {
        "train": tcga.loc[~tcga["chr"].isin(VAL_CHRS)].copy(),
        "validation": tcga.loc[tcga["chr"].isin(VAL_CHRS)].copy(),
        "test_GTex": gtex.assign(source="GTEx").copy(),
    }


def _extension_subsets() -> list[tuple[str, ...]]:
    """Return the baseline plus every subset of the three candidate extensions."""
    return [
        tuple(subset)
        for subset in chain.from_iterable(
            combinations(EXTENSIONS, size) for size in range(len(EXTENSIONS) + 1)
        )
    ]


def _dms_start_parameters() -> tuple[float, float]:
    """Convert median observation-fitted start sigmoids to nucleotide units."""
    parameters = pd.read_csv(START_DMS_PARAMETERS_PATH)
    midpoint_nt = float(parameters["M"].median() * START_DMS_POSITION_SPAN_NT)
    width_nt = float(START_DMS_POSITION_SPAN_NT / parameters["B"].median())
    return midpoint_nt, width_nt


def _trial_config(extension_names: tuple[str, ...]) -> Dict[str, object]:
    """Build one model configuration from prespecified biological extensions."""
    config: Dict[str, object] = {}
    if "dms_start_parameters" in extension_names:
        midpoint_nt, width_nt = _dms_start_parameters()
        config.update(start_midpoint_nt=midpoint_nt, start_width_nt=width_nt)
    if "paper_pe_parameters" in extension_names:
        transition_span = PE_TRANSITION_FAR_NT - PE_TRANSITION_NEAR_NT
        config.update(
            ejc_midpoint_nt=(PE_TRANSITION_NEAR_NT + PE_TRANSITION_FAR_NT) / 2,
            ejc_width_nt=transition_span / (2 * np.log(9)),
        )
    if "gated_reinitiation" in extension_names:
        config["use_gated_reinitiation"] = True
    return config


def select_extension_model(
    splits: Dict[str, pd.DataFrame],
) -> tuple[NMDShapeRegressor, pd.DataFrame, tuple[str, ...]]:
    """Select an extension subset using TCGA validation metrics only."""
    models = {}
    rows = []
    for extension_names in _extension_subsets():
        config = _trial_config(extension_names)
        trial_name = "+".join(extension_names) if extension_names else "baseline"
        model = NMDShapeRegressor(**config).fit(
            splits["train"], label_col=TARGET_COLUMN
        )
        models[extension_names] = model
        for split_name in ("validation", "test_GTex"):
            prediction = pd.Series(model.predict(splits[split_name]))
            rows.append({
                "trial": trial_name,
                "extensions": ",".join(extension_names),
                "split": split_name,
                "start_midpoint_nt": model.start_parameters_["midpoint_nt"],
                "start_width_nt": model.start_parameters_["width_nt"],
                "ejc_midpoint_nt": model.ejc_parameters_["midpoint_nt"],
                "ejc_width_nt": model.ejc_parameters_["width_nt"],
                **calculate_metrics(splits[split_name][TARGET_COLUMN], prediction),
            })

    results = pd.DataFrame(rows)
    validation = results.loc[results["split"].eq("validation")].copy()
    baseline = validation.loc[validation["trial"].eq("baseline")].iloc[0]
    validation["improves_validation"] = (
        validation["spearman_rho"].gt(baseline["spearman_rho"])
        & validation["r_squared"].gt(baseline["r_squared"])
    )
    eligible = validation.loc[
        validation["trial"].eq("baseline") | validation["improves_validation"]
    ]
    selected_row = eligible.sort_values(
        ["spearman_rho", "r_squared"], ascending=False
    ).iloc[0]
    selected_names = tuple(filter(None, selected_row["extensions"].split(",")))
    results = results.merge(
        validation[["trial", "improves_validation"]], on="trial", how="left"
    )
    results["selected"] = results["trial"].eq(selected_row["trial"])
    return models[selected_names], results, selected_names


def main() -> None:
    """Fit NMDetective-Shape on TCGA and write held-out evaluation artefacts."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    splits = make_splits()
    model, extension_trials, selected_extensions = select_extension_model(splits)
    extension_trials.to_csv(OUTPUT_DIR / "extension_trials.csv", index=False)

    comparison_models = {
        "NMDetective-Shape": model,
        "NMDetective-A": NMDetectiveA(n_estimators=100, random_state=42),
        "NMDetective-B": NMDetectiveB(),
    }
    for name, comparison_model in comparison_models.items():
        if name != "NMDetective-Shape":
            comparison_model.fit(splits["train"], label_col=TARGET_COLUMN)

    metrics_rows = []
    source_metrics_rows = []
    prediction_tables = {}
    for split_name, table in splits.items():
        components = model.predict_components(table)
        prediction_table = pd.concat([table.reset_index(drop=True), components.reset_index(drop=True)], axis=1)
        prediction_tables[split_name] = prediction_table
        for name, comparison_model in comparison_models.items():
            prediction_column = "nmd_shape_prediction"
            if name != "NMDetective-Shape":
                prediction_column = name.lower().replace("-", "_") + "_prediction"
                prediction_table[prediction_column] = comparison_model.predict(table)
            metrics_rows.append(
                {
                    "model": name,
                    "split": split_name,
                    **calculate_metrics(prediction_table[TARGET_COLUMN], prediction_table[prediction_column]),
                }
            )
            for source, source_table in prediction_table.groupby("source", dropna=False):
                source_metrics_rows.append(
                    {
                        "model": name,
                        "split": split_name,
                        "source": source,
                        **calculate_metrics(
                            source_table[TARGET_COLUMN], source_table[prediction_column]
                        ),
                    }
                )
        prediction_table.to_csv(OUTPUT_DIR / f"{split_name}_predictions.csv", index=False)

    pd.DataFrame(metrics_rows).to_csv(OUTPUT_DIR / "metrics.csv", index=False)
    pd.DataFrame(source_metrics_rows).to_csv(OUTPUT_DIR / "source_metrics.csv", index=False)
    with open(OUTPUT_DIR / "fitted_parameters.json", "w") as handle:
        json.dump(
            {
                "ejc": model.ejc_parameters_,
                "start_proximal": model.start_parameters_,
                "linear": model.linear_coefficients_,
                "long_exon_hinge_nt": model.long_exon_hinge_nt,
                "ridge_penalty": model.ridge_penalty,
                "selected_extensions": list(selected_extensions),
                "use_start_clusters": model.use_start_clusters,
                "use_gene_specific_ejc": model.use_gene_specific_ejc,
                "use_long_exon_pca": model.use_long_exon_pca,
                "use_gated_reinitiation": model.use_gated_reinitiation,
            },
            handle,
            indent=2,
        )


if __name__ == "__main__":
    main()