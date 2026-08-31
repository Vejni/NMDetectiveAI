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
from scipy.optimize import minimize
from scipy.stats import spearmanr

from NMD.config import PROCESSED_DATA_DIR, PROJ_ROOT, TABLES_DIR, VAL_CHRS
from NMD.modeling.models.NMDetectiveA import NMDetectiveA
from NMD.modeling.models.NMDetectiveB import NMDetectiveB
from NMD.modeling.models.NMDShape import NMDShapeRegressor
from NMD.modeling.models.NMDShapeTree import NMDShapeTreeRegressor


PTC_DIR = PROCESSED_DATA_DIR / "PTC"
ANNOTATION_DIR = PTC_DIR / "nmd_shape_annotations"
OUTPUT_DIR = TABLES_DIR / "analysis" / "nmd_shape"
START_DMS_PARAMETERS_PATH = TABLES_DIR / "SP" / "sigmoid_params_observations.csv"
PE_PARAMETERS_PATH = PROJ_ROOT / "manuscript" / "supplementary" / "tables" / "TableS1.csv"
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
MIN_EXTENSION_VALIDATION_GAIN = 0.001
LONG_EXON_HINGES = (
    ("No hinge", None),
    ("500 nt", 500),
    ("2,000 nt (selected)", 2000),
)
TREE_ROUTING_THRESHOLDS = (
    (150, 50),
    (150, 100),
    (250, 50),
    (250, 100),
)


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
        validation["spearman_rho"].gt(
            baseline["spearman_rho"] + MIN_EXTENSION_VALIDATION_GAIN
        )
        & validation["r_squared"].gt(
            baseline["r_squared"] + MIN_EXTENSION_VALIDATION_GAIN
        )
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


def evaluate_long_exon_hinges(splits: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Compare terminal-term length gates with all other model choices fixed."""
    rows = []
    for hinge_name, hinge_nt in LONG_EXON_HINGES:
        model = _fit_selected_shape(
            splits["train"], {"long_exon_hinge_nt": hinge_nt}
        )
        for split_name, table in splits.items():
            prediction = pd.Series(model.predict(table))
            rows.append({
                "hinge": hinge_name,
                "hinge_nt": hinge_nt,
                "split": split_name,
                "terminal_coefficient": model.linear_coefficients_[
                    "long_exon_terminal_500nt"
                ],
                **calculate_metrics(table[TARGET_COLUMN], prediction),
            })
    results = pd.DataFrame(rows)
    no_hinge = (
        results.loc[results["hinge"].eq("No hinge")]
        .set_index("split")[["spearman_rho", "r_squared"]]
    )
    results["delta_spearman_vs_no_hinge"] = results.apply(
        lambda row: row["spearman_rho"] - no_hinge.loc[row["split"], "spearman_rho"],
        axis=1,
    )
    results["delta_r_squared_vs_no_hinge"] = results.apply(
        lambda row: row["r_squared"] - no_hinge.loc[row["split"], "r_squared"],
        axis=1,
    )
    return results


def evaluate_nested_components(splits: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Measure gains from retained terms and candidate additions after refitting."""
    selected_context = NMDShapeRegressor._DEFAULT_NUMERIC_CONTEXT_COLUMNS
    trials = {
        "Selected model": ({}, "reference"),
        "Last exon": ({"use_last_exon": True}, "excluded"),
        "Distance to canonical stop": ({
            "numeric_context_columns": tuple(
                column
                for column in selected_context
                if column != "gencode_v26_distance_to_normal_stop_nt"
            )
        }, "retained"),
        "mRNA half-life": ({
            "numeric_context_columns": tuple(
                column for column in selected_context if column != "RNAHalfLife"
            )
        }, "retained"),
        "Transcript exon count": ({
            "numeric_context_columns": NMDShapeRegressor._NUMERIC_CONTEXT_COLUMNS
        }, "excluded"),
        "Stop-codon identity": ({"use_stop_type": False}, "retained"),
        "Downstream-junction count weighting": ({
            "use_junction_count_weighting": False
        }, "retained"),
    }
    models = {
        trial: _fit_selected_shape(splits["train"], config)
        for trial, (config, _) in trials.items()
    }
    rows = []
    for split_name, table in splits.items():
        full_metrics = calculate_metrics(
            table[TARGET_COLUMN], pd.Series(models["Selected model"].predict(table))
        )
        for trial, model in models.items():
            metrics = calculate_metrics(
                table[TARGET_COLUMN], pd.Series(model.predict(table))
            )
            status = trials[trial][1]
            direction = -1 if status == "excluded" else 1
            rows.append({
                "term": trial,
                "status": status,
                "split": split_name,
                **metrics,
                "spearman_gain_from_term": (
                    direction * (full_metrics["spearman_rho"] - metrics["spearman_rho"])
                ),
                "r_squared_gain_from_term": (
                    direction * (full_metrics["r_squared"] - metrics["r_squared"])
                ),
            })
    return pd.DataFrame(rows)


def evaluate_component_refits(splits: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Measure whole-component gains by refitting models without each component."""
    trials = {
        "Full model": {},
        "EJC / penultimate-exon": {"use_ejc": False},
        "Start-proximal": {"use_start_proximal": False},
        "Long exon": {"use_long_exon": False},
        "Context": {"numeric_context_columns": (), "use_stop_type": False},
    }
    models = {
        name: _fit_selected_shape(splits["train"], config)
        for name, config in trials.items()
    }
    rows = []
    for split_name, table in splits.items():
        full = calculate_metrics(
            table[TARGET_COLUMN], pd.Series(models["Full model"].predict(table))
        )
        for component, model in models.items():
            metrics = calculate_metrics(
                table[TARGET_COLUMN], pd.Series(model.predict(table))
            )
            rows.append({
                "component": component,
                "split": split_name,
                **metrics,
                "spearman_gain": full["spearman_rho"] - metrics["spearman_rho"],
                "r_squared_gain": full["r_squared"] - metrics["r_squared"],
            })
    return pd.DataFrame(rows)


def evaluate_tree_thresholds(splits: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Compare prespecified start and EJC routing thresholds for the shape tree."""
    rows = []
    for start_threshold_nt, ejc_threshold_nt in TREE_ROUTING_THRESHOLDS:
        model = NMDShapeTreeRegressor(
            start_threshold_nt=start_threshold_nt,
            ejc_threshold_nt=ejc_threshold_nt,
        ).fit(splits["train"], label_col=TARGET_COLUMN)
        for split_name, table in splits.items():
            rows.append({
                "start_threshold_nt": start_threshold_nt,
                "ejc_threshold_nt": ejc_threshold_nt,
                "selected": start_threshold_nt == 250 and ejc_threshold_nt == 100,
                "split": split_name,
                **calculate_metrics(
                    table[TARGET_COLUMN], pd.Series(model.predict(table))
                ),
            })
    return pd.DataFrame(rows)


def _global_curve_parameters() -> Dict[str, float]:
    """Calculate robust global curve geometry from the supplementary fit tables."""
    start = pd.read_csv(START_DMS_PARAMETERS_PATH)
    penultimate = pd.read_csv(PE_PARAMETERS_PATH)
    penultimate_widths = (
        penultimate["c"]
        * (penultimate["x_max"] - penultimate["x_min"])
        / penultimate["b"]
    )
    return {
        "start_midpoint_nt": float(start["M"].median() * START_DMS_POSITION_SPAN_NT),
        "start_width_nt": float(START_DMS_POSITION_SPAN_NT / start["B"].median()),
        "ejc_midpoint_nt": float(-penultimate["c_absolute"].median()),
        "ejc_width_nt": float(penultimate_widths.median()),
    }


def _fit_curve_geometry(
    train: pd.DataFrame,
    model_kwargs: Dict[str, object],
) -> tuple[Dict[str, float], bool]:
    """Fit start and EJC midpoint and width on training data by profile least squares."""
    target = train[TARGET_COLUMN].to_numpy(dtype=float)

    def objective(parameters: np.ndarray) -> float:
        model = NMDShapeRegressor(
            **model_kwargs,
            start_midpoint_nt=float(parameters[0]),
            start_width_nt=float(np.exp(parameters[1])),
            ejc_midpoint_nt=float(parameters[2]),
            ejc_width_nt=float(np.exp(parameters[3])),
        ).fit(train, label_col=TARGET_COLUMN)
        residuals = target - model.predict(train)
        return float(residuals @ residuals)

    result = minimize(
        objective,
        np.array([100.0, np.log(40.0), 55.0, np.log(3.0)]),
        method="L-BFGS-B",
        bounds=[
            (20.0, 250.0),
            (np.log(5.0), np.log(150.0)),
            (30.0, 90.0),
            (np.log(0.5), np.log(30.0)),
        ],
        options={"maxiter": 150, "ftol": 1e-10},
    )
    return {
        "start_midpoint_nt": float(result.x[0]),
        "start_width_nt": float(np.exp(result.x[1])),
        "ejc_midpoint_nt": float(result.x[2]),
        "ejc_width_nt": float(np.exp(result.x[3])),
    }, bool(result.success)


def _fit_selected_shape(
    train: pd.DataFrame,
    model_kwargs: Dict[str, object] | None = None,
) -> NMDShapeRegressor:
    """Fit curve geometry and linear coefficients using training observations only."""
    config = {} if model_kwargs is None else model_kwargs.copy()
    geometry, success = _fit_curve_geometry(train, config)
    if not success:
        raise RuntimeError("NMDetective-Shape curve-geometry optimization did not converge")
    return NMDShapeRegressor(**config, **geometry).fit(
        train, label_col=TARGET_COLUMN
    )


def evaluate_shape_refinements(
    splits: Dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare B-style interactions and external or training-fitted curve geometry."""
    global_parameters = _global_curve_parameters()
    rows = []
    parameter_rows = []
    context_configs = {
        "complete": {},
        "without half-life": {
            "numeric_context_columns": ("gencode_v26_distance_to_normal_stop_nt",)
        },
    }
    for context_name, context_config in context_configs.items():
        fitted_parameters, fitted_success = _fit_curve_geometry(
            splits["train"], context_config
        )
        interaction_config = {**context_config, "use_b_leaf_interactions": True}
        interaction_parameters, interaction_success = _fit_curve_geometry(
            splits["train"], interaction_config
        )
        trials = {
            "Fixed geometry": context_config,
            "Supplementary-global geometry": {**context_config, **global_parameters},
            "Training-fitted geometry": {**context_config, **fitted_parameters},
            "B leaf interactions": interaction_config,
            "B leaf interactions + training-fitted geometry": {
                **interaction_config,
                **interaction_parameters,
            },
        }
        for fit_name, parameters, success in (
            ("Supplementary-global", global_parameters, True),
            ("Training-fitted", fitted_parameters, fitted_success),
            ("Training-fitted with B interactions", interaction_parameters, interaction_success),
        ):
            parameter_rows.append({
                "context": context_name,
                "parameter_source": fit_name,
                "optimizer_success": success,
                **parameters,
            })
        for trial, config in trials.items():
            model = NMDShapeRegressor(**config).fit(
                splits["train"], label_col=TARGET_COLUMN
            )
            for split_name, table in splits.items():
                metrics = calculate_metrics(
                    table[TARGET_COLUMN], pd.Series(model.predict(table))
                )
                rows.append({
                    "context": context_name,
                    "trial": trial,
                    "split": split_name,
                    "uses_b_leaf_interactions": model.use_b_leaf_interactions,
                    "start_midpoint_nt": model.start_parameters_["midpoint_nt"],
                    "start_width_nt": model.start_parameters_["width_nt"],
                    "ejc_midpoint_nt": model.ejc_parameters_["midpoint_nt"],
                    "ejc_width_nt": model.ejc_parameters_["width_nt"],
                    "stack_shape_weight": np.nan,
                    "stack_b_weight": np.nan,
                    **{
                        name: model.linear_coefficients_.get(name, np.nan)
                        for name in (
                            "b_leaf_last_exon",
                            "b_leaf_start_proximal",
                            "b_leaf_long_exon",
                            "b_leaf_near_junction",
                        )
                    },
                    **metrics,
                })
        shape_model = NMDShapeRegressor(
            **context_config, **fitted_parameters
        ).fit(splits["train"], label_col=TARGET_COLUMN)
        b_model = NMDetectiveB().fit(splits["train"], label_col=TARGET_COLUMN)
        stack_design = np.column_stack([
            np.ones(len(splits["train"])),
            shape_model.predict(splits["train"]),
            b_model.predict(splits["train"]),
        ])
        stack_coefficients = np.linalg.lstsq(
            stack_design,
            splits["train"][TARGET_COLUMN].to_numpy(dtype=float),
            rcond=None,
        )[0]
        for split_name, table in splits.items():
            prediction = (
                stack_coefficients[0]
                + stack_coefficients[1] * shape_model.predict(table)
                + stack_coefficients[2] * b_model.predict(table)
            )
            rows.append({
                "context": context_name,
                "trial": "Training-stacked with NMDetective-B",
                "split": split_name,
                "uses_b_leaf_interactions": False,
                **fitted_parameters,
                "stack_shape_weight": stack_coefficients[1],
                "stack_b_weight": stack_coefficients[2],
                **calculate_metrics(table[TARGET_COLUMN], pd.Series(prediction)),
            })
    return pd.DataFrame(rows), pd.DataFrame(parameter_rows)


def main() -> None:
    """Fit NMDetective-Shape on TCGA and write held-out evaluation artefacts."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    splits = make_splits()
    _, extension_trials, _ = select_extension_model(splits)
    model = _fit_selected_shape(splits["train"])
    selected_extensions: tuple[str, ...] = ()
    extension_trials.to_csv(OUTPUT_DIR / "extension_trials.csv", index=False)
    evaluate_long_exon_hinges(splits).to_csv(
        OUTPUT_DIR / "long_exon_hinge_trials.csv", index=False
    )
    evaluate_nested_components(splits).to_csv(
        OUTPUT_DIR / "nested_component_trials.csv", index=False
    )
    evaluate_component_refits(splits).to_csv(
        OUTPUT_DIR / "component_refit_trials.csv", index=False
    )
    evaluate_tree_thresholds(splits).to_csv(
        OUTPUT_DIR / "tree_threshold_trials.csv", index=False
    )
    refinement_trials, curve_parameters = evaluate_shape_refinements(splits)
    refinement_trials.to_csv(OUTPUT_DIR / "shape_refinement_trials.csv", index=False)
    curve_parameters.to_csv(OUTPUT_DIR / "curve_geometry_parameters.csv", index=False)

    tree_model = NMDShapeTreeRegressor().fit(
        splits["train"], label_col=TARGET_COLUMN
    )
    comparison_models = {
        "NMDetective-Shape": model,
        "NMDetective-Shape without half-life": _fit_selected_shape(
            splits["train"],
            {
                "numeric_context_columns": (
                    "gencode_v26_distance_to_normal_stop_nt",
                )
            },
        ),
        "NMDetective-Shape Tree": tree_model,
        "NMDetective-A": NMDetectiveA(n_estimators=100, random_state=42),
        "NMDetective-B": NMDetectiveB(),
    }
    for name, comparison_model in comparison_models.items():
        if name not in (
            "NMDetective-Shape",
            "NMDetective-Shape without half-life",
            "NMDetective-Shape Tree",
        ):
            comparison_model.fit(splits["train"], label_col=TARGET_COLUMN)

    metrics_rows = []
    source_metrics_rows = []
    prediction_tables = {}
    for split_name, table in splits.items():
        components = model.predict_components(table)
        prediction_table = pd.concat([table.reset_index(drop=True), components.reset_index(drop=True)], axis=1)
        prediction_tables[split_name] = prediction_table
        for name, comparison_model in comparison_models.items():
            if name == "NMDetective-Shape":
                prediction_column = "nmd_shape_prediction"
            elif name == "NMDetective-Shape without half-life":
                prediction_column = "nmd_shape_without_half_life_prediction"
                prediction_table[prediction_column] = comparison_model.predict(table)
            elif name == "NMDetective-Shape Tree":
                prediction_column = "nmd_shape_tree_prediction"
                tree_components = comparison_model.predict_components(table)
                prediction_table["nmd_shape_tree_leaf"] = tree_components[
                    "nmd_shape_tree_leaf"
                ].to_numpy()
                prediction_table[prediction_column] = tree_components[
                    prediction_column
                ].to_numpy()
            else:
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
                "use_last_exon": model.use_last_exon,
                "numeric_context_columns": list(model.numeric_context_columns),
                "use_stop_type": model.use_stop_type,
                "use_junction_count_weighting": model.use_junction_count_weighting,
                "curve_geometry_fitted_on_training": True,
            },
            handle,
            indent=2,
        )
    with open(OUTPUT_DIR / "tree_fitted_parameters.json", "w") as handle:
        json.dump(
            {
                "routing_thresholds": {
                    "start_threshold_nt": tree_model.start_threshold_nt,
                    "long_exon_threshold_nt": tree_model.long_exon_threshold_nt,
                    "ejc_threshold_nt": tree_model.ejc_threshold_nt,
                },
                "training_leaf_counts": tree_model.training_leaf_counts_,
                "leaf_means": tree_model.leaf_means_,
                "start_sigmoid": tree_model.start_parameters_,
                "long_exon_surface": tree_model.long_exon_coefficients_,
                "ejc_sigmoid": tree_model.ejc_parameters_,
                "ridge_penalty": tree_model.ridge_penalty,
            },
            handle,
            indent=2,
        )


if __name__ == "__main__":
    main()