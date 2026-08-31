"""Create the supplementary NMDetective-Shape summary figure."""

import json
import pickle
from pathlib import Path
from typing import Dict, Iterable, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import FixedLocator, FuncFormatter
from scipy.stats import spearmanr

from loguru import logger

from NMD.config import (
    COLOURS,
    EVADING_2_TRIGGERING_COLOUR_GRAD,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    TABLES_DIR,
    VAL_CHRS,
)
from NMD.manuscript.NMDetectiveAI.NMDetective_comparison import (
    NMDETECTIVE_AI_COLOR,
    NMDETECTIVE_B_COLOR,
    predict_nmdetective_ai,
    setup_model,
)
from NMD.manuscript.output import get_paths
from NMD.modeling.TrainerConfig import TrainerConfig
from NMD.utils import load_model


SCRIPT_NAME = "nmd_shape_summary"
ANALYSIS_DIR = TABLES_DIR / "analysis" / "nmd_shape"
PTC_DIR = PROCESSED_DATA_DIR / "PTC"
TARGET_COLUMN = "NMDeff_Norm"
VARIANT_KEY = ["gene_id", "transcript_id", "chr", "start_pos", "Ref", "Alt", "PTC_CDS_pos"]
SOURCE_PATHS = {
    "somatic": PTC_DIR / "somatic_TCGA.csv",
    "germline": PTC_DIR / "germline_TCGA.csv",
    "GTEx": PTC_DIR / "GTEx.csv",
}
SEQUENCE_PATHS = {
    "somatic": PTC_DIR / "somatic_TCGA.pkl",
    "germline": PTC_DIR / "germline_TCGA.pkl",
    "GTEx": PTC_DIR / "GTEx.pkl",
}
AI_MODEL_PATH = MODELS_DIR / "NMDetectiveAI_fin.pt"
SOURCE_COLORS = {"somatic": COLOURS[0], "germline": COLOURS[7], "GTEx": COLOURS[6]}
EVALUATION_COLORS = {
    "Training": COLOURS[3],
    "TCGA validation": COLOURS[5],
    "GTEx": COLOURS[7],
}
NMD_EFFICIENCY_CMAP = LinearSegmentedColormap.from_list(
    "nmd_efficiency", EVADING_2_TRIGGERING_COLOUR_GRAD
)
COMPONENTS = {
    "EJC / penultimate-exon": "nmd_shape_ejc",
    "Start-proximal": "nmd_shape_start_proximal",
    "Long exon": "nmd_shape_long_exon",
    "Context": "nmd_shape_context",
}


def calculate_metrics(observed: pd.Series, predicted: pd.Series) -> Dict[str, float]:
    """Calculate Spearman rho and SSE/SST R2."""
    observed_values = observed.to_numpy(dtype=float)
    predicted_values = predicted.to_numpy(dtype=float)
    sse = float(np.sum((observed_values - predicted_values) ** 2))
    sst = float(np.sum((observed_values - observed_values.mean()) ** 2))
    return {
        "n": len(observed_values),
        "spearman_rho": float(spearmanr(observed_values, predicted_values).statistic),
        "r_squared": float(1 - sse / sst) if sst else np.nan,
    }


def sigmoid(values: np.ndarray) -> np.ndarray:
    """Evaluate a numerically stable logistic sigmoid."""
    return 1 / (1 + np.exp(-np.clip(values, -500, 500)))


def load_predictions() -> Dict[str, pd.DataFrame]:
    """Load prediction tables produced by the NMDetective-Shape analysis."""
    return {
        "train": pd.read_csv(ANALYSIS_DIR / "train_predictions.csv"),
        "validation": pd.read_csv(ANALYSIS_DIR / "validation_predictions.csv"),
        "test_GTex": pd.read_csv(ANALYSIS_DIR / "test_GTex_predictions.csv"),
    }


def score_ai_with_provenance_check(predictions: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Score held-out rows with AI after proving their sequence-row identity."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = setup_model(TrainerConfig(), device)
    load_model(model, AI_MODEL_PATH, device=device)
    ai_rows = []

    for source in ("somatic", "germline", "GTEx"):
        metadata = pd.read_csv(SOURCE_PATHS[source])
        with open(SEQUENCE_PATHS[source], "rb") as handle:
            sequences = pickle.load(handle)
        if len(metadata) != len(sequences):
            raise ValueError(f"{source}: metadata and sequence pickle row counts differ")
        evaluation_mask = (
            np.ones(len(metadata), dtype=bool)
            if source == "GTEx"
            else metadata["chr"].isin(VAL_CHRS).to_numpy()
        )
        evaluation_metadata = metadata.loc[evaluation_mask].copy().reset_index(drop=True)
        evaluation_sequences = [
            sequence for sequence, include in zip(sequences, evaluation_mask) if include
        ]
        review_rows = pd.concat(
            [
                predictions["validation"].loc[predictions["validation"]["source"].eq(source)],
                predictions["test_GTex"].loc[predictions["test_GTex"]["source"].eq(source)],
            ],
            ignore_index=True,
        )
        matched = review_rows.merge(
            evaluation_metadata[VARIANT_KEY + [TARGET_COLUMN]],
            on=VARIANT_KEY,
            how="inner",
            suffixes=("_review", "_sequence"),
            validate="one_to_one",
        )
        if len(matched) != len(review_rows) or len(matched) != len(evaluation_metadata):
            raise ValueError(f"{source}: review and sequence data do not share identical variants")
        if not np.allclose(
            matched[f"{TARGET_COLUMN}_review"], matched[f"{TARGET_COLUMN}_sequence"]
        ):
            raise ValueError(f"{source}: review and sequence data have different target values")
        ai_prediction = predict_nmdetective_ai(
            evaluation_metadata.rename(columns={TARGET_COLUMN: "NMD"}),
            evaluation_sequences,
            model,
            device,
        )
        if len(ai_prediction) != len(evaluation_metadata):
            raise ValueError(f"{source}: AI prediction count does not match sequence data")
        ai_rows.append(
            evaluation_metadata[VARIANT_KEY].assign(
                source=source,
                nmdetective_ai_prediction=ai_prediction,
            )
        )
    return pd.concat(ai_rows, ignore_index=True)


def attach_ai_predictions(predictions: Dict[str, pd.DataFrame], ai_predictions: pd.DataFrame) -> pd.DataFrame:
    """Attach AI predictions to the held-out NMDetective-Shape rows."""
    held_out = pd.concat(
        [predictions["validation"], predictions["test_GTex"]], ignore_index=True
    )
    held_out = held_out.merge(
        ai_predictions,
        on=["source", *VARIANT_KEY],
        how="left",
        validate="one_to_one",
    )
    if held_out["nmdetective_ai_prediction"].isna().any():
        raise ValueError(
            "A held-out NMDetective-Shape row has no matching NMDetectiveAI prediction"
        )
    return held_out


def summary_bar_metrics(
    predictions: Dict[str, pd.DataFrame], held_out: pd.DataFrame
) -> pd.DataFrame:
    """Calculate matched-cohort metrics for the Fig. 1c-style comparison."""
    evaluation_rows = (
        ("TCGA validation set", "validation", ("somatic", "germline")),
        ("GTEx", "test_GTex", ("GTEx",)),
    )
    metrics = []
    for dataset, split_name, sources in evaluation_rows:
        model_table = predictions[split_name].loc[
            predictions[split_name]["source"].isin(sources)
        ]
        ai_table = held_out.loc[held_out["source"].isin(sources)]
        for model_name, table, prediction_column in (
            ("NMDetective-B", model_table, "nmdetective_b_prediction"),
            ("NMDetective-AI", ai_table, "nmdetective_ai_prediction"),
            (
                "NMDetective-Shape Tree",
                model_table,
                "nmd_shape_tree_prediction",
            ),
            (
                "NMDetective-Shape without half-life",
                model_table,
                "nmd_shape_without_half_life_prediction",
            ),
            ("NMDetective-Shape", model_table, "nmd_shape_prediction"),
        ):
            metrics.append({
                "dataset": dataset,
                "model": model_name,
                **calculate_metrics(table[TARGET_COLUMN], table[prediction_column]),
            })
    return pd.DataFrame(metrics)


def component_contribution_summary(predictions: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Summarize the signed per-variant contribution of each model component."""
    rows = []
    for dataset, split_name in (
        ("TCGA validation", "validation"),
        ("GTEx", "test_GTex"),
    ):
        table = predictions[split_name]
        for component, column in COMPONENTS.items():
            values = table[column].to_numpy(dtype=float)
            quantiles = np.quantile(values, [0.05, 0.25, 0.5, 0.75, 0.95])
            rows.append({
                "dataset": dataset,
                "component": component,
                "n": len(values),
                "q05": quantiles[0],
                "q25": quantiles[1],
                "median": quantiles[2],
                "q75": quantiles[3],
                "q95": quantiles[4],
                "mean_absolute_contribution": np.abs(values).mean(),
                "fraction_nonzero": np.mean(np.abs(values) > 1e-8),
            })
    return pd.DataFrame(rows)


def component_ablation_metrics(predictions: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Measure held-out performance loss after setting one fitted component to zero."""
    rows = []
    for dataset, split_name in (
        ("TCGA validation", "validation"),
        ("GTEx", "test_GTex"),
    ):
        table = predictions[split_name]
        full = calculate_metrics(table[TARGET_COLUMN], table["nmd_shape_prediction"])
        for component, column in COMPONENTS.items():
            ablated_prediction = table["nmd_shape_prediction"] - table[column]
            ablated = calculate_metrics(table[TARGET_COLUMN], ablated_prediction)
            rows.append({
                "dataset": dataset,
                "component": component,
                "full_spearman_rho": full["spearman_rho"],
                "ablated_spearman_rho": ablated["spearman_rho"],
                "spearman_loss": full["spearman_rho"] - ablated["spearman_rho"],
                "full_r_squared": full["r_squared"],
                "ablated_r_squared": ablated["r_squared"],
                "r_squared_loss": full["r_squared"] - ablated["r_squared"],
            })
    return pd.DataFrame(rows)


def bin_means(table: pd.DataFrame, x_column: str, y_column: str, edges: np.ndarray) -> pd.DataFrame:
    """Summarize a noisy partial-residual relationship with bin means."""
    binned = table.assign(_bin=pd.cut(table[x_column], edges, include_lowest=True))
    return (
        binned.groupby("_bin", observed=True)[[x_column, y_column]]
        .mean()
        .dropna()
        .reset_index(drop=True)
    )


def plot_transition(
    axis: plt.Axes,
    tables: Iterable[Tuple[str, pd.DataFrame]],
    x_column: str,
    y_column: str,
    curve_x: np.ndarray,
    curve_y: np.ndarray,
    title: str,
    x_label: str,
    y_label: str,
    curve_label: str = "Fitted contribution",
    y_limits: Tuple[float, float] | None = None,
    x_limits: Tuple[float, float] | None = None,
) -> None:
    """Plot training points and held-out partial-residual summaries around one curve."""
    table_map = dict(tables)
    training = table_map["Training"]
    training_sample = training.sample(min(2500, len(training)), random_state=42)
    axis.scatter(
        training_sample[x_column],
        training_sample[y_column],
        color=EVALUATION_COLORS["Training"],
        alpha=0.08,
        s=7,
        linewidths=0,
        rasterized=True,
        label="Training points",
    )
    axis.plot(
        curve_x,
        curve_y,
        color=COLOURS[6],
        linewidth=2.3,
        label=curve_label,
    )
    edges = np.linspace(curve_x.min(), curve_x.max(), 18)
    metric_lines = []
    for display_name in ("Training", "TCGA validation", "GTEx"):
        table = table_map[display_name]
        in_range = table.loc[table[x_column].between(curve_x.min(), curve_x.max())]
        fitted_values = np.interp(in_range[x_column], curve_x, curve_y)
        rho = spearmanr(in_range[y_column], fitted_values).statistic
        metric_lines.append(f"{display_name}: rho={rho:.2f}")
        if display_name == "Training":
            continue
        summary = bin_means(in_range, x_column, y_column, edges)
        axis.scatter(
            summary[x_column],
            summary[y_column],
            color=EVALUATION_COLORS[display_name],
            edgecolor="white",
            linewidth=0.5,
            s=25,
            zorder=3,
            label=f"{display_name} bin means",
        )
    axis.text(
        0.03,
        0.97,
        "Partial-response rho\n" + "\n".join(metric_lines),
        transform=axis.transAxes,
        va="top",
        fontsize=7,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88},
    )
    axis.set_title(title, loc="left", fontweight="bold")
    axis.set_xlabel(x_label)
    axis.set_ylabel(y_label)
    if x_limits is not None:
        axis.set_xlim(*x_limits)
    if y_limits is not None:
        axis.set_ylim(*y_limits)
    axis.legend(frameon=False, fontsize=7, loc="lower right")


def plot_component_profiles(axis: plt.Axes, parameters: Dict) -> None:
    """Show how the structural basis functions vary over their domains."""
    axis.set_title("f  Structural component profiles", loc="left", fontweight="bold")
    axis.set_axis_off()
    profiles = (
        (
            "Start-proximal escape",
            np.linspace(0, 300, 301),
            lambda values: sigmoid(
                (parameters["start_proximal"]["midpoint_nt"] - values)
                / parameters["start_proximal"]["width_nt"]
            ),
            "Distance from start (nt)",
            [0, 100, 200, 300],
            COLOURS[5],
        ),
        (
            "EJC distance transition",
            np.linspace(25, 85, 301),
            lambda values: sigmoid(
                (values - parameters["ejc"]["midpoint_nt"])
                / parameters["ejc"]["width_nt"]
            ),
            "Distance upstream of junction (nt)",
            [25, 55, 85],
            COLOURS[0],
        ),
        (
            "Downstream-junction weight",
            np.linspace(0, 5, 301),
            lambda values: 1 - np.exp(
                -parameters["ejc"]["junction_saturation"] * values
            ),
            "Number of downstream junctions",
            [0, 1, 2, 3, 4, 5],
            COLOURS[7],
        ),
    )
    for index, (label, x_values, function, x_label, ticks, color) in enumerate(profiles):
        profile_axis = axis.inset_axes([0.12, 0.69 - index * 0.31, 0.84, 0.22])
        profile_axis.plot(x_values, function(x_values), color=color, linewidth=2)
        profile_axis.set_xlim(x_values.min(), x_values.max())
        profile_axis.set_ylim(-0.03, 1.03)
        profile_axis.set_xticks(ticks)
        profile_axis.set_yticks([0, 0.5, 1])
        profile_axis.tick_params(labelsize=7)
        profile_axis.set_title(label, loc="left", fontsize=8)
        profile_axis.set_xlabel(x_label, fontsize=7, labelpad=1)
        if index == 1:
            profile_axis.set_ylabel("Fraction of fitted amplitude", fontsize=8)


def plot_tree_hierarchy(axis: plt.Axes, parameters: Dict) -> None:
    """Show ordered routing and fitted response type for each shape-tree leaf."""
    axis.set_title("i  NMDetective-Shape Tree", loc="left", fontweight="bold")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_axis_off()
    thresholds = parameters["routing_thresholds"]
    counts = parameters["training_leaf_counts"]
    means = parameters["leaf_means"]
    start = parameters["start_sigmoid"]
    ejc = parameters["ejc_sigmoid"]
    rows = (
        (
            "1  Last coding exon?",
            f"Leaf mean = {means['last_exon_mean']:.2f}",
            "last_exon_mean",
        ),
        (
            f"2  Start distance <= {thresholds['start_threshold_nt']:.0f} nt?",
            f"Fitted sigmoid: m={start['midpoint_nt']:.1f}, s={start['width_nt']:.1f} nt",
            "start_sigmoid",
        ),
        (
            f"3  Exon length > {thresholds['long_exon_threshold_nt']:.0f} nt?",
            "Fitted length-position surface",
            "long_exon_surface",
        ),
        (
            f"4  Final-EJC distance <= {thresholds['ejc_threshold_nt']:.0f} nt?",
            f"Fitted logistic: m={ejc['midpoint_nt']:.1f}, s={ejc['width_nt']:.1f} nt",
            "ejc_sigmoid",
        ),
        (
            "5  Otherwise",
            f"Leaf mean = {means['baseline_mean']:.2f}",
            "baseline_mean",
        ),
    )
    axis.text(
        0.02,
        0.94,
        "Ordered routing; the first matching rule determines the prediction",
        fontsize=8,
        va="top",
    )
    for index, (rule, response, leaf_name) in enumerate(rows):
        y_position = 0.80 - index * 0.17
        axis.text(0.02, y_position, rule, fontsize=8, va="center")
        axis.annotate(
            "",
            xy=(0.57, y_position),
            xytext=(0.45, y_position),
            arrowprops={"arrowstyle": "->", "color": COLOURS[6], "linewidth": 1},
        )
        axis.text(0.59, y_position + 0.025, response, fontsize=7.5, va="center")
        axis.text(
            0.59,
            y_position - 0.035,
            f"Training n={counts[leaf_name]:,}",
            fontsize=7,
            color=COLOURS[6],
            va="center",
        )
        if index < len(rows) - 1:
            axis.text(0.39, y_position - 0.085, "otherwise", fontsize=6.5, ha="right")


def plot_summary(
    predictions: Dict[str, pd.DataFrame],
    held_out: pd.DataFrame,
    parameters: Dict,
    bar_metrics: pd.DataFrame,
    contribution_summary: pd.DataFrame,
    ablation_metrics: pd.DataFrame,
    hinge_metrics: pd.DataFrame,
    nested_metrics: pd.DataFrame,
    component_refit_metrics: pd.DataFrame,
    tree_parameters: Dict,
) -> plt.Figure:
    """Render the NMDetective-Shape performance and interpretation panels."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
    figure = plt.figure(figsize=(18, 13), constrained_layout=True)
    grid = figure.add_gridspec(3, 3, height_ratios=(1.0, 1.05, 0.85))
    bar_axis = figure.add_subplot(grid[0, 0])
    scatter_axis = figure.add_subplot(grid[0, 1])
    start_axis = figure.add_subplot(grid[0, 2])
    ejc_axis = figure.add_subplot(grid[1, 0])
    long_exon_axis = figure.add_subplot(grid[1, 1])
    decay_axis = figure.add_subplot(grid[1, 2])
    component_axis = figure.add_subplot(grid[2, 0])
    term_axis = figure.add_subplot(grid[2, 1])
    tree_axis = figure.add_subplot(grid[2, 2])

    model_order = [
        "NMDetective-B",
        "NMDetective-AI",
        "NMDetective-Shape Tree",
        "NMDetective-Shape without half-life",
        "NMDetective-Shape",
    ]
    model_colors = {
        "NMDetective-B": NMDETECTIVE_B_COLOR,
        "NMDetective-AI": NMDETECTIVE_AI_COLOR,
        "NMDetective-Shape Tree": COLOURS[7],
        "NMDetective-Shape without half-life": COLOURS[4],
        "NMDetective-Shape": COLOURS[0],
    }
    datasets = bar_metrics["dataset"].drop_duplicates().tolist()
    positions = np.arange(len(datasets))
    width = 0.15
    for model_index, model_name in enumerate(model_order):
        metrics = (
            bar_metrics.loc[bar_metrics["model"].eq(model_name)]
            .set_index("dataset")
            .loc[datasets]
        )
        x_positions = positions + (model_index - 2) * width
        bar_axis.bar(
            x_positions,
            metrics["r_squared"],
            width,
            color=model_colors[model_name],
            alpha=0.6,
        )
        bar_axis.bar(
            x_positions,
            metrics["spearman_rho"] - metrics["r_squared"],
            width,
            bottom=metrics["r_squared"],
            color=model_colors[model_name],
            label=model_name,
        )
        for x_position, rho, r_squared in zip(
            x_positions, metrics["spearman_rho"], metrics["r_squared"]
        ):
            bar_axis.text(x_position, rho + 0.02, f"{rho:.2f}", ha="center", va="bottom", fontsize=7)
            bar_axis.text(
                x_position,
                r_squared / 2,
                f"{r_squared:.2f}",
                ha="center",
                va="center",
                fontsize=6.5,
            )
    bar_axis.set_xticks(positions)
    bar_axis.set_xticklabels(datasets, fontsize=8)
    bar_axis.set_ylim(0, 0.82)
    bar_axis.set_ylabel("Spearman rho; R²")
    bar_axis.set_title("a  Held-out performance", loc="left", fontweight="bold")
    bar_axis.legend(frameon=False, fontsize=6.5, ncol=2, loc="upper right")

    for source, source_table in held_out.groupby("source", sort=False):
        rho = spearmanr(
            source_table["nmd_shape_prediction"], source_table["nmdetective_ai_prediction"]
        ).statistic
        scatter_axis.scatter(
            source_table["nmd_shape_prediction"],
            source_table["nmdetective_ai_prediction"],
            color=SOURCE_COLORS[source],
            alpha=0.45,
            s=14,
            linewidths=0,
            rasterized=True,
            label=f"{source} (rho={rho:.2f})",
        )
    limits = np.array(
        [
            held_out[["nmd_shape_prediction", "nmdetective_ai_prediction"]].min().min(),
            held_out[["nmd_shape_prediction", "nmdetective_ai_prediction"]].max().max(),
        ]
    )
    scatter_axis.plot(limits, limits, color=COLOURS[6], linewidth=1, linestyle="--")
    scatter_axis.set(xlim=limits, ylim=limits)
    scatter_axis.set_xlabel("NMDetective-Shape prediction")
    scatter_axis.set_ylabel("NMDetectiveAI prediction")
    scatter_axis.set_title("b  Prediction agreement by source", loc="left", fontweight="bold")
    scatter_axis.legend(frameon=False, fontsize=7, loc="upper left")

    linear = parameters["linear"]
    start = parameters["start_proximal"]
    start_x = np.linspace(0, 300, 300)
    start_coefficients = {
        name[len("start_proximal_"):]: value
        for name, value in linear.items()
        if name.startswith("start_proximal_")
    }
    if "escape" in start_coefficients:
        mean_start_coefficient = start_coefficients["escape"]
        start_curve_label = "Fitted contribution"
        start_explanation = (
            "Observed values after subtracting all other components\n"
            "Line: fitted start-proximal contribution"
        )
    else:
        training_clusters = pd.to_numeric(
            predictions["train"]["nmd_shape_start_cluster"], errors="coerce"
        )
        row_coefficients = training_clusters.map(
            {cluster: start_coefficients[f"cluster_{cluster}"] for cluster in (1, 2, 3)}
        ).fillna(start_coefficients["unassigned"])
        mean_start_coefficient = float(row_coefficients.mean())
        start_curve_label = "Mean fitted contribution"
        start_explanation = (
            "Observed values after subtracting all other components\n"
            "Line: cohort-average cluster-specific contribution"
        )
    start_contribution = mean_start_coefficient * sigmoid(
        (start["midpoint_nt"] - start_x) / start["width_nt"]
    )
    start_tables = []
    for display_name, split_name in (("Training", "train"), ("TCGA validation", "validation"), ("GTEx", "test_GTex")):
        table = predictions[split_name].copy()
        term = table["nmd_shape_start_proximal"]
        table["partial_response"] = table[TARGET_COLUMN] - table["nmd_shape_prediction"] + term
        start_tables.append((display_name, table))
    plot_transition(
        start_axis,
        start_tables,
        "gencode_v26_distance_from_translation_start_nt",
        "partial_response",
        start_x,
        start_contribution,
        "c  Start-proximal transition",
        "Distance from coding start (nt)",
        "Component-adjusted normalized NMD efficiency",
        curve_label=start_curve_label,
        x_limits=(0, 300),
    )
    start_axis.text(
        0.03,
        0.05,
        start_explanation,
        transform=start_axis.transAxes,
        fontsize=7,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88},
    )

    ejc = parameters["ejc"]
    ejc_x = np.linspace(-100, -25, 300)
    junction_effect = 1 - np.exp(-ejc["junction_saturation"])
    ejc_curve = (
        ejc["amplitude"]
        * sigmoid((-ejc_x - ejc["midpoint_nt"]) / ejc["width_nt"])
        * junction_effect
    )
    ejc_tables = []
    for display_name, split_name in (("Training", "train"), ("TCGA validation", "validation"), ("GTEx", "test_GTex")):
        table = predictions[split_name].loc[
            predictions[split_name]["gencode_v26_downstream_coding_junction_count"].eq(1)
        ].copy()
        table["position_relative_to_junction_nt"] = -table[
            "gencode_v26_distance_to_final_exon_exon_junction_nt"
        ]
        table["partial_response"] = (
            table[TARGET_COLUMN] - table["nmd_shape_prediction"] + table["nmd_shape_ejc"]
        )
        ejc_tables.append((display_name, table))
    plot_transition(
        ejc_axis,
        ejc_tables,
        "position_relative_to_junction_nt",
        "partial_response",
        ejc_x,
        ejc_curve,
        "d  EJC / penultimate-exon transition",
        "PTC position relative to junction (nt)",
        "Component-adjusted normalized NMD efficiency",
        x_limits=(-100, -25),
    )
    ejc_axis.axvline(-ejc["midpoint_nt"], color=COLOURS[6], linewidth=0.8, linestyle=":")
    ejc_axis.text(
        0.03,
        0.05,
        f"Fitted midpoint: -{ejc['midpoint_nt']:.1f} nt\nObserved values adjusted for other components",
        transform=ejc_axis.transAxes,
        fontsize=7,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88},
    )

    exon_lengths = np.geomspace(50, 10000, 150)
    relative_positions = np.linspace(0, 1, 150)
    position_grid, length_grid = np.meshgrid(relative_positions, exon_lengths)
    distance_to_3prime_grid = (1 - position_grid) * (length_grid - 1)
    long_exon_gate = sigmoid((length_grid - 400) / 75)
    long_surface = (
        linear["long_exon_gate"] * long_exon_gate
        + linear["long_exon_log_excess_length"]
        * long_exon_gate
        * np.log1p(np.maximum(length_grid - 400, 0) / 400)
        + linear["long_exon_attenuated_position"]
        * long_exon_gate
        * position_grid
        / (1 + np.maximum(length_grid - 500, 0) / 1000)
        + linear["long_exon_terminal_500nt"]
        * sigmoid((length_grid - parameters["long_exon_hinge_nt"]) / 150)
        * sigmoid((500 - distance_to_3prime_grid) / 75)
    )
    long_surface_limit = float(np.abs(long_surface).max())
    surface = long_exon_axis.pcolormesh(
        position_grid,
        length_grid,
        long_surface,
        shading="auto",
        cmap=NMD_EFFICIENCY_CMAP,
        norm=TwoSlopeNorm(
            vcenter=0,
            vmin=-long_surface_limit,
            vmax=long_surface_limit,
        ),
    )
    training = predictions["train"].copy()
    training["relative_exon_position"] = (
        training["gencode_v26_distance_to_exon_5prime_end_nt"]
        / (training["gencode_v26_containing_transcript_exon_length_nt"] - 1).clip(lower=1)
    )
    training = training.loc[
        training["gencode_v26_containing_transcript_exon_length_nt"].between(50, 10000)
        & training["gencode_v26_coding_exon_number_from_5prime"].gt(1)
        & training["gencode_v26_coding_exon_number_from_3prime"].gt(2)
    ]
    training_sample = training.sample(min(3500, len(training)), random_state=42)
    long_exon_axis.scatter(
        training_sample["relative_exon_position"],
        training_sample["gencode_v26_containing_transcript_exon_length_nt"],
        color=COLOURS[6],
        alpha=0.06,
        s=5,
        linewidths=0,
        rasterized=True,
    )
    long_exon_axis.axhline(
        parameters["long_exon_hinge_nt"], color=COLOURS[6], linewidth=1, linestyle="--"
    )
    long_exon_axis.set_yscale("log")
    long_exon_axis.yaxis.set_major_locator(
        FixedLocator([100, 200, 500, 1000, 2000, 5000, 10000])
    )
    long_exon_axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:g}"))
    long_exon_axis.set_xlabel("Relative PTC position within exon")
    long_exon_axis.set_ylabel("Containing exon length (kb)")
    long_exon_axis.set_title("e  Internal long-exon contribution surface", loc="left", fontweight="bold")
    long_exon_axis.text(
        0.02,
        0.04,
        "Color: additive predicted change relative to no long-exon effect\nDots: TCGA training-data support\nDashed line: onset of the very-long-exon terminal term",
        transform=long_exon_axis.transAxes,
        fontsize=8,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88},
    )
    colorbar = figure.colorbar(surface, ax=long_exon_axis, pad=0.01)
    colorbar.set_label("Predicted change in normalized NMD efficiency")

    plot_component_profiles(decay_axis, parameters)

    dataset_styles = {
        "TCGA validation": (COLOURS[5], -0.12),
        "GTEx": (COLOURS[7], 0.12),
    }
    component_order = ["EJC / penultimate-exon", "Start-proximal", "Long exon", "Context"]
    component_labels = ["EJC /\npenultimate-exon", "Start-proximal", "Long exon", "Context"]
    component_positions = np.arange(len(component_order))
    bar_height = 0.32
    for dataset, split_name in (("TCGA validation", "validation"), ("GTEx", "test_GTex")):
        color, offset = dataset_styles[dataset]
        summary = component_refit_metrics.loc[
            component_refit_metrics["split"].eq(split_name)
        ].set_index("component").loc[component_order]
        component_axis.barh(
            component_positions + offset,
            summary["r_squared_gain"],
            height=bar_height,
            color=color,
            label=dataset,
        )
    component_axis.axvline(0, color=COLOURS[6], linewidth=0.8)
    component_axis.set_yticks(component_positions)
    component_axis.set_yticklabels(component_labels, fontsize=8)
    component_axis.invert_yaxis()
    component_axis.set_xlabel("Held-out R² gain")
    component_axis.set_title(
        "g  Whole-component gain after refitting", loc="left", fontweight="bold"
    )
    component_axis.legend(frameon=False, fontsize=7, loc="lower right")

    term_order = [
        "mRNA half-life",
        "Distance to canonical stop",
        "Downstream-junction count weighting",
        "Stop-codon identity",
    ]
    term_labels = [
        "mRNA half-life",
        "Stop distance",
        "Junction-count\nweighting",
        "Stop identity",
    ]
    term_positions = np.arange(len(term_order))
    for dataset, split_name in (("TCGA validation", "validation"), ("GTEx", "test_GTex")):
        color, offset = dataset_styles[dataset]
        summary = nested_metrics.loc[
            nested_metrics["split"].eq(split_name)
            & nested_metrics["term"].isin(term_order)
        ].set_index("term").loc[term_order]
        term_axis.barh(
            term_positions + offset,
            summary["r_squared_gain_from_term"],
            height=0.22,
            color=color,
            label=dataset,
        )
    term_axis.axvline(0, color=COLOURS[6], linewidth=0.8, linestyle=":")
    term_axis.set_yticks(term_positions)
    term_axis.set_yticklabels(term_labels, fontsize=8)
    term_axis.invert_yaxis()
    term_axis.set_xlabel("Held-out R² gain")
    term_axis.set_title(
        "h  Within-component term gain after refitting", loc="left", fontweight="bold"
    )
    term_axis.legend(frameon=False, fontsize=7, loc="lower right")

    plot_tree_hierarchy(tree_axis, tree_parameters)

    return figure


def _parameter_table(parameters: Dict) -> pd.DataFrame:
    """Flatten fitted parameter groups for the source-data workbook."""
    rows = []
    for group, values in parameters.items():
        if isinstance(values, dict):
            rows.extend(
                {"group": group, "parameter": name, "value": value}
                for name, value in values.items()
            )
        else:
            rows.append({"group": "model", "parameter": group, "value": values})
    return pd.DataFrame(rows)


def _prediction_source_data(predictions: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Collect model values needed to reproduce the structural panels."""
    columns = [
        *VARIANT_KEY,
        "source",
        TARGET_COLUMN,
        "nmd_shape_prediction",
        "nmd_shape_tree_prediction",
        "nmd_shape_tree_leaf",
        "nmd_shape_ejc",
        "nmd_shape_regional",
        "nmd_shape_start_proximal",
        "nmd_shape_long_exon",
        "nmd_shape_context",
        "gencode_v26_distance_from_translation_start_nt",
        "gencode_v26_distance_to_final_exon_exon_junction_nt",
        "gencode_v26_downstream_coding_junction_count",
        "gencode_v26_containing_transcript_exon_length_nt",
        "gencode_v26_distance_to_exon_5prime_end_nt",
        "gencode_v26_distance_to_exon_3prime_end_nt",
        "gencode_v26_coding_exon_number_from_5prime",
        "gencode_v26_coding_exon_number_from_3prime",
    ]
    return pd.concat(
        [table[columns].assign(split=split) for split, table in predictions.items()],
        ignore_index=True,
    )


def _write_source_data(
    source_data_path: Path,
    predictions: Dict[str, pd.DataFrame],
    held_out: pd.DataFrame,
    bar_metrics: pd.DataFrame,
    parameters: Dict,
    contribution_summary: pd.DataFrame,
    ablation_metrics: pd.DataFrame,
    hinge_metrics: pd.DataFrame,
    nested_metrics: pd.DataFrame,
    component_refit_metrics: pd.DataFrame,
    tree_parameters: Dict,
    tree_threshold_metrics: pd.DataFrame,
) -> None:
    """Write the data underlying all panels to one workbook."""
    agreement_columns = [
        *VARIANT_KEY,
        "source",
        TARGET_COLUMN,
        "nmd_shape_prediction",
        "nmdetective_ai_prediction",
    ]
    with pd.ExcelWriter(source_data_path, engine="openpyxl") as writer:
        bar_metrics.to_excel(writer, sheet_name="performance", index=False)
        held_out[agreement_columns].to_excel(
            writer, sheet_name="prediction_agreement", index=False
        )
        _prediction_source_data(predictions).to_excel(
            writer, sheet_name="model_predictions", index=False
        )
        _parameter_table(parameters).to_excel(
            writer, sheet_name="fitted_parameters", index=False
        )
        _parameter_table(tree_parameters).to_excel(
            writer, sheet_name="tree_parameters", index=False
        )
        contribution_summary.to_excel(
            writer, sheet_name="component_contributions", index=False
        )
        ablation_metrics.to_excel(
            writer, sheet_name="component_ablation", index=False
        )
        hinge_metrics.to_excel(writer, sheet_name="hinge_performance", index=False)
        tree_threshold_metrics.to_excel(
            writer, sheet_name="tree_thresholds", index=False
        )
        nested_metrics.to_excel(writer, sheet_name="term_refit_gain", index=False)
        component_refit_metrics.to_excel(
            writer, sheet_name="component_refit_gain", index=False
        )


def main(
    figure_label: str | None = None,
    figure_number: str | None = None,
    regenerate: bool = False,
) -> None:
    """Generate the supplementary NMDetective-Shape summary and source data."""
    paths = get_paths(
        SCRIPT_NAME,
        figure_label=figure_label,
        figure_number=figure_number,
        source_data_ext=".xlsx",
    )
    predictions = load_predictions()
    with open(ANALYSIS_DIR / "fitted_parameters.json") as handle:
        parameters = json.load(handle)
    with open(ANALYSIS_DIR / "tree_fitted_parameters.json") as handle:
        tree_parameters = json.load(handle)
    contribution_summary = component_contribution_summary(predictions)
    ablation_metrics = component_ablation_metrics(predictions)
    hinge_metrics = pd.read_csv(ANALYSIS_DIR / "long_exon_hinge_trials.csv")
    nested_metrics = pd.read_csv(ANALYSIS_DIR / "nested_component_trials.csv")
    component_refit_metrics = pd.read_csv(
        ANALYSIS_DIR / "component_refit_trials.csv"
    )
    tree_threshold_metrics = pd.read_csv(
        ANALYSIS_DIR / "tree_threshold_trials.csv"
    )
    use_cached_source_data = paths.source_data.exists() and not regenerate
    if use_cached_source_data:
        bar_metrics = pd.read_excel(paths.source_data, sheet_name="performance")
        held_out = pd.read_excel(paths.source_data, sheet_name="prediction_agreement")
        use_cached_source_data = "NMDetective-Shape Tree" in set(bar_metrics["model"])
    if not use_cached_source_data:
        ai_predictions = score_ai_with_provenance_check(predictions)
        held_out = attach_ai_predictions(predictions, ai_predictions)
        bar_metrics = summary_bar_metrics(predictions, held_out)
        _write_source_data(
            paths.source_data,
            predictions,
            held_out,
            bar_metrics,
            parameters,
            contribution_summary,
            ablation_metrics,
            hinge_metrics,
            nested_metrics,
            component_refit_metrics,
            tree_parameters,
            tree_threshold_metrics,
        )
    figure = plot_summary(
        predictions,
        held_out,
        parameters,
        bar_metrics,
        contribution_summary,
        ablation_metrics,
        hinge_metrics,
        nested_metrics,
        component_refit_metrics,
        tree_parameters,
    )
    figure.savefig(paths.figure_png, dpi=300, bbox_inches="tight")
    figure.savefig(paths.figure_pdf, bbox_inches="tight")
    plt.close(figure)
    logger.success(f"Saved NMDetective-Shape summary to {paths.figure_png}")


if __name__ == "__main__":
    main()