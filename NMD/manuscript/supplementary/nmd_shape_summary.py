"""Create the five-panel supplementary NMDetective-Shape summary figure."""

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
            ("NMDetective-Shape", model_table, "nmd_shape_prediction"),
        ):
            metrics.append({
                "dataset": dataset,
                "model": model_name,
                **calculate_metrics(table[TARGET_COLUMN], table[prediction_column]),
            })
    return pd.DataFrame(metrics)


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


def plot_summary(
    predictions: Dict[str, pd.DataFrame],
    held_out: pd.DataFrame,
    parameters: Dict,
    bar_metrics: pd.DataFrame,
) -> plt.Figure:
    """Render the five-panel NMDetective-Shape summary figure."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
    figure = plt.figure(figsize=(15, 13), constrained_layout=True)
    grid = figure.add_gridspec(3, 2, height_ratios=(1.0, 1.0, 1.15))
    bar_axis = figure.add_subplot(grid[0, 0])
    scatter_axis = figure.add_subplot(grid[0, 1])
    start_axis = figure.add_subplot(grid[1, 0])
    ejc_axis = figure.add_subplot(grid[1, 1])
    long_exon_axis = figure.add_subplot(grid[2, :])

    model_order = ["NMDetective-B", "NMDetective-AI", "NMDetective-Shape"]
    model_colors = {
        "NMDetective-B": NMDETECTIVE_B_COLOR,
        "NMDetective-AI": NMDETECTIVE_AI_COLOR,
        "NMDetective-Shape": COLOURS[0],
    }
    datasets = bar_metrics["dataset"].drop_duplicates().tolist()
    positions = np.arange(len(datasets))
    width = 0.22
    for model_index, model_name in enumerate(model_order):
        metrics = (
            bar_metrics.loc[bar_metrics["model"].eq(model_name)]
            .set_index("dataset")
            .loc[datasets]
        )
        x_positions = positions + (model_index - 1) * width
        bar_axis.bar(
            x_positions,
            metrics["spearman_rho"],
            width,
            color=model_colors[model_name],
            label=model_name,
        )
        for x_position, rho in zip(x_positions, metrics["spearman_rho"]):
            bar_axis.text(x_position, rho + 0.02, f"{rho:.2f}", ha="center", va="bottom", fontsize=7)
    bar_axis.set_xticks(positions)
    bar_axis.set_xticklabels(datasets, fontsize=8)
    bar_axis.set_ylim(0, 0.82)
    bar_axis.set_ylabel("Spearman rho")
    bar_axis.set_title("a  Held-out performance", loc="left", fontweight="bold")
    bar_axis.legend(frameon=False, fontsize=7, ncol=2, loc="upper right")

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
        "d  Penultimate-exon transition",
        "PTC position relative to junction (nt)",
        "Component-adjusted normalized NMD efficiency",
        x_limits=(-100, -25),
    )
    ejc_axis.axvline(-ejc["midpoint_nt"], color=COLOURS[6], linewidth=0.8, linestyle=":")
    ejc_axis.text(
        0.03,
        0.05,
        f"Fixed midpoint: -{ejc['midpoint_nt']:.0f} nt\nObserved values adjusted for other components",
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
        "nmd_shape_ejc",
        "nmd_shape_start_proximal",
        "nmd_shape_long_exon",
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
) -> None:
    """Write the data underlying all five panels to one workbook."""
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
    if paths.source_data.exists() and not regenerate:
        bar_metrics = pd.read_excel(paths.source_data, sheet_name="performance")
        held_out = pd.read_excel(paths.source_data, sheet_name="prediction_agreement")
    else:
        ai_predictions = score_ai_with_provenance_check(predictions)
        held_out = attach_ai_predictions(predictions, ai_predictions)
        bar_metrics = summary_bar_metrics(predictions, held_out)
        _write_source_data(
            paths.source_data,
            predictions,
            held_out,
            bar_metrics,
            parameters,
        )
    figure = plot_summary(predictions, held_out, parameters, bar_metrics)
    figure.savefig(paths.figure_png, dpi=300, bbox_inches="tight")
    figure.savefig(paths.figure_pdf, bbox_inches="tight")
    plt.close(figure)
    logger.success(f"Saved NMDetective-Shape summary to {paths.figure_png}")


if __name__ == "__main__":
    main()