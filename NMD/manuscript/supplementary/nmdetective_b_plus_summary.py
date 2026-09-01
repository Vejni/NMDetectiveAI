"""Create the supplementary NMDetective-B+ summary figure."""

import json
import pickle
from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from loguru import logger
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import FixedLocator, FuncFormatter
from scipy.stats import spearmanr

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


SCRIPT_NAME = "nmdetective_b_plus_summary"
ANALYSIS_DIR = TABLES_DIR / "analysis" / "nmdetective_b_plus"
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
B_PLUS_COLOR = COLOURS[7]
EVALUATION_COLORS = {
    "TCGA validation": COLOURS[5],
    "GTEx": COLOURS[7],
}
ABLATION_COLORS = {
    "TCGA validation": COLOURS[5],
    "GTEx": COLOURS[0],
}
NMD_EFFICIENCY_CMAP = LinearSegmentedColormap.from_list(
    "nmd_efficiency", EVADING_2_TRIGGERING_COLOUR_GRAD
)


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


def sigmoid(values: np.ndarray) -> np.ndarray:
    """Evaluate a numerically stable logistic sigmoid."""
    return 1.0 / (1.0 + np.exp(-np.clip(values, -500.0, 500.0)))


def load_predictions() -> Dict[str, pd.DataFrame]:
    """Load genomic prediction tables produced by the B+ analysis."""
    return {
        split: pd.read_csv(ANALYSIS_DIR / f"{split}_predictions.csv")
        for split in ("train", "validation", "test_GTex")
    }


def score_ai_with_provenance_check(
    predictions: Dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Score held-out rows with AI after verifying sequence-row identity."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = setup_model(TrainerConfig(), device)
    load_model(model, AI_MODEL_PATH, device=device)
    rows = []
    for source in ("somatic", "germline", "GTEx"):
        metadata = pd.read_csv(SOURCE_PATHS[source])
        with open(SEQUENCE_PATHS[source], "rb") as handle:
            sequences = pickle.load(handle)
        evaluation_mask = (
            np.ones(len(metadata), dtype=bool)
            if source == "GTEx"
            else metadata["chr"].isin(VAL_CHRS).to_numpy()
        )
        evaluation_metadata = metadata.loc[evaluation_mask].reset_index(drop=True)
        evaluation_sequences = [
            sequence for sequence, include in zip(sequences, evaluation_mask) if include
        ]
        expected = pd.concat(
            [
                predictions["validation"].loc[
                    predictions["validation"]["source"].eq(source)
                ],
                predictions["test_GTex"].loc[
                    predictions["test_GTex"]["source"].eq(source)
                ],
            ],
            ignore_index=True,
        )
        matched = expected.merge(
            evaluation_metadata[VARIANT_KEY + [TARGET_COLUMN]],
            on=VARIANT_KEY,
            validate="one_to_one",
            suffixes=("_analysis", "_sequence"),
        )
        if len(matched) != len(expected) or len(matched) != len(evaluation_metadata):
            raise ValueError(f"{source}: genomic and sequence rows do not match")
        ai_prediction = predict_nmdetective_ai(
            evaluation_metadata.rename(columns={TARGET_COLUMN: "NMD"}),
            evaluation_sequences,
            model,
            device,
        )
        rows.append(
            evaluation_metadata[VARIANT_KEY].assign(
                source=source,
                nmdetective_ai_prediction=ai_prediction,
            )
        )
    return pd.concat(rows, ignore_index=True)


def attach_ai_predictions(
    predictions: Dict[str, pd.DataFrame], ai_predictions: pd.DataFrame
) -> pd.DataFrame:
    """Attach AI predictions to the held-out genomic rows."""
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
        raise ValueError("A held-out row has no matching NMDetectiveAI prediction")
    return held_out


def genomic_metrics(
    predictions: Dict[str, pd.DataFrame], held_out: pd.DataFrame
) -> pd.DataFrame:
    """Calculate matched held-out metrics for B, B+, and NMDetectiveAI."""
    rows = []
    for dataset, split_name, sources in (
        ("TCGA validation", "validation", ("somatic", "germline")),
        ("GTEx", "test_GTex", ("GTEx",)),
    ):
        table = predictions[split_name]
        ai_table = held_out.loc[held_out["source"].isin(sources)]
        for model, model_table, column in (
            ("NMDetective-B", table, "nmdetective_b_prediction"),
            ("NMDetective-B+", table, "nmdetective_b_plus_prediction"),
            ("NMDetectiveAI", ai_table, "nmdetective_ai_prediction"),
        ):
            rows.append({
                "dataset": dataset,
                "model": model,
                **calculate_metrics(model_table[TARGET_COLUMN], model_table[column]),
            })
    return pd.DataFrame(rows)


def plot_tree(axis: plt.Axes, parameters: Dict) -> None:
    """Draw the ordered NMDetective-B+ decision tree."""
    axis.set_title("a  NMDetective-B+ decision tree", loc="left", fontweight="bold")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_axis_off()
    thresholds = parameters["routing_thresholds"]
    counts = parameters["training_leaf_counts"]
    rows = (
        ("Last coding exon?", "Mean", "last_exon_mean"),
        (f"Start distance <= {thresholds['start_threshold_nt']:.0f} nt?", "Sigmoid", "start_sigmoid"),
        (f"Exon length > {thresholds['long_exon_threshold_nt']:.0f} nt?", "Surface", "long_exon_surface"),
        (f"Final-EJC distance <= {thresholds['ejc_threshold_nt']:.0f} nt?", "Logistic", "ejc_sigmoid"),
        ("Otherwise", "Mean", "baseline_mean"),
    )
    for index, (rule, response, leaf) in enumerate(rows):
        y_position = 0.88 - index * 0.18
        axis.text(
            0.03,
            y_position,
            f"{index + 1}",
            ha="center",
            va="center",
            color="white",
            fontsize=8,
            fontweight="bold",
            bbox={"boxstyle": "circle,pad=0.35", "facecolor": COLOURS[6], "edgecolor": "none"},
        )
        axis.text(0.09, y_position, rule, va="center", fontsize=8)
        axis.annotate(
            "",
            xy=(0.63, y_position),
            xytext=(0.51, y_position),
            arrowprops={"arrowstyle": "->", "color": COLOURS[6], "linewidth": 1},
        )
        axis.text(0.65, y_position + 0.025, response, va="center", fontsize=8, fontweight="bold")
        axis.text(0.65, y_position - 0.035, f"Training n={counts[leaf]:,}", va="center", fontsize=7)
        if index < len(rows) - 1:
            axis.text(0.46, y_position - 0.09, "no", fontsize=6.5, color=COLOURS[6])


def plot_genomic_performance(axis: plt.Axes, metrics: pd.DataFrame) -> None:
    """Plot held-out genomic Spearman rho and predictive R2."""
    axis.set_title("b  Held-out genomic performance", loc="left", fontweight="bold")
    model_order = ["NMDetective-B", "NMDetective-B+", "NMDetectiveAI"]
    colors = {
        "NMDetective-B": NMDETECTIVE_B_COLOR,
        "NMDetective-B+": B_PLUS_COLOR,
        "NMDetectiveAI": NMDETECTIVE_AI_COLOR,
    }
    datasets = ["TCGA validation", "GTEx"]
    positions = np.arange(len(datasets))
    width = 0.22
    for model_index, model in enumerate(model_order):
        values = metrics.loc[metrics["model"].eq(model)].set_index("dataset").loc[datasets]
        x_positions = positions + (model_index - 1) * width
        axis.bar(x_positions, values["r_squared"], width, color=colors[model], alpha=0.55)
        axis.bar(
            x_positions,
            values["spearman_rho"] - values["r_squared"],
            width,
            bottom=values["r_squared"],
            color=colors[model],
            label=model,
        )
        for x_position, rho, r_squared in zip(
            x_positions, values["spearman_rho"], values["r_squared"]
        ):
            axis.text(x_position, rho + 0.018, f"{rho:.3f}", ha="center", fontsize=7)
            axis.text(x_position, r_squared / 2, f"{r_squared:.3f}", ha="center", va="center", fontsize=6.5)
    axis.set_xticks(positions, datasets)
    axis.set_ylim(0, 0.78)
    axis.set_ylabel("Spearman rho; R²")
    axis.legend(frameon=True, fontsize=7, loc="upper right")


def plot_dms_metric(axis: plt.Axes, metrics: pd.DataFrame, metric: str, title: str) -> None:
    """Plot per-curve DMS agreement distributions for B, B+, and AI."""
    order = ["Start-proximal", "EJC / penultimate exon", "Long exon"]
    palette = {
        "NMDetective-B": NMDETECTIVE_B_COLOR,
        "NMDetective-B+": B_PLUS_COLOR,
        "NMDetectiveAI": NMDETECTIVE_AI_COLOR,
    }
    sns.boxplot(
        data=metrics,
        x="dataset",
        y=metric,
        hue="model",
        order=order,
        hue_order=list(palette),
        palette=palette,
        width=0.62,
        showfliers=False,
        ax=axis,
    )
    sns.stripplot(
        data=metrics,
        x="dataset",
        y=metric,
        hue="model",
        order=order,
        hue_order=list(palette),
        palette=palette,
        dodge=True,
        alpha=0.45,
        size=2.5,
        linewidth=0,
        ax=axis,
        legend=False,
    )
    axis.set_ylim(-0.08, 1.03)
    axis.set_xlabel("")
    counts = metrics.groupby("dataset")["cohort"].nunique()
    axis.set_xticklabels(
        [
            f"Start-proximal\n{counts['Start-proximal']} genes",
            f"Penultimate exon\n{counts['EJC / penultimate exon']} genes",
            f"Long exon\n{counts['Long exon']} libraries",
        ],
        fontsize=7.5,
    )
    axis.set_ylabel("Spearman rho" if metric == "spearman_rho" else "Shape R²")
    axis.set_title(title, loc="left", fontweight="bold")
    axis.legend(frameon=True, fontsize=7, loc="lower left")


def binned_means(table: pd.DataFrame, x_column: str, bins: np.ndarray) -> pd.DataFrame:
    """Calculate response means in fixed geometry bins."""
    return (
        table.assign(_bin=pd.cut(table[x_column], bins, include_lowest=True))
        .groupby("_bin", observed=True)[[x_column, TARGET_COLUMN]]
        .mean()
        .dropna()
        .reset_index(drop=True)
    )


def plot_sigmoid_leaf(
    axis: plt.Axes,
    predictions: Dict[str, pd.DataFrame],
    parameters: Dict,
    leaf: str,
    parameter_group: str,
    x_column: str,
    x_values: np.ndarray,
    decreasing: bool,
    title: str,
    x_label: str,
    invert_x_axis: bool = False,
) -> None:
    """Plot one fitted sigmoid leaf against genomic response summaries."""
    curve = parameters[parameter_group]
    argument = curve["midpoint_nt"] - x_values if decreasing else x_values - curve["midpoint_nt"]
    y_values = curve["intercept"] + curve["amplitude"] * sigmoid(argument / curve["width_nt"])
    training = predictions["train"].loc[
        predictions["train"]["nmdetective_b_plus_leaf"].eq(leaf)
    ]
    sample = training.sample(min(2500, len(training)), random_state=42)
    axis.scatter(sample[x_column], sample[TARGET_COLUMN], color=COLOURS[3], alpha=0.07, s=7, linewidths=0, rasterized=True)
    axis.plot(x_values, y_values, color=B_PLUS_COLOR, linewidth=2.5, label="Fitted B+ response")
    bins = np.linspace(x_values.min(), x_values.max(), 16)
    for display, split in (("TCGA validation", "validation"), ("GTEx", "test_GTex")):
        table = predictions[split].loc[
            predictions[split]["nmdetective_b_plus_leaf"].eq(leaf)
            & predictions[split][x_column].between(x_values.min(), x_values.max())
        ]
        summary = binned_means(table, x_column, bins)
        axis.scatter(
            summary[x_column],
            summary[TARGET_COLUMN],
            color=EVALUATION_COLORS[display],
            edgecolor="white",
            linewidth=0.5,
            s=25,
            label=f"{display} bin means",
            zorder=3,
        )
    axis.axvline(curve["midpoint_nt"], color=COLOURS[6], linewidth=0.8, linestyle=":")
    axis.set_xlim(x_values.min(), x_values.max())
    if invert_x_axis:
        axis.invert_xaxis()
    axis.set_xlabel(x_label)
    axis.set_ylabel("Normalized NMD efficiency")
    axis.set_title(title, loc="left", fontweight="bold")
    axis.text(
        0.03,
        0.05,
        f"Fitted midpoint={curve['midpoint_nt']:.1f} nt; scale={curve['width_nt']:.1f} nt",
        transform=axis.transAxes,
        fontsize=7,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88},
    )
    axis.legend(frameon=True, fontsize=6.5, loc="lower right")


def plot_long_exon_surface(
    axis: plt.Axes,
    figure: plt.Figure,
    predictions: Dict[str, pd.DataFrame],
    parameters: Dict,
) -> None:
    """Plot the fitted B+ long-exon response surface."""
    coefficients = parameters["long_exon_surface"]
    threshold = parameters["routing_thresholds"]["long_exon_threshold_nt"]
    exon_lengths = np.geomspace(threshold + 1, 10000, 160)
    relative_positions = np.linspace(0, 1, 160)
    position_grid, length_grid = np.meshgrid(relative_positions, exon_lengths)
    response = (
        coefficients["intercept"]
        + coefficients["log_excess_length"] * np.log1p((length_grid - threshold) / threshold)
        + coefficients["attenuated_position"]
        * position_grid
        / (1 + np.maximum(length_grid - 500, 0) / 1000)
    )
    surface = axis.pcolormesh(
        position_grid,
        length_grid,
        response,
        shading="auto",
        cmap=NMD_EFFICIENCY_CMAP,
        norm=TwoSlopeNorm(vcenter=0, vmin=min(-0.01, response.min()), vmax=max(0.01, response.max())),
    )
    training = predictions["train"].loc[
        predictions["train"]["nmdetective_b_plus_leaf"].eq("long_exon_surface")
    ].copy()
    training["relative_position"] = (
        training["gencode_v26_distance_to_exon_5prime_end_nt"]
        / (training["gencode_v26_containing_transcript_exon_length_nt"] - 1).clip(lower=1)
    )
    sample = training.loc[
        training["gencode_v26_containing_transcript_exon_length_nt"].le(10000)
    ].sample(min(2500, len(training)), random_state=42)
    axis.scatter(
        sample["relative_position"],
        sample["gencode_v26_containing_transcript_exon_length_nt"],
        color=COLOURS[6],
        alpha=0.07,
        s=5,
        linewidths=0,
        rasterized=True,
    )
    axis.set_yscale("log")
    axis.yaxis.set_major_locator(FixedLocator([500, 1000, 2000, 5000, 10000]))
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:g}"))
    axis.set_xlabel("Relative PTC position within exon")
    axis.set_ylabel("Containing exon length (kb)")
    axis.set_title("g  Fitted long-exon surface", loc="left", fontweight="bold")
    colorbar = figure.colorbar(surface, ax=axis, pad=0.01)
    colorbar.set_label("Predicted normalized NMD efficiency")


def plot_gain(
    axis: plt.Axes,
    metrics: pd.DataFrame,
    category: str,
    order: list[str],
    title: str,
    x_label: str,
) -> None:
    """Plot refit-based held-out R2 gains for rules or smooth responses."""
    positions = np.arange(len(order))
    for dataset, split, offset in (
        ("TCGA validation", "validation", -0.13),
        ("GTEx", "test_GTex", 0.13),
    ):
        values = metrics.loc[metrics["split"].eq(split)].set_index(category).loc[order]
        axis.barh(
            positions + offset,
            values["r_squared_gain"],
            height=0.25,
            color=ABLATION_COLORS[dataset],
            label=dataset,
        )
    axis.axvline(0, color=COLOURS[6], linewidth=0.8)
    axis.set_yticks(positions, [label.replace(" / ", " /\n") for label in order], fontsize=7.5)
    axis.invert_yaxis()
    axis.set_xlabel(x_label)
    axis.set_title(title, loc="left", fontweight="bold")
    axis.legend(frameon=True, fontsize=7, loc="lower right")


def plot_summary(
    predictions: Dict[str, pd.DataFrame],
    parameters: Dict,
    genomic: pd.DataFrame,
    dms: pd.DataFrame,
    rule_ablation: pd.DataFrame,
    smooth_gain: pd.DataFrame,
) -> plt.Figure:
    """Render the nine-panel NMDetective-B+ summary."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.02)
    figure = plt.figure(figsize=(18, 13), constrained_layout=True)
    grid = figure.add_gridspec(3, 3, height_ratios=(1.0, 1.05, 0.85))
    axes = [figure.add_subplot(grid[row, column]) for row in range(3) for column in range(3)]
    plot_tree(axes[0], parameters)
    plot_genomic_performance(axes[1], genomic)
    plot_dms_metric(axes[2], dms, "spearman_rho", "c  DMS rank agreement")
    plot_dms_metric(axes[3], dms, "shape_r_squared", "d  DMS response-shape agreement")
    plot_sigmoid_leaf(
        axes[4], predictions, parameters, "start_sigmoid", "start_sigmoid",
        "gencode_v26_distance_from_translation_start_nt", np.linspace(0, 250, 300), True,
        "e  Fitted start-proximal response", "Distance from translation start (nt)",
    )
    plot_sigmoid_leaf(
        axes[5], predictions, parameters, "ejc_sigmoid", "ejc_sigmoid",
        "gencode_v26_distance_to_final_exon_exon_junction_nt", np.linspace(0, 100, 300), False,
        "f  Fitted penultimate exon response", "Distance upstream of final junction (nt)", True,
    )
    plot_long_exon_surface(axes[6], figure, predictions, parameters)
    plot_gain(
        axes[7], rule_ablation, "rule",
        ["Last exon", "Start-proximal", "Long exon", "EJC / penultimate exon"],
        "h  Gain from each routing rule", "Held-out R² gain after refitting",
    )
    plot_gain(
        axes[8], smooth_gain, "leaf",
        ["Start-proximal", "Long exon", "EJC / penultimate exon"],
        "i  Gain from smooth leaf responses", "R² gain over threshold-only leaves",
    )
    return figure


def parameter_table(parameters: Dict) -> pd.DataFrame:
    """Flatten fitted parameters for source-data export."""
    rows = []
    for group, values in parameters.items():
        if isinstance(values, dict):
            rows.extend(
                {"group": group, "parameter": parameter, "value": value}
                for parameter, value in values.items()
            )
        else:
            rows.append({"group": "model", "parameter": group, "value": values})
    return pd.DataFrame(rows)


def write_source_data(
    path: Path,
    predictions: Dict[str, pd.DataFrame],
    held_out: pd.DataFrame,
    parameters: Dict,
    genomic: pd.DataFrame,
    dms_metrics: pd.DataFrame,
    dms_predictions: pd.DataFrame,
    rule_ablation: pd.DataFrame,
    smooth_gain: pd.DataFrame,
) -> None:
    """Write all Fig. S18 source data to one workbook."""
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        genomic.to_excel(writer, sheet_name="genomic_performance", index=False)
        dms_metrics.to_excel(writer, sheet_name="dms_performance", index=False)
        dms_predictions.to_excel(writer, sheet_name="dms_predictions", index=False)
        parameter_table(parameters).to_excel(writer, sheet_name="fitted_parameters", index=False)
        rule_ablation.to_excel(writer, sheet_name="rule_ablation", index=False)
        smooth_gain.to_excel(writer, sheet_name="smooth_leaf_gain", index=False)
        held_out[[*VARIANT_KEY, "source", TARGET_COLUMN, "nmdetective_b_prediction", "nmdetective_b_plus_prediction", "nmdetective_ai_prediction"]].to_excel(
            writer, sheet_name="held_out_predictions", index=False
        )
        pd.concat(
            [table.assign(split=split) for split, table in predictions.items()],
            ignore_index=True,
        ).to_excel(writer, sheet_name="genomic_predictions", index=False)


def main(
    figure_label: str | None = None,
    figure_number: str | None = None,
    regenerate: bool = False,
) -> None:
    """Generate Fig. S18 and its source-data workbook."""
    paths = get_paths(
        SCRIPT_NAME,
        figure_label=figure_label,
        figure_number=figure_number,
        source_data_ext=".xlsx",
    )
    predictions = load_predictions()
    with open(ANALYSIS_DIR / "fitted_parameters.json") as handle:
        parameters = json.load(handle)
    dms_metrics = pd.read_csv(ANALYSIS_DIR / "dms_metrics.csv")
    dms_predictions = pd.read_csv(ANALYSIS_DIR / "dms_predictions.csv")
    rule_ablation = pd.read_csv(ANALYSIS_DIR / "rule_ablation.csv")
    smooth_gain = pd.read_csv(ANALYSIS_DIR / "smooth_leaf_gain.csv")

    if paths.source_data.exists() and not regenerate:
        genomic = pd.read_excel(paths.source_data, sheet_name="genomic_performance")
    else:
        ai_predictions = score_ai_with_provenance_check(predictions)
        held_out = attach_ai_predictions(predictions, ai_predictions)
        genomic = genomic_metrics(predictions, held_out)
        write_source_data(
            paths.source_data,
            predictions,
            held_out,
            parameters,
            genomic,
            dms_metrics,
            dms_predictions,
            rule_ablation,
            smooth_gain,
        )
    figure = plot_summary(
        predictions,
        parameters,
        genomic,
        dms_metrics,
        rule_ablation,
        smooth_gain,
    )
    figure.savefig(paths.figure_png, dpi=300, bbox_inches="tight")
    figure.savefig(paths.figure_pdf, bbox_inches="tight")
    plt.close(figure)
    logger.success(f"Saved NMDetective-B+ summary to {paths.figure_png}")


if __name__ == "__main__":
    main()
