"""Rescale saved transcript-wide NMDetective-AI prediction profiles.

The module operates on saved CSVs and does not run model inference. It supports
exact MinMax scaling, robust tail-group MinMax scaling, and an adaptive robust
variant that does not force an evading-only transcript to span the full NMD
range. The resulting transcript parameters can also be applied to sparse
variant tables such as gnomAD or TCGA annotations.
"""

from math import ceil
from pathlib import Path
from typing import Optional

from genome_kit import Genome
from loguru import logger
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer

from NMD.config import GENCODE_VERSION


app = typer.Typer(add_completion=False)

METHODS = ("minmax", "robust-minmax", "adaptive-robust-minmax")
DEFAULT_TARGET_EVADING = -0.5
DEFAULT_TARGET_TRIGGERING = 0.5


def _stable_transcript_id(values: pd.Series) -> pd.Series:
    """Remove Ensembl version suffixes for joins and GenomeKit lookup."""
    return values.astype(str).str.split(".").str[0]


def _tail_size(
    n_values: int,
    tail_fraction: float,
    minimum_tail_points: int,
    maximum_tail_points: int,
) -> int:
    """Return the number of observations used for one robust extreme group."""
    if n_values < 1:
        return 0
    requested = max(minimum_tail_points, ceil(n_values * tail_fraction))
    return min(requested, maximum_tail_points, max(1, n_values // 2))


def _tail_anchor(
    values: pd.Series,
    side: str,
    tail_fraction: float,
    minimum_tail_points: int,
    maximum_tail_points: int,
) -> tuple[float, int]:
    """Estimate a robust minimum or maximum as the median of an extreme tail."""
    clean = values.dropna().sort_values()
    n_tail = _tail_size(
        len(clean),
        tail_fraction,
        minimum_tail_points,
        maximum_tail_points,
    )
    if n_tail == 0:
        return np.nan, 0
    tail = clean.iloc[:n_tail] if side == "lower" else clean.iloc[-n_tail:]
    return float(tail.median()), n_tail


def _annotate_transcript_geometry(
    frame: pd.DataFrame,
    transcript,
    position_column: str,
) -> pd.DataFrame:
    """Annotate saved transcript positions with conservative NMD anchor sets."""
    annotated = frame.copy()
    utr5_length = sum(len(interval) for interval in transcript.utr5s or [])
    cds_length = sum(len(interval) for interval in transcript.cdss)
    exon_lengths = np.array([len(exon) for exon in transcript.exons])
    exon_ends = np.cumsum(exon_lengths)
    final_junction = int(exon_ends[-2] - 1) if len(exon_ends) > 1 else -1

    transcript_positions = annotated[position_column].astype(int)
    transcript_indices = transcript_positions - 1
    cds_positions = transcript_positions - utr5_length
    exon_indices = np.searchsorted(exon_ends, transcript_indices, side="right")
    valid_exons = (exon_indices >= 0) & (exon_indices < len(exon_lengths))
    exon_length = np.full(len(annotated), np.nan)
    exon_length[valid_exons] = exon_lengths[exon_indices[valid_exons]]
    in_last_exon = transcript_indices > final_junction
    distance_to_final_junction = final_junction - (transcript_indices + 2)
    premature = (cds_positions >= 1) & (cds_positions < cds_length - 2)
    start_proximal = cds_positions <= 150
    long_exon = exon_length >= 400

    annotated["ptc_cds_position"] = cds_positions
    annotated["exon_length"] = exon_length
    annotated["distance_to_final_junction"] = distance_to_final_junction
    annotated["in_last_exon"] = in_last_exon
    annotated["evading_anchor"] = premature & in_last_exon & ~start_proximal
    annotated["triggering_anchor"] = (
        premature
        & ~in_last_exon
        & ~start_proximal
        & ~long_exon
        & (distance_to_final_junction > 55)
    )
    annotated["premature_ptc"] = premature
    return annotated


def _profile_statistics(
    group: pd.DataFrame,
    score_column: str,
    method: str,
    tail_fraction: float,
    minimum_tail_points: int,
    maximum_tail_points: int,
    minimum_triggering_points: int,
    minimum_triggering_score: float,
    minimum_triggering_span: float,
) -> dict:
    """Estimate robust profile anchors and whether full-range scaling is supported."""
    estimation_group = (
        group.loc[group["premature_ptc"].astype(bool)]
        if "premature_ptc" in group
        else group
    )
    scores = estimation_group[score_column].dropna()
    if len(scores) < 2:
        raise ValueError("Each transcript profile must contain at least two predictions")

    if method == "minmax":
        lower = float(scores.min())
        upper = float(scores.max())
        n_lower = n_upper = 1
    elif method == "robust-minmax":
        lower, n_lower = _tail_anchor(
            scores, "lower", tail_fraction, minimum_tail_points, maximum_tail_points
        )
        upper, n_upper = _tail_anchor(
            scores, "upper", tail_fraction, minimum_tail_points, maximum_tail_points
        )
    else:
        evading = (
            estimation_group.loc[
                estimation_group["evading_anchor"].astype(bool), score_column
            ]
            if "evading_anchor" in estimation_group
            else pd.Series(dtype=float)
        )
        triggering = (
            estimation_group.loc[
                estimation_group["triggering_anchor"].astype(bool), score_column
            ]
            if "triggering_anchor" in estimation_group
            else pd.Series(dtype=float)
        )
        lower_source = evading if len(evading) else scores
        lower, n_lower = _tail_anchor(
            lower_source,
            "lower",
            tail_fraction,
            minimum_tail_points,
            maximum_tail_points,
        )
        upper, n_upper = _tail_anchor(
            triggering,
            "upper",
            tail_fraction,
            minimum_tail_points,
            maximum_tail_points,
        )
        has_triggering_support = (
            len(triggering) >= minimum_triggering_points
            and np.isfinite(upper)
            and upper >= minimum_triggering_score
            and upper - lower >= minimum_triggering_span
        )
        return {
            "input_lower_anchor": lower,
            "input_upper_anchor": upper,
            "n_lower_tail": n_lower,
            "n_upper_tail": n_upper,
            "n_evading_candidates": len(evading),
            "n_triggering_candidates": len(triggering),
            "has_triggering_support": has_triggering_support,
            "observed_profile_min": float(scores.min()),
            "observed_profile_max": float(scores.max()),
        }

    return {
        "input_lower_anchor": lower,
        "input_upper_anchor": upper,
        "n_lower_tail": n_lower,
        "n_upper_tail": n_upper,
        "n_evading_candidates": np.nan,
        "n_triggering_candidates": np.nan,
        "has_triggering_support": True,
        "observed_profile_min": float(scores.min()),
        "observed_profile_max": float(scores.max()),
    }


def estimate_rescaling_parameters(
    profiles: pd.DataFrame,
    score_column: str = "prediction",
    method: str = "adaptive-robust-minmax",
    transcript_column: str = "transcript_id",
    tail_fraction: float = 0.1,
    minimum_tail_points: int = 5,
    maximum_tail_points: int = 50,
    minimum_triggering_points: int = 10,
    minimum_triggering_score: float = 0.0,
    minimum_triggering_span: float = 0.4,
    target_evading: float = DEFAULT_TARGET_EVADING,
    target_triggering: float = DEFAULT_TARGET_TRIGGERING,
    fallback_input_span: float = 1.0,
) -> pd.DataFrame:
    """Estimate one reusable affine transformation per transcript."""
    if method not in METHODS:
        raise ValueError(f"Unknown method '{method}'. Choose from {METHODS}")
    required = {score_column, transcript_column}
    missing = required.difference(profiles.columns)
    if missing:
        raise ValueError(f"Profiles are missing required columns: {sorted(missing)}")
    if not 0 < tail_fraction < 0.5:
        raise ValueError("tail_fraction must be between 0 and 0.5")
    if target_triggering <= target_evading:
        raise ValueError("target_triggering must exceed target_evading")
    if fallback_input_span <= 0:
        raise ValueError("fallback_input_span must be positive")

    working = profiles.copy()
    working["stable_transcript_id"] = _stable_transcript_id(working[transcript_column])
    rows = []
    for transcript_id, group in working.groupby("stable_transcript_id", sort=False):
        statistics = _profile_statistics(
            group,
            score_column,
            method,
            tail_fraction,
            minimum_tail_points,
            maximum_tail_points,
            minimum_triggering_points,
            minimum_triggering_score,
            minimum_triggering_span,
        )
        rows.append(
            {
                "stable_transcript_id": transcript_id,
                "transcript_id": group[transcript_column].iloc[0],
                "gene_name": group["gene_name"].iloc[0]
                if "gene_name" in group
                else np.nan,
                "n_profile_positions": len(group),
                **statistics,
            }
        )

    parameters = pd.DataFrame(rows)
    supported_spans = (
        parameters.loc[parameters["has_triggering_support"], "input_upper_anchor"]
        - parameters.loc[parameters["has_triggering_support"], "input_lower_anchor"]
    )
    supported_spans = supported_spans[supported_spans > 0]
    reference_input_span = (
        float(supported_spans.median()) if len(supported_spans) else fallback_input_span
    )
    target_span = target_triggering - target_evading

    local_spans = parameters["input_upper_anchor"] - parameters["input_lower_anchor"]
    if (local_spans.loc[parameters["has_triggering_support"]] <= 0).any():
        raise ValueError("At least one supported transcript has a non-positive anchor span")
    parameters["reference_input_span"] = reference_input_span
    parameters["target_evading"] = target_evading
    parameters["target_triggering"] = target_triggering
    parameters["rescaling_status"] = np.where(
        parameters["has_triggering_support"],
        "full_range",
        "evading_only_fixed_span",
    )
    parameters["scale"] = np.where(
        parameters["has_triggering_support"],
        target_span / local_spans,
        target_span / reference_input_span,
    )
    parameters["offset"] = target_evading - (
        parameters["scale"] * parameters["input_lower_anchor"]
    )
    parameters["method"] = method
    return parameters


def apply_rescaling_parameters(
    data: pd.DataFrame,
    parameters: pd.DataFrame,
    score_column: str,
    transcript_column: str,
    output_column: str = "prediction_rescaled",
    clip: bool = False,
) -> pd.DataFrame:
    """Apply transcript transformations to dense profiles or sparse variants."""
    transformed = data.copy()
    transformed["stable_transcript_id"] = _stable_transcript_id(
        transformed[transcript_column]
    )
    parameter_columns = [
        "stable_transcript_id",
        "scale",
        "offset",
        "rescaling_status",
        "input_lower_anchor",
        "input_upper_anchor",
        "target_evading",
        "target_triggering",
        "method",
    ]
    transformed = transformed.merge(
        parameters[parameter_columns],
        on="stable_transcript_id",
        how="left",
        validate="many_to_one",
    )
    transformed[output_column] = (
        transformed[score_column] * transformed["scale"] + transformed["offset"]
    )
    if clip:
        transformed[output_column] = transformed[output_column].clip(
            lower=transformed["target_evading"],
            upper=transformed["target_triggering"],
        )
    return transformed


def _load_profiles(input_path: Path, pattern: str) -> pd.DataFrame:
    """Load one profile CSV or concatenate a directory of profile CSVs."""
    paths = [input_path] if input_path.is_file() else sorted(input_path.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No profile CSVs found at {input_path} using {pattern}")
    frames = []
    for path in paths:
        frame = pd.read_csv(path)
        frame["source_file"] = path.name
        frames.append(frame)
    logger.info(f"Loaded {len(paths)} files and {sum(map(len, frames))} predictions")
    return pd.concat(frames, ignore_index=True)


def _add_geometry(
    profiles: pd.DataFrame,
    transcript_column: str,
    position_column: str,
    gencode_version: str,
) -> pd.DataFrame:
    """Add anchor geometry to all transcript groups using GenomeKit."""
    genome = Genome(gencode_version)
    annotated = []
    for _, group in profiles.groupby(transcript_column, sort=False):
        transcript_id = str(group[transcript_column].iloc[0]).split(".")[0]
        transcript = genome.transcripts[transcript_id]
        annotated.append(
            _annotate_transcript_geometry(group, transcript, position_column)
        )
    return pd.concat(annotated, ignore_index=True)


def _save_profile_outputs(
    transformed: pd.DataFrame,
    input_path: Path,
    output_path: Path,
) -> None:
    """Preserve per-transcript files for directory input or save one CSV."""
    if input_path.is_file():
        output_path.parent.mkdir(parents=True, exist_ok=True)
        transformed.drop(columns="source_file", errors="ignore").to_csv(
            output_path, index=False
        )
        return
    output_path.mkdir(parents=True, exist_ok=True)
    for source_file, group in transformed.groupby("source_file", sort=False):
        group.drop(columns="source_file", errors="ignore").to_csv(
            output_path / source_file, index=False
        )


def _plot_comparison(
    transformed: pd.DataFrame,
    position_column: str,
    score_column: str,
    output_column: str,
    output_path: Path,
) -> None:
    """Plot raw and rescaled profiles for one transcript."""
    if transformed["stable_transcript_id"].nunique() != 1:
        raise ValueError("Comparison plotting requires exactly one transcript")
    ordered = transformed.sort_values(position_column)
    figure, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    axes[0].plot(ordered[position_column], ordered[score_column], color="#315b7d")
    axes[1].plot(ordered[position_column], ordered[output_column], color="#9b3f3f")
    axes[0].set_ylabel("Raw prediction")
    axes[1].set_ylabel("Rescaled prediction")
    axes[1].set_xlabel("PTC transcript position (nt)")
    for axis in axes:
        axis.axhline(-0.17, color="0.55", linestyle="--", linewidth=0.8)
        axis.axhline(0.43, color="0.55", linestyle="--", linewidth=0.8)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300)
    plt.close(figure)


def _plot_method_comparison(
    transformed: pd.DataFrame,
    position_column: str,
    score_column: str,
    output_path: Path,
) -> None:
    """Plot the raw profile and all supported MinMax transformations."""
    ordered = transformed.sort_values(position_column)
    columns = [
        (score_column, "Raw prediction"),
        ("prediction_minmax", "Exact MinMax"),
        ("prediction_robust_minmax", "Robust tail MinMax"),
        ("prediction_adaptive_robust_minmax", "Adaptive robust MinMax"),
    ]
    figure, axes = plt.subplots(len(columns), 1, figsize=(9, 9), sharex=True)
    colors = ["#315b7d", "#8c4f2f", "#5d7132", "#9b3f3f"]
    for axis, (column, label), color in zip(axes, columns, colors):
        axis.plot(ordered[position_column], ordered[column], color=color)
        axis.set_ylabel(label)
        axis.axhline(-0.17, color="0.55", linestyle="--", linewidth=0.8)
        axis.axhline(0.43, color="0.55", linestyle="--", linewidth=0.8)
    axes[-1].set_xlabel("PTC transcript position (nt)")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300)
    plt.close(figure)


@app.command("profiles")
def rescale_profiles(
    input_path: Path,
    output_path: Optional[Path] = None,
    method: str = "adaptive-robust-minmax",
    pattern: str = "*_ptc_predictions.csv",
    score_column: str = "prediction",
    transcript_column: str = "transcript_id",
    position_column: str = "ptc_position",
    output_column: str = "prediction_rescaled",
    parameters_path: Optional[Path] = None,
    comparison_plot: Optional[Path] = None,
    tail_fraction: float = 0.1,
    minimum_tail_points: int = 5,
    maximum_tail_points: int = 50,
    minimum_triggering_points: int = 10,
    minimum_triggering_score: float = 0.0,
    minimum_triggering_span: float = 0.4,
    fallback_input_span: float = 1.0,
    target_evading: float = DEFAULT_TARGET_EVADING,
    target_triggering: float = DEFAULT_TARGET_TRIGGERING,
    clip: bool = False,
    gencode_version: str = GENCODE_VERSION,
):
    """Rescale one saved transcript profile or a directory of MANE profiles."""
    if output_path is None:
        output_path = (
            input_path.with_name(f"{input_path.stem}_{method}.csv")
            if input_path.is_file()
            else input_path.with_name(f"{input_path.name}_{method}")
        )
    profiles = _load_profiles(input_path, pattern)
    if method == "adaptive-robust-minmax":
        profiles = _add_geometry(
            profiles,
            transcript_column,
            position_column,
            gencode_version,
        )
    else:
        profiles["premature_ptc"] = True

    parameters = estimate_rescaling_parameters(
        profiles,
        score_column=score_column,
        method=method,
        transcript_column=transcript_column,
        tail_fraction=tail_fraction,
        minimum_tail_points=minimum_tail_points,
        maximum_tail_points=maximum_tail_points,
        minimum_triggering_points=minimum_triggering_points,
        minimum_triggering_score=minimum_triggering_score,
        minimum_triggering_span=minimum_triggering_span,
        target_evading=target_evading,
        target_triggering=target_triggering,
        fallback_input_span=fallback_input_span,
    )
    transformed = apply_rescaling_parameters(
        profiles,
        parameters,
        score_column,
        transcript_column,
        output_column,
        clip,
    )
    _save_profile_outputs(transformed, input_path, output_path)
    if parameters_path is None:
        parameters_path = (
            output_path.with_name(f"{output_path.stem}_parameters.csv")
            if input_path.is_file()
            else output_path / "rescaling_parameters.csv"
        )
    parameters_path.parent.mkdir(parents=True, exist_ok=True)
    parameters.to_csv(parameters_path, index=False)
    if comparison_plot is not None:
        _plot_comparison(
            transformed,
            position_column,
            score_column,
            output_column,
            comparison_plot,
        )
    logger.success(f"Rescaled predictions saved to {output_path}")
    logger.success(f"Transcript parameters saved to {parameters_path}")


@app.command("compare")
def compare_profile_methods(
    input_path: Path,
    output_path: Optional[Path] = None,
    parameters_path: Optional[Path] = None,
    comparison_plot: Optional[Path] = None,
    score_column: str = "prediction",
    transcript_column: str = "transcript_id",
    position_column: str = "ptc_position",
    tail_fraction: float = 0.1,
    minimum_tail_points: int = 5,
    maximum_tail_points: int = 50,
    minimum_triggering_points: int = 10,
    minimum_triggering_score: float = 0.0,
    minimum_triggering_span: float = 0.4,
    fallback_input_span: float = 1.0,
    target_evading: float = DEFAULT_TARGET_EVADING,
    target_triggering: float = DEFAULT_TARGET_TRIGGERING,
    clip: bool = False,
    gencode_version: str = GENCODE_VERSION,
):
    """Compare all MinMax methods on one saved transcript profile."""
    if not input_path.is_file():
        raise ValueError("The compare command requires one transcript CSV")
    profiles = _load_profiles(input_path, "*.csv")
    if profiles[transcript_column].nunique() != 1:
        raise ValueError("The compare command requires exactly one transcript")
    profiles = _add_geometry(
        profiles,
        transcript_column,
        position_column,
        gencode_version,
    )
    transformed = profiles.copy()
    parameter_frames = []
    for method in METHODS:
        parameters = estimate_rescaling_parameters(
            profiles,
            score_column=score_column,
            method=method,
            transcript_column=transcript_column,
            tail_fraction=tail_fraction,
            minimum_tail_points=minimum_tail_points,
            maximum_tail_points=maximum_tail_points,
            minimum_triggering_points=minimum_triggering_points,
            minimum_triggering_score=minimum_triggering_score,
            minimum_triggering_span=minimum_triggering_span,
            target_evading=target_evading,
            target_triggering=target_triggering,
            fallback_input_span=fallback_input_span,
        )
        output_column = f"prediction_{method.replace('-', '_')}"
        method_result = apply_rescaling_parameters(
            profiles,
            parameters,
            score_column,
            transcript_column,
            output_column,
            clip,
        )
        transformed[output_column] = method_result[output_column].to_numpy()
        parameter_frames.append(parameters)

    if output_path is None:
        output_path = input_path.with_name(f"{input_path.stem}_rescaling_comparison.csv")
    if parameters_path is None:
        parameters_path = input_path.with_name(
            f"{input_path.stem}_rescaling_comparison_parameters.csv"
        )
    if comparison_plot is None:
        comparison_plot = input_path.with_name(
            f"{input_path.stem}_rescaling_comparison.png"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    transformed.drop(columns="source_file", errors="ignore").to_csv(output_path, index=False)
    pd.concat(parameter_frames, ignore_index=True).to_csv(parameters_path, index=False)
    _plot_method_comparison(
        transformed,
        position_column,
        score_column,
        comparison_plot,
    )
    logger.success(f"Method comparison saved to {output_path}")
    logger.success(f"Comparison plot saved to {comparison_plot}")


@app.command("variants")
def rescale_variants(
    input_path: Path,
    parameters_path: Path,
    output_path: Path,
    score_column: str = "NMDetectiveAI_prediction",
    transcript_column: str = "transcript_id",
    output_column: str = "NMDetectiveAI_prediction_rescaled",
    separator: str = "\t",
    clip: bool = False,
):
    """Apply profile-derived transcript parameters to a sparse variant table."""
    variants = pd.read_csv(input_path, sep=separator)
    parameters = pd.read_csv(parameters_path)
    transformed = apply_rescaling_parameters(
        variants,
        parameters,
        score_column,
        transcript_column,
        output_column,
        clip,
    )
    n_missing = int(transformed["scale"].isna().sum())
    if n_missing:
        logger.warning(
            f"{n_missing} rows lack transcript parameters and retain missing rescaled scores"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    transformed.to_csv(output_path, sep=separator, index=False)
    logger.success(f"Rescaled variant table saved to {output_path}")


if __name__ == "__main__":
    app()