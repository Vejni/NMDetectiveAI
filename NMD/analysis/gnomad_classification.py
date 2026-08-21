"""Shared classification for rare gnomAD PTC selection analyses."""

import gzip
import re
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq
from sklearn.mixture import GaussianMixture

from NMD.config import PROCESSED_DATA_DIR
from NMD.data.annotate_gnomad_stopgain import MANE_GTF_PATH


GNOMAD_PREDICTIONS_FILE = (
    PROCESSED_DATA_DIR
    / "gnomad_v4.1"
    / "annotated_rare"
    / "gnomad.v4.1.all_chromosomes.rare_stopgain_snv.mane.annotated_with_predictions.tsv"
)
MAF_THRESHOLD = 0.001
LONG_EXON_THRESHOLD = 400
START_PROXIMAL_THRESHOLD = 150
LAST_EJC_THRESHOLD = 55
AI_CATEGORIES = ("Evading", "Intermediate", "Triggering")
RULE_CATEGORIES = (
    "Last exon",
    "55-nt rule",
    "Start-proximal",
    "Long exon",
    "Rule triggering",
)


@dataclass
class GMMClassification:
    """Fitted three-component GMM and its ordered decision parameters."""

    model: GaussianMixture
    component_order: np.ndarray
    means: np.ndarray
    standard_deviations: np.ndarray
    weights: np.ndarray
    thresholds: Tuple[float, float]


def load_mane_3utr_splice_status() -> Dict[str, bool]:
    """Return whether each MANE transcript has an exon after its coding exon.

    The terminal coding exon includes both CDS and stop-codon GTF records.
    Transcript versions are removed to match the gnomAD prediction table.
    """
    geometry: Dict[str, Dict[str, int]] = {}

    with gzip.open(MANE_GTF_PATH, "rt") as handle:
        for line in handle:
            if line.startswith("#"):
                continue

            fields = line.rstrip().split("\t")
            if len(fields) != 9 or fields[2] not in {"exon", "CDS", "stop_codon"}:
                continue

            transcript_match = re.search(r'transcript_id "([^"]+)"', fields[8])
            exon_match = re.search(r"exon_number (\d+)", fields[8])
            if transcript_match is None or exon_match is None:
                continue

            transcript_id = transcript_match.group(1).split(".")[0]
            exon_number = int(exon_match.group(1))
            transcript_geometry = geometry.setdefault(
                transcript_id,
                {"terminal_exon": 0, "terminal_coding_exon": 0},
            )
            key = "terminal_exon" if fields[2] == "exon" else "terminal_coding_exon"
            transcript_geometry[key] = max(transcript_geometry[key], exon_number)

    return {
        transcript_id: values["terminal_coding_exon"] < values["terminal_exon"]
        for transcript_id, values in geometry.items()
        if values["terminal_coding_exon"] and values["terminal_exon"]
    }


def fit_prediction_gmm(predictions: np.ndarray) -> GMMClassification:
    """Fit the descriptive three-component GMM used by selection figures."""
    model = GaussianMixture(
        n_components=3,
        random_state=42,
        covariance_type="full",
    )
    model.fit(predictions.reshape(-1, 1))

    component_order = np.argsort(model.means_.ravel())
    means = model.means_.ravel()[component_order]
    variances = model.covariances_.reshape(-1)[component_order]
    standard_deviations = np.sqrt(variances)
    weights = model.weights_[component_order]

    def find_intersection(left_index: int, right_index: int) -> float:
        def density_difference(value: float) -> float:
            left_density = weights[left_index] * stats.norm.pdf(
                value,
                means[left_index],
                standard_deviations[left_index],
            )
            right_density = weights[right_index] * stats.norm.pdf(
                value,
                means[right_index],
                standard_deviations[right_index],
            )
            return left_density - right_density

        return float(
            brentq(
                density_difference,
                means[left_index],
                means[right_index],
            )
        )

    thresholds = (find_intersection(0, 1), find_intersection(1, 2))
    return GMMClassification(
        model=model,
        component_order=component_order,
        means=means,
        standard_deviations=standard_deviations,
        weights=weights,
        thresholds=thresholds,
    )


def filter_transcript_eligibility(
    variants: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Exclude spliced-3-prime-UTR and unresolved MANE transcripts.

    Args:
        variants: PTC variants containing a ``transcript_id`` column.

    Returns:
        Eligible variants and counts by transcript geometry status.
    """
    variants = variants.copy()
    splice_status = load_mane_3utr_splice_status()
    variants["has_spliced_3utr"] = variants["transcript_id"].map(splice_status).astype("boolean")
    variants["transcript_geometry_status"] = np.select(
        [
            variants["has_spliced_3utr"].eq(True).fillna(False),
            variants["has_spliced_3utr"].eq(False).fillna(False),
        ],
        ["spliced_3utr", "eligible"],
        default="unresolved",
    )
    exclusion_summary = (
        variants.groupby("transcript_geometry_status", observed=True)
        .agg(variants=("transcript_id", "size"), transcripts=("transcript_id", "nunique"))
        .reset_index()
    )
    eligible = variants[variants["transcript_geometry_status"] == "eligible"].copy()
    return eligible, exclusion_summary


def apply_gmm_classification(
    variants: pd.DataFrame,
    classification: GMMClassification,
) -> pd.DataFrame:
    """Apply fitted GMM and positional-rule categories to PTC variants.

    Args:
        variants: Eligible variants with processed NMDetective-AI predictions.
        classification: GMM fitted to the reference rare-variant cohort.

    Returns:
        Copy of the variants with AI categories, posteriors, and rule categories.
    """
    variants = variants.copy()
    predictions = variants["NMDetectiveAI_prediction"].to_numpy()
    variants["ai_category"] = assign_gmm_categories(predictions, classification)

    posteriors = classification.model.predict_proba(predictions.reshape(-1, 1))
    ordered_posteriors = posteriors[:, classification.component_order]
    for index, category in enumerate(AI_CATEGORIES):
        variants[f"{category.lower()}_posterior"] = ordered_posteriors[:, index]

    variants["rule_category"] = np.select(
        [
            variants["is_in_last_exon"],
            variants["distance_from_last_ejc"] <= LAST_EJC_THRESHOLD,
            variants["ptc_cds_position"] <= START_PROXIMAL_THRESHOLD,
            variants["ptc_exon_length"] > LONG_EXON_THRESHOLD,
        ],
        RULE_CATEGORIES[:-1],
        default=RULE_CATEGORIES[-1],
    )
    variants["rule_status"] = np.where(
        variants["rule_category"] == "Rule triggering",
        "Triggering",
        "Evading",
    )
    return variants


def assign_gmm_categories(
    predictions: np.ndarray,
    classification: GMMClassification,
) -> np.ndarray:
    """Assign final GMM categories to NMDetective-AI prediction scores."""
    evading_threshold, triggering_threshold = classification.thresholds
    return np.select(
        [predictions <= evading_threshold, predictions >= triggering_threshold],
        ["Evading", "Triggering"],
        default="Intermediate",
    )


def load_classified_rare_ptcs() -> Tuple[pd.DataFrame, GMMClassification, pd.DataFrame]:
    """Load, filter, and classify the final-model rare gnomAD predictions.

    Transcripts with splice sites after the terminal coding exon and transcripts
    unresolved in MANE v1.0 are excluded from the analysis. The GMM is fitted
    only after this transcript eligibility filter.

    Returns:
        Eligible classified variants, fitted GMM parameters, and exclusion
        counts by transcript geometry status.
    """
    variants = pd.read_csv(GNOMAD_PREDICTIONS_FILE, sep="\t")
    variants = variants[
        (variants["AF"] < MAF_THRESHOLD)
        & (variants["NMDetectiveAI_status"] == "processed")
    ].copy()
    variants, exclusion_summary = filter_transcript_eligibility(variants)
    classification = fit_prediction_gmm(variants["NMDetectiveAI_prediction"].to_numpy())
    variants = apply_gmm_classification(variants, classification)

    return variants, classification, exclusion_summary


def gmm_parameter_table(classification: GMMClassification) -> pd.DataFrame:
    """Return ordered GMM component parameters and decision thresholds."""
    evading_threshold, triggering_threshold = classification.thresholds
    return pd.DataFrame(
        {
            "component": AI_CATEGORIES,
            "mean": classification.means,
            "standard_deviation": classification.standard_deviations,
            "weight": classification.weights,
            "lower_boundary": [np.nan, evading_threshold, triggering_threshold],
        }
    )