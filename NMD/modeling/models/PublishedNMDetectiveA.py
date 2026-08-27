"""Look up original published NMDetective-A predictions from the hg38 GTF."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from genome_kit import Genome

from NMD.config import GENCODE_VERSION


PUBLISHED_NMDETECTIVE_A_TRACK = (
    Path(__file__).resolve().parents[3]
    / "data"
    / "external"
    / "Rik"
    / "hg38_NMDetectiveA_Lindeboom_et_al.v2.gtf"
)
_TRANSCRIPT_ID_PATTERN = re.compile(r"transcript_id ([^;]+);")
_NMD_SCORE_PATTERN = re.compile(r"nmd_score ([^;]+);")


@dataclass(frozen=True)
class PublishedCdsRecord:
    """One scored CDS interval from the published NMDetective-A track."""

    chromosome: str
    start: int
    end: int
    strand: str
    transcript_id: str
    scores: Tuple[float, ...] | None


def _coding_intervals(transcript) -> Tuple[Tuple[int, int], ...]:
    """Return a transcript's coding intervals in genomic 1-based closed coordinates."""
    return tuple(sorted((interval.start + 1, interval.end) for interval in transcript.cdss))


def _load_evaluation_transcripts(variants: pd.DataFrame) -> Dict[str, object]:
    """Resolve all modern transcript models represented in evaluation rows."""
    genome = Genome(GENCODE_VERSION)
    transcripts = {transcript.id.split(".")[0]: transcript for transcript in genome.transcripts}
    return {
        transcript_id: transcripts[transcript_id]
        for transcript_id in variants["transcript_id"].unique()
        if transcript_id in transcripts
    }


def _parse_track(
    track_path: Path,
    target_positions: Dict[str, set[int]],
) -> Dict[str, List[PublishedCdsRecord]]:
    """Read CDS structure and retain score arrays that could be evaluated."""
    records = defaultdict(list)
    with track_path.open() as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 9 or fields[2] != "CDS":
                continue
            chromosome, start, end, strand, attributes = (
                fields[0],
                int(fields[3]),
                int(fields[4]),
                fields[6],
                fields[8],
            )
            transcript_match = _TRANSCRIPT_ID_PATTERN.search(attributes)
            if transcript_match is None:
                raise ValueError(f"Missing transcript_id in published GTF record: {line[:200]}")
            transcript_id = transcript_match.group(1)
            positions = target_positions.get(chromosome, set())
            needs_scores = any(start <= position <= end for position in positions)
            score_values = None
            if needs_scores:
                score_match = _NMD_SCORE_PATTERN.search(attributes)
                if score_match is None:
                    raise ValueError(f"Missing nmd_score in published CDS record: {line[:200]}")
                score_values = tuple(float(value) for value in score_match.group(1).split(","))
                if len(score_values) != end - start + 1:
                    raise ValueError(
                        f"Published score length differs from CDS length for {transcript_id}: "
                        f"{len(score_values)} != {end - start + 1}"
                    )
            records[transcript_id].append(
                PublishedCdsRecord(
                    chromosome=chromosome,
                    start=start,
                    end=end,
                    strand=strand,
                    transcript_id=transcript_id,
                    scores=score_values,
                )
            )
    return records


def _lookup_score(records: Iterable[PublishedCdsRecord], position: int) -> float | None:
    """Look up one 1-based genomic position in a published transcript model."""
    for record in records:
        if record.start <= position <= record.end:
            if record.scores is None:
                return None
            return record.scores[position - record.start]
    return None


def _interval_intersection_length(
    first: Tuple[Tuple[int, int], ...],
    second: Tuple[Tuple[int, int], ...],
) -> int:
    """Calculate overlap in nt between two sorted 1-based closed interval chains."""
    first_index = 0
    second_index = 0
    overlap = 0
    while first_index < len(first) and second_index < len(second):
        first_start, first_end = first[first_index]
        second_start, second_end = second[second_index]
        overlap += max(0, min(first_end, second_end) - max(first_start, second_start) + 1)
        if first_end < second_end:
            first_index += 1
        else:
            second_index += 1
    return overlap


def _ptc_genomic_position(transcript, ptc_cds_position: int) -> int:
    """Map a 1-based PTC CDS coordinate to its reference genomic position."""
    remaining = int(ptc_cds_position) - 1
    intervals = sorted(
        transcript.cdss,
        key=lambda interval: interval.start,
        reverse=transcript.strand == "-",
    )
    for interval in intervals:
        if remaining < len(interval):
            return interval.start + 1 + remaining if transcript.strand == "+" else interval.end - remaining
        remaining -= len(interval)
    raise ValueError(f"PTC_CDS_pos={ptc_cds_position} lies beyond the CDS of {transcript.id}")


def _variant_type(row: pd.Series) -> str:
    """Classify an evaluation variant from its compact allele representation."""
    reference = str(row["Ref"])
    alternate = str(row["Alt"])
    if reference != "-" and alternate != "-" and len(reference) == len(alternate) == 1:
        return "snv"
    return "indel"


def lookup_published_nmdetective_a(variants: pd.DataFrame) -> pd.DataFrame:
    """Attach original published NMDetective-A predictions with an explicit audit.

    Each record is scored at its annotated ``PTC_CDS_pos``. For an indel, this is
    the downstream stop codon recorded in the mutated CDS, projected to the same
    CDS ordinal in the reference transcript. The closest same-strand published
    transcript model is selected by coding-exon Jaccard similarity. Exact ties
    are averaged and retained in the audit rather than discarded.
    """
    required_columns = {"chr", "Ref", "Alt", "transcript_id", "PTC_CDS_pos"}
    missing_columns = required_columns.difference(variants.columns)
    if missing_columns:
        raise ValueError(f"Missing columns for published NMDetective-A lookup: {sorted(missing_columns)}")
    if not PUBLISHED_NMDETECTIVE_A_TRACK.exists():
        raise FileNotFoundError(f"Published NMDetective-A track is missing: {PUBLISHED_NMDETECTIVE_A_TRACK}")

    audit = pd.DataFrame(index=variants.index)
    audit["legacy_a_status"] = "unresolved"
    audit["legacy_a_variant_type"] = variants.apply(_variant_type, axis=1)
    audit["legacy_a_score_position"] = np.nan
    audit["legacy_a_prediction"] = np.nan
    audit["legacy_a_transcript_id"] = pd.NA
    audit["legacy_a_candidate_count"] = 0
    audit["legacy_a_best_cds_jaccard"] = np.nan
    audit["legacy_a_tied_best_model_count"] = 0
    audit["legacy_a_tied_best_score_range"] = np.nan

    modern_transcripts = _load_evaluation_transcripts(variants)
    target_positions = defaultdict(set)
    for row_index, row in variants.iterrows():
        transcript = modern_transcripts.get(row["transcript_id"])
        if transcript is None:
            audit.at[row_index, "legacy_a_status"] = "missing_modern_transcript"
            continue
        try:
            position = _ptc_genomic_position(transcript, row["PTC_CDS_pos"])
        except (TypeError, ValueError):
            audit.at[row_index, "legacy_a_status"] = "invalid_ptc_cds_position"
            continue
        audit.at[row_index, "legacy_a_score_position"] = position
        target_positions[row["chr"]].add(position)
    published_records = _parse_track(PUBLISHED_NMDETECTIVE_A_TRACK, target_positions)
    published_intervals = {
        transcript_id: tuple(sorted((record.start, record.end) for record in records))
        for transcript_id, records in published_records.items()
    }
    candidates_by_position = defaultdict(set)
    for transcript_id, records in published_records.items():
        for record in records:
            if record.scores is None:
                continue
            for position in target_positions[record.chromosome]:
                if record.start <= position <= record.end:
                    candidates_by_position[(record.chromosome, position)].add(transcript_id)

    for row_index, row in variants.iterrows():
        if audit.at[row_index, "legacy_a_status"] != "unresolved":
            continue
        transcript = modern_transcripts[row["transcript_id"]]
        position = int(audit.at[row_index, "legacy_a_score_position"])
        modern_intervals = _coding_intervals(transcript)
        modern_length = sum(end - start + 1 for start, end in modern_intervals)
        candidates = []
        for transcript_id in candidates_by_position[(row["chr"], position)]:
            transcript_records = published_records[transcript_id]
            if transcript_records[0].strand != transcript.strand:
                continue
            published_chain = published_intervals[transcript_id]
            published_length = sum(end - start + 1 for start, end in published_chain)
            overlap = _interval_intersection_length(modern_intervals, published_chain)
            jaccard = overlap / (modern_length + published_length - overlap)
            candidates.append((jaccard, transcript_id, _lookup_score(transcript_records, position)))
        if not candidates:
            audit.at[row_index, "legacy_a_status"] = "no_same_strand_published_cds_at_ptc"
            continue
        candidates.sort(reverse=True)
        best_jaccard = candidates[0][0]
        audit.at[row_index, "legacy_a_candidate_count"] = len(candidates)
        audit.at[row_index, "legacy_a_best_cds_jaccard"] = best_jaccard
        tied_best = [candidate for candidate in candidates if candidate[0] == best_jaccard]
        tied_best_scores = [candidate[2] for candidate in tied_best]
        audit.at[row_index, "legacy_a_tied_best_model_count"] = len(tied_best)
        audit.at[row_index, "legacy_a_tied_best_score_range"] = max(tied_best_scores) - min(tied_best_scores)
        audit.at[row_index, "legacy_a_status"] = (
            "matched_unique_closest_model" if len(tied_best) == 1 else "matched_tied_closest_models_mean"
        )
        audit.at[row_index, "legacy_a_transcript_id"] = tied_best[0][1]
        audit.at[row_index, "legacy_a_prediction"] = float(np.mean(tied_best_scores))
    return audit