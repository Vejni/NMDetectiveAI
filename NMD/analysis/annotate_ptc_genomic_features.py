"""Annotate PTC tables with transcript features from GENCODE v26.

Generate the NMD-shape inputs with the NMD environment:
    python -m NMD.analysis.annotate_ptc_genomic_features
"""

from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import pandas as pd
from genome_kit import Genome
from loguru import logger


PROJECT_DIR = Path(__file__).resolve().parents[2]
INPUT_DIR = PROJECT_DIR / "data" / "processed" / "PTC"
OUTPUT_DIR = INPUT_DIR / "nmd_shape_annotations"
INPUT_PATHS = {
    "somatic_TCGA": INPUT_DIR / "somatic_TCGA.csv",
    "germline_TCGA": INPUT_DIR / "germline_TCGA.csv",
    "GTEx": INPUT_DIR / "GTEx.csv",
}
GENCODE_VERSION = "gencode.v26"
STOP_CODONS = {"TAA", "TAG", "TGA"}
COMPLEMENT = str.maketrans("ACGT", "TGCA")


def _reverse_complement(sequence: str) -> str:
    """Return the reverse complement of an uppercase DNA sequence."""
    return sequence.translate(COMPLEMENT)[::-1]


def _clean_allele(allele: str) -> str:
    """Convert the table's deletion marker to an empty DNA sequence."""
    return "" if allele == "-" else allele.upper()


def _transcript_by_id(genome: Genome, transcript_id: str) -> Optional[Any]:
    """Return a GENCODE transcript while accepting IDs without version suffixes."""
    transcript_key = str(transcript_id).split(".")[0]
    try:
        return genome.transcripts[transcript_key]
    except KeyError:
        return None


def _cds_sequence(genome: Genome, transcript: Any) -> str:
    """Return the spliced coding sequence in transcript orientation."""
    return "".join(genome.dna(cds) for cds in transcript.cdss).upper()


def _cds_offset(transcript: Any, position: int) -> Optional[int]:
    """Map a 1-based genomic position to a 0-based spliced-CDS position."""
    cumulative_length = 0
    for cds in transcript.cdss:
        if cds.start < position <= cds.end:
            if transcript.strand == "+":
                return cumulative_length + position - cds.start - 1
            return cumulative_length + cds.end - position
        cumulative_length += len(cds)
    return None


def _apply_variant(
    cds_sequence: str,
    transcript: Any,
    position: int,
    reference: str,
    alternate: str,
) -> Optional[str]:
    """Apply a table allele to a spliced CDS, returning ``None`` on mismatch."""
    cds_offset = _cds_offset(transcript, position)
    if cds_offset is None:
        return None

    reference = _clean_allele(reference)
    alternate = _clean_allele(alternate)
    if transcript.strand == "-":
        reference = _reverse_complement(reference)
        alternate = _reverse_complement(alternate)

    observed_reference = cds_sequence[cds_offset:cds_offset + len(reference)]
    if reference and observed_reference != reference:
        return None
    return (
        cds_sequence[:cds_offset]
        + alternate
        + cds_sequence[cds_offset + len(reference):]
    )


def _containing_cds_exon(cds_intervals: Iterable[Any], cds_position: int) -> tuple:
    """Return the coding-exon index and 0-based local position for a CDS base."""
    cumulative_length = 0
    for index, cds in enumerate(cds_intervals):
        if cumulative_length < cds_position <= cumulative_length + len(cds):
            return index, cds_position - cumulative_length - 1
        cumulative_length += len(cds)
    raise ValueError(f"CDS position {cds_position} is outside coding intervals")


def _stop_features(mutant_cds: str, ptc_cds_position: int) -> Dict[str, Any]:
    """Return PTC codon, flanking codons, amino acid, and downstream AUG data."""
    codon_start = ptc_cds_position - 1
    ptc_codon = mutant_cds[codon_start:codon_start + 3]
    downstream_sequence = mutant_cds[codon_start + 3:]
    aug_offset = downstream_sequence.find("ATG")
    aug_start = codon_start + 3 + aug_offset if aug_offset >= 0 else None

    result: Dict[str, Any] = {
        "gencode_v26_ptc_codon": ptc_codon,
        "gencode_v26_stop_type": ptc_codon if ptc_codon in STOP_CODONS else pd.NA,
        "gencode_v26_upstream_codon": mutant_cds[max(0, codon_start - 3):codon_start],
        "gencode_v26_downstream_codon": mutant_cds[codon_start + 3:codon_start + 6],
        "gencode_v26_upstream_amino_acid": pd.NA,
        "gencode_v26_nearest_downstream_aug_distance_nt": pd.NA,
        "gencode_v26_nearest_downstream_aug_kozak_matches": pd.NA,
        "gencode_v26_nearest_downstream_aug_kozak_context": pd.NA,
        "gencode_v26_has_downstream_inframe_aug": 0,
        "gencode_v26_nearest_downstream_inframe_aug_distance_nt": pd.NA,
        "gencode_v26_nearest_downstream_inframe_aug_kozak_matches": pd.NA,
        "gencode_v26_nearest_downstream_inframe_aug_kozak_context": pd.NA,
        "gencode_v26_downstream_inframe_orf_length_codons": pd.NA,
        "gencode_v26_downstream_inframe_orf_has_stop": pd.NA,
    }
    if codon_start >= 3:
        result["gencode_v26_upstream_amino_acid"] = {
            "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
            "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
            "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
            "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
            "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
            "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
            "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
            "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
            "TAT": "Y", "TAC": "Y", "CAT": "H", "CAC": "H",
            "CAA": "Q", "CAG": "Q", "AAT": "N", "AAC": "N",
            "AAA": "K", "AAG": "K", "GAT": "D", "GAC": "D",
            "GAA": "E", "GAG": "E", "TGT": "C", "TGC": "C",
            "TGG": "W", "CGT": "R", "CGC": "R", "CGA": "R",
            "CGG": "R", "AGT": "S", "AGC": "S", "AGA": "R",
            "AGG": "R", "GGT": "G", "GGC": "G", "GGA": "G",
            "GGG": "G",
        }.get(mutant_cds[codon_start - 3:codon_start], pd.NA)
    if aug_start is not None:
        context_start = max(0, aug_start - 3)
        context = mutant_cds[context_start:aug_start + 4]
        result["gencode_v26_nearest_downstream_aug_distance_nt"] = aug_start - (codon_start + 3)
        result["gencode_v26_nearest_downstream_aug_kozak_context"] = context
        if aug_start >= 3 and aug_start + 3 < len(mutant_cds):
            result["gencode_v26_nearest_downstream_aug_kozak_matches"] = int(
                mutant_cds[aug_start - 3] in {"A", "G"}
            ) + int(mutant_cds[aug_start + 3] == "G")

    inframe_aug_offset = next(
        (
            offset
            for offset in range(0, len(downstream_sequence) - 2, 3)
            if downstream_sequence[offset:offset + 3] == "ATG"
        ),
        None,
    )
    if inframe_aug_offset is not None:
        inframe_aug_start = codon_start + 3 + inframe_aug_offset
        result["gencode_v26_has_downstream_inframe_aug"] = 1
        result["gencode_v26_nearest_downstream_inframe_aug_distance_nt"] = inframe_aug_offset
        context_start = max(0, inframe_aug_start - 3)
        result["gencode_v26_nearest_downstream_inframe_aug_kozak_context"] = mutant_cds[
            context_start:inframe_aug_start + 4
        ]
        if inframe_aug_start >= 3 and inframe_aug_start + 3 < len(mutant_cds):
            result["gencode_v26_nearest_downstream_inframe_aug_kozak_matches"] = int(
                mutant_cds[inframe_aug_start - 3] in {"A", "G"}
            ) + int(mutant_cds[inframe_aug_start + 3] == "G")
        downstream_stop_start = next(
            (
                position
                for position in range(inframe_aug_start + 3, len(mutant_cds) - 2, 3)
                if mutant_cds[position:position + 3] in STOP_CODONS
            ),
            None,
        )
        orf_end = downstream_stop_start if downstream_stop_start is not None else len(mutant_cds)
        result["gencode_v26_downstream_inframe_orf_length_codons"] = (
            orf_end - inframe_aug_start
        ) // 3
        result["gencode_v26_downstream_inframe_orf_has_stop"] = int(
            downstream_stop_start is not None
        )
    return result


def _missing_stop_features() -> Dict[str, Any]:
    """Return unavailable sequence-derived PTC features for structural-only rows."""
    return {
        "gencode_v26_ptc_codon": pd.NA,
        "gencode_v26_stop_type": pd.NA,
        "gencode_v26_upstream_codon": pd.NA,
        "gencode_v26_downstream_codon": pd.NA,
        "gencode_v26_upstream_amino_acid": pd.NA,
        "gencode_v26_nearest_downstream_aug_distance_nt": pd.NA,
        "gencode_v26_nearest_downstream_aug_kozak_matches": pd.NA,
        "gencode_v26_nearest_downstream_aug_kozak_context": pd.NA,
        "gencode_v26_has_downstream_inframe_aug": pd.NA,
        "gencode_v26_nearest_downstream_inframe_aug_distance_nt": pd.NA,
        "gencode_v26_nearest_downstream_inframe_aug_kozak_matches": pd.NA,
        "gencode_v26_nearest_downstream_inframe_aug_kozak_context": pd.NA,
        "gencode_v26_downstream_inframe_orf_length_codons": pd.NA,
        "gencode_v26_downstream_inframe_orf_has_stop": pd.NA,
    }


def annotate_row(row: pd.Series, genome: Genome) -> Dict[str, Any]:
    """Annotate one PTC record using its GENCODE v26 transcript and allele."""
    transcript = _transcript_by_id(genome, row.transcript_id)
    if transcript is None or not transcript.cdss:
        return {"gencode_v26_annotation_status": "transcript_not_found_or_noncoding"}

    ptc_cds_position = int(row.PTC_CDS_pos)
    try:
        coding_exon_index, position_in_coding_exon = _containing_cds_exon(
            transcript.cdss, ptc_cds_position
        )
    except ValueError:
        return {"gencode_v26_annotation_status": "ptc_position_outside_cds"}

    coding_exon = transcript.cdss[coding_exon_index]
    transcript_exon = coding_exon.exon
    coding_exon_count = len(transcript.cdss)
    transcript_exon_count = len(transcript.exons)
    final_junction_position = sum(len(cds) for cds in transcript.cdss[:-1])
    if transcript.strand == "+":
        coding_offset_in_transcript_exon = coding_exon.start - transcript_exon.start
    else:
        coding_offset_in_transcript_exon = transcript_exon.end - coding_exon.end
    distance_to_exon_5prime_end = coding_offset_in_transcript_exon + position_in_coding_exon
    distance_to_exon_3prime_end = len(transcript_exon) - distance_to_exon_5prime_end - 1
    cds_sequence = _cds_sequence(genome, transcript)
    mutant_cds = _apply_variant(
        cds_sequence, transcript, int(row.start_pos), str(row.Ref), str(row.Alt)
    )
    if mutant_cds is None:
        ptc_features = _missing_stop_features()
        annotation_status = "structural_only_allele_not_mapped_to_cds"
    else:
        ptc_features = _stop_features(mutant_cds, ptc_cds_position)
        annotation_status = "ok"
        if pd.isna(ptc_features["gencode_v26_stop_type"]):
            annotation_status = "structural_only_recorded_ptc_not_stop_in_gencode_v26"
    ptc_features.update({
        "gencode_v26_annotation_status": annotation_status,
        "gencode_v26_cds_length_nt": len(cds_sequence),
        "gencode_v26_distance_from_translation_start_nt": ptc_cds_position - 1,
        "gencode_v26_distance_to_normal_stop_nt": len(cds_sequence) - ptc_cds_position,
        "gencode_v26_containing_transcript_exon_length_nt": len(transcript_exon),
        "gencode_v26_containing_coding_exon_length_nt": len(coding_exon),
        "gencode_v26_distance_to_exon_5prime_end_nt": distance_to_exon_5prime_end,
        "gencode_v26_distance_to_exon_3prime_end_nt": distance_to_exon_3prime_end,
        "gencode_v26_distance_to_coding_exon_5prime_end_nt": position_in_coding_exon,
        "gencode_v26_distance_to_coding_exon_3prime_end_nt": len(coding_exon) - position_in_coding_exon - 1,
        "gencode_v26_coding_exon_number_from_5prime": coding_exon_index + 1,
        "gencode_v26_coding_exon_number_from_3prime": coding_exon_count - coding_exon_index,
        "gencode_v26_downstream_coding_junction_count": coding_exon_count - coding_exon_index - 1,
        "gencode_v26_transcript_exon_number_from_5prime": transcript_exon.index + 1,
        "gencode_v26_transcript_exon_number_from_3prime": transcript_exon_count - transcript_exon.index,
        "gencode_v26_distance_to_final_exon_exon_junction_nt": final_junction_position - ptc_cds_position,
    })
    return ptc_features


def annotate_table(input_path: Path, output_path: Path, genome: Genome) -> None:
    """Append GENCODE v26 features to one PTC CSV and write the result."""
    table = pd.read_csv(input_path)
    annotations = pd.DataFrame([annotate_row(row, genome) for _, row in table.iterrows()])
    annotated_table = pd.concat([table, annotations], axis=1)
    annotated_table.to_csv(output_path, index=False)
    logger.info(
        "Wrote {} rows to {}; {} annotated successfully",
        len(annotated_table), output_path,
        (annotations["gencode_v26_annotation_status"] == "ok").sum(),
    )


def main() -> None:
    """Annotate the processed NMD-shape input tables with GENCODE v26."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    genome = Genome(GENCODE_VERSION)
    for input_name, input_path in INPUT_PATHS.items():
        annotate_table(
            input_path,
            OUTPUT_DIR / f"{input_name}_gencode_v26_features.csv",
            genome,
        )


if __name__ == "__main__":
    main()