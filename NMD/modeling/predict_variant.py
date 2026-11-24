"""Predict NMD efficiency for individual PTC-generating variants.

A variant is applied as an edit to the spliced mRNA of one transcript. The
first in-frame stop codon of the mutant mRNA defines the premature termination
codon (PTC). For a nonsense SNV that is the mutated codon; for a frameshift it
is the first stop in the new reading frame. Variants that do not produce a stop
upstream of the (shifted) normal stop codon are rejected.

* NMDetective-AI scores the six-track encoding of the full mutant mRNA.
* NMDetective-B+ scores the PTC's position in the transcript geometry, using
  the same feature definitions as at fitting time
  (``NMD.analysis.annotate_ptc_genomic_features``).

Accepted variant notations::

    chr17:7674945:G:A        genomic, 1-based, GRCh38, forward-strand alleles
    17-7674945-G-A           same, gnomAD style
    chr17:7675993:GC:G       VCF-style indels with an anchor base are fine
    c.586C>T                 HGVS coding DNA; needs a gene or transcript
    TP53:c.586C>T            gene- or transcript-prefixed HGVS
    ENST00000269305:c.637del  del, dup, ins and delins are also supported
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
import typer
from genome_kit import Genome, Interval
from loguru import logger

from NMD.config import GENCODE_VERSION, MODELS_DIR
from NMD.data.transcripts import (
    find_transcript,
    load_mane_select_transcript_ids,
    select_mane_or_longest_coding_transcript,
    seq_to_oh,
)

DEFAULT_AI_MODEL_PATH = MODELS_DIR / "NMDetectiveAI.pt"
DEFAULT_B_PLUS_PATH = MODELS_DIR / "NMDetectiveBPlus.json"
MODELS = ("ai", "b-plus")

_STOP_CODONS = {"TAA", "TAG", "TGA"}
_COMPLEMENT = str.maketrans("ACGTN", "TGCAN")
_GENOMIC_PATTERN = re.compile(
    r"^(?:chr)?(?P<chrom>[0-9]{1,2}|X|Y|M|MT)[:\-_](?P<pos>\d+)[:\-_]"
    r"(?P<ref>[ACGTN]*|-)[:\-_/>](?P<alt>[ACGTN]*|-)$",
    re.IGNORECASE,
)
_HGVS_POSITION = r"[-*]?\d+(?:[+-]\d+)?"
_HGVS_PATTERN = re.compile(
    rf"^(?:(?P<target>[^:\s]+):)?c\.(?P<start>{_HGVS_POSITION})"
    rf"(?:_(?P<end>{_HGVS_POSITION}))?(?P<change>.+)$",
    re.IGNORECASE,
)


class VariantError(ValueError):
    """Raised when a variant cannot be scored as a PTC."""


def _reverse_complement(sequence: str) -> str:
    return sequence.upper().translate(_COMPLEMENT)[::-1]


@dataclass
class MRNAEdit:
    """A variant expressed on the spliced mRNA of one transcript.

    ``start``/``end`` are 0-based, end-exclusive mRNA coordinates of the
    replaced reference bases (``start == end`` for insertions); ``alt`` is in
    transcript orientation.
    """

    start: int
    end: int
    ref: str
    alt: str

    @property
    def delta(self) -> int:
        return len(self.alt) - len(self.ref)


@dataclass
class ParsedVariant:
    """A parsed variant specification, not yet bound to a transcript."""

    kind: str  # "genomic" or "hgvs_c"
    text: str
    target: Optional[str] = None  # gene or transcript prefix for HGVS
    chrom: Optional[str] = None
    pos: Optional[int] = None  # 1-based
    ref: str = ""
    alt: str = ""
    hgvs_start: Optional[str] = None
    hgvs_end: Optional[str] = None
    hgvs_change: Optional[str] = None


# ── Parsing ─────────────────────────────────────────────────────────────────

def parse_variant(text: str) -> ParsedVariant:
    """Parse a genomic or HGVS c. variant string."""
    text = text.strip()
    genomic = _GENOMIC_PATTERN.match(text)
    if genomic:
        ref = genomic["ref"].upper().replace("-", "")
        alt = genomic["alt"].upper().replace("-", "")
        pos = int(genomic["pos"])
        # Trim shared prefix/suffix (e.g. VCF anchor bases) to a minimal edit.
        while ref and alt and ref[-1] == alt[-1]:
            ref, alt = ref[:-1], alt[:-1]
        while ref and alt and ref[0] == alt[0]:
            ref, alt, pos = ref[1:], alt[1:], pos + 1
        if not ref and not alt:
            raise VariantError(f"{text}: reference and alternate alleles are identical")
        chrom = genomic["chrom"].upper()
        chrom = "chrM" if chrom in {"M", "MT"} else f"chr{chrom}"
        return ParsedVariant("genomic", text, chrom=chrom, pos=pos, ref=ref, alt=alt)

    hgvs = _HGVS_PATTERN.match(text)
    if hgvs:
        return ParsedVariant(
            "hgvs_c",
            text,
            target=hgvs["target"],
            hgvs_start=hgvs["start"],
            hgvs_end=hgvs["end"],
            hgvs_change=hgvs["change"],
        )
    raise VariantError(
        f"Could not parse variant '{text}'. Use chr:pos:ref:alt (GRCh38, 1-based) "
        "or HGVS coding notation such as TP53:c.586C>T."
    )


# ── Transcript geometry ─────────────────────────────────────────────────────

@dataclass
class TranscriptModel:
    """Spliced reference mRNA and exon/CDS layout of one transcript."""

    transcript: object
    selection: str
    sequence: str
    exon_lengths: List[int]
    utr5_length: int
    cds_length: int  # includes the normal stop codon

    @classmethod
    def build(cls, genome: Genome, transcript, selection: str) -> "TranscriptModel":
        if not transcript.cdss:
            raise VariantError(f"{transcript.id} is not a protein-coding transcript")
        sequence = "".join(genome.dna(exon) for exon in transcript.exons).upper()
        utr5_length = sum(len(utr) for utr in transcript.utr5s) if transcript.utr5s else 0
        cds_length = sum(len(cds) for cds in transcript.cdss)
        cds = sequence[utr5_length:utr5_length + cds_length]
        first_stop = next(
            (i for i in range(0, len(cds) - 2, 3) if cds[i:i + 3] in _STOP_CODONS), None
        )
        if cds_length % 3 or first_stop != cds_length - 3:
            raise VariantError(
                f"{transcript.id} has an incomplete or interrupted CDS annotation "
                "(no single in-frame stop at its end)"
            )
        return cls(
            transcript=transcript,
            selection=selection,
            sequence=sequence,
            exon_lengths=[len(exon) for exon in transcript.exons],
            utr5_length=utr5_length,
            cds_length=cds_length,
        )

    @property
    def gene_name(self) -> str:
        gene = self.transcript.gene
        return gene.name if gene is not None and gene.name else ""

    def genomic_to_mrna(self, position0: int) -> Optional[int]:
        """Map a 0-based genomic coordinate to a 0-based mRNA coordinate."""
        cumulative = 0
        for exon in self.transcript.exons:
            if exon.start <= position0 < exon.end:
                if self.transcript.strand == "+":
                    return cumulative + position0 - exon.start
                return cumulative + exon.end - 1 - position0
            cumulative += len(exon)
        return None

    def mrna_to_genomic(self, mrna0: int) -> int:
        """Map a 0-based mRNA coordinate to a 0-based genomic coordinate."""
        cumulative = 0
        for exon in self.transcript.exons:
            if mrna0 < cumulative + len(exon):
                offset = mrna0 - cumulative
                if self.transcript.strand == "+":
                    return exon.start + offset
                return exon.end - 1 - offset
            cumulative += len(exon)
        raise VariantError(f"mRNA position {mrna0} is outside {self.transcript.id}")

    def hgvs_to_mrna(self, position: str) -> int:
        """Map an HGVS c. position (no intronic offset) to a 0-based mRNA coordinate."""
        if re.search(r"\d[+-]\d", position):
            raise VariantError(
                f"c.{position} is intronic; splice-site variants are not supported"
            )
        if position.startswith("*"):
            mrna0 = self.utr5_length + self.cds_length - 1 + int(position[1:])
        elif position.startswith("-"):
            mrna0 = self.utr5_length - int(position[1:])
        else:
            mrna0 = self.utr5_length + int(position) - 1
        if not 0 <= mrna0 < len(self.sequence):
            raise VariantError(f"c.{position} is outside {self.transcript.id}")
        return mrna0


def _hgvs_c(model: TranscriptModel, mrna0: int) -> str:
    """Format a 0-based mRNA coordinate as an HGVS c. position."""
    cds0 = mrna0 - model.utr5_length
    if cds0 < 0:
        return f"-{-cds0}"
    if cds0 >= model.cds_length:
        return f"*{cds0 - model.cds_length + 1}"
    return str(cds0 + 1)


def _edit_from_genomic(model: TranscriptModel, variant: ParsedVariant) -> MRNAEdit:
    """Project a genomic variant onto the transcript's mRNA."""
    start0 = variant.pos - 1
    strand = model.transcript.strand
    if variant.ref:
        first = model.genomic_to_mrna(start0)
        last = model.genomic_to_mrna(start0 + len(variant.ref) - 1)
        if first is None or last is None:
            raise VariantError(
                f"{variant.text} is not fully exonic in {model.transcript.id}"
            )
        mrna_start, mrna_end = (first, last + 1) if strand == "+" else (last, first + 1)
        if mrna_end - mrna_start != len(variant.ref):
            raise VariantError(f"{variant.text} spans an exon-exon junction")
    else:  # insertion between genomic start0-1 and start0
        left = model.genomic_to_mrna(start0 - 1)
        right = model.genomic_to_mrna(start0)
        if left is None or right is None or abs(left - right) != 1:
            raise VariantError(
                f"{variant.text} is not inside an exon of {model.transcript.id}"
            )
        mrna_start = mrna_end = max(left, right)

    ref = variant.ref if strand == "+" else _reverse_complement(variant.ref)
    alt = variant.alt if strand == "+" else _reverse_complement(variant.alt)
    observed = model.sequence[mrna_start:mrna_end]
    if observed != ref:
        genome_ref = observed if strand == "+" else _reverse_complement(observed)
        raise VariantError(
            f"{variant.text}: reference allele {variant.ref} does not match the "
            f"genome ({genome_ref}); coordinates must be GRCh38"
        )
    return MRNAEdit(mrna_start, mrna_end, ref, alt)


def _edit_from_hgvs(model: TranscriptModel, variant: ParsedVariant) -> MRNAEdit:
    """Project an HGVS c. variant onto the transcript's mRNA."""
    start = model.hgvs_to_mrna(variant.hgvs_start)
    end = model.hgvs_to_mrna(variant.hgvs_end) if variant.hgvs_end else start
    if end < start:
        raise VariantError(f"{variant.text}: range end precedes start")
    change = variant.hgvs_change
    reference = model.sequence[start:end + 1]

    def check(stated: str) -> None:
        if stated and stated.upper() != reference:
            raise VariantError(
                f"{variant.text}: stated reference {stated.upper()} does not match "
                f"{model.transcript.id} ({reference})"
            )

    if match := re.fullmatch(r"([ACGT]+)>([ACGT]+)", change, re.IGNORECASE):
        check(match[1])
        return MRNAEdit(start, end + 1, reference, match[2].upper())
    if match := re.fullmatch(r"del([ACGT]*)ins([ACGT]+)", change, re.IGNORECASE):
        check(match[1])
        return MRNAEdit(start, end + 1, reference, match[2].upper())
    if match := re.fullmatch(r"del([ACGT]*)", change, re.IGNORECASE):
        check(match[1])
        return MRNAEdit(start, end + 1, reference, "")
    if match := re.fullmatch(r"dup([ACGT]*)", change, re.IGNORECASE):
        check(match[1])
        return MRNAEdit(end + 1, end + 1, "", reference)
    if match := re.fullmatch(r"ins([ACGT]+)", change, re.IGNORECASE):
        if variant.hgvs_end is None or end != start + 1:
            raise VariantError(f"{variant.text}: insertions need flanking positions N_N+1")
        return MRNAEdit(end, end, "", match[1].upper())
    raise VariantError(f"{variant.text}: unsupported HGVS change '{change}'")


# ── PTC detection and model inputs ──────────────────────────────────────────

@dataclass
class MutantTranscript:
    """Mutant mRNA, its exon layout and the PTC it carries."""

    model: TranscriptModel
    edit: MRNAEdit
    sequence: str
    exon_lengths: List[int]
    ptc_mrna0: int  # 0-based mRNA position of the PTC codon's first base

    @property
    def cds_length(self) -> int:
        return self.model.cds_length + self.edit.delta

    @property
    def exon_starts(self) -> np.ndarray:
        ends = np.cumsum(self.exon_lengths)
        return np.concatenate(([0], ends[:-1]))


def _apply_edit(model: TranscriptModel, edit: MRNAEdit) -> MutantTranscript:
    """Apply an edit, locate the PTC and verify it is premature."""
    cds_start = model.utr5_length
    stop_start = cds_start + model.cds_length - 3
    if edit.start < cds_start + 3:
        raise VariantError("variant is in the 5' UTR or start codon; no PTC to score")
    if edit.end > stop_start or edit.start >= stop_start:
        raise VariantError("variant affects the normal stop codon or 3' UTR; no PTC to score")

    sequence = model.sequence[:edit.start] + edit.alt + model.sequence[edit.end:]
    ptc = next(
        (
            position
            for position in range(cds_start, len(sequence) - 2, 3)
            if sequence[position:position + 3] in _STOP_CODONS
        ),
        None,
    )
    shifted_stop = stop_start + edit.delta
    if ptc is None:
        raise VariantError("no in-frame stop codon in the mutant mRNA (non-stop)")
    if ptc >= shifted_stop:
        raise VariantError(
            "variant does not create a premature stop codon "
            f"(first in-frame stop at c.{ptc - cds_start + 1}, normal stop at "
            f"c.{shifted_stop - cds_start + 1})"
        )

    # Exon lengths of the mutant: the exon containing the edit absorbs delta.
    exon_lengths = list(model.exon_lengths)
    exon_ends = np.cumsum(exon_lengths)
    anchor = edit.start if edit.end > edit.start else max(edit.start - 1, 0)
    exon_lengths[int(np.searchsorted(exon_ends, anchor, side="right"))] += edit.delta
    return MutantTranscript(model, edit, sequence, exon_lengths, ptc)


def six_track_encoding(mutant: MutantTranscript) -> np.ndarray:
    """Six-track (A, C, G, T, codon start, exon end) encoding of a mutant mRNA.

    For substitutions this is identical to
    ``NMD.data.transcripts.create_six_track_encoding_with_variant``.
    """
    length = len(mutant.sequence)
    one_hot = seq_to_oh(mutant.sequence)
    cds_track = np.zeros(length, dtype=int)
    cds_start = mutant.model.utr5_length
    cds_track[cds_start:cds_start + mutant.cds_length:3] = 1
    splice_track = np.zeros(length, dtype=int)
    splice_track[np.cumsum(mutant.exon_lengths) - 1] = 1
    return np.concatenate([one_hot, cds_track[:, None], splice_track[:, None]], axis=1)


def b_plus_features(mutant: MutantTranscript) -> Dict[str, float]:
    """NMDetective-B+ geometry of the PTC, as defined at fitting time."""
    from NMD.modeling.models.NMDetectiveBPlus import transcript_geometry

    features = transcript_geometry(
        mutant.exon_lengths, mutant.model.utr5_length, mutant.cds_length, [mutant.ptc_mrna0]
    ).iloc[0].to_dict()
    exon_ends = np.cumsum(mutant.exon_lengths)
    features["exon_number"] = int(np.searchsorted(exon_ends, mutant.ptc_mrna0, side="right")) + 1
    features["exon_count"] = len(mutant.exon_lengths)
    return features


# ── Transcript resolution ───────────────────────────────────────────────────

class _TranscriptResolver:
    """Resolve gene names / transcript IDs / genomic positions to transcripts."""

    def __init__(self, genome: Genome):
        self.genome = genome
        self._mane = None
        self._cache: Dict[str, TranscriptModel] = {}

    @property
    def mane(self):
        if self._mane is None:
            self._mane = load_mane_select_transcript_ids()
        return self._mane

    def _model(self, transcript, selection: str) -> TranscriptModel:
        if transcript.id not in self._cache:
            self._cache[transcript.id] = TranscriptModel.build(self.genome, transcript, selection)
        return self._cache[transcript.id]

    def by_transcript_id(self, transcript_id: str) -> TranscriptModel:
        try:
            transcript = (
                self.genome.transcripts[transcript_id]
                if "." in transcript_id
                else find_transcript(self.genome, transcript_id)
            )
        except Exception as error:
            raise VariantError(f"transcript {transcript_id} not found: {error}") from error
        if transcript is None:
            raise VariantError(f"transcript {transcript_id} not found")
        return self._model(transcript, "explicit_transcript_id")

    def by_gene_name(self, gene_name: str) -> TranscriptModel:
        genes = [gene for gene in self.genome.genes if gene.name == gene_name]
        if not genes:
            raise VariantError(f"gene {gene_name} not found in {self.genome}")
        for gene in genes:
            transcript, selection = select_mane_or_longest_coding_transcript(gene, self.mane)
            if transcript is not None:
                return self._model(transcript, selection)
        raise VariantError(f"gene {gene_name} has no coding transcript")

    def by_target(self, target: str) -> TranscriptModel:
        if target.upper().startswith("ENST"):
            return self.by_transcript_id(target)
        return self.by_gene_name(target)

    def overlapping(self, chrom: str, pos: int) -> List[TranscriptModel]:
        """Default transcript (MANE or longest coding) of each gene at a position."""
        genes = [
            gene
            for strand in "+-"
            for gene in self.genome.genes.find_overlapping(
                Interval(chrom, strand, pos - 1, pos, self.genome)
            )
        ]
        models = []
        for gene in genes:
            transcript, selection = select_mane_or_longest_coding_transcript(gene, self.mane)
            if transcript is None:
                continue
            if any(cds.start <= pos - 1 < cds.end for cds in transcript.cdss):
                models.append(self._model(transcript, selection))
        if not models:
            raise VariantError(f"no coding exon of a MANE/longest transcript at {chrom}:{pos}")
        return models


# ── Model loading ───────────────────────────────────────────────────────────

def _resolve_model_file(spec: Union[str, Path], default_filename: str) -> Path:
    """Return a local path for a model given a path or ``hf://<repo_id>[/<file>]``."""
    spec = str(spec)
    if spec.startswith("hf://"):
        from huggingface_hub import hf_hub_download

        parts = spec[len("hf://"):].split("/")
        repo_id = "/".join(parts[:2])
        filename = "/".join(parts[2:]) or default_filename
        return Path(hf_hub_download(repo_id=repo_id, filename=filename))
    path = Path(spec)
    if not path.exists():
        raise FileNotFoundError(f"model file not found: {path}")
    return path


def load_ai_model(model_path: Union[str, Path] = DEFAULT_AI_MODEL_PATH, device=None):
    """Build NMDetective-AI and load weights from a .pt or .safetensors file."""
    from NMD.modeling.models.NMDetectiveAI import NMDetectiveAI
    from NMD.modeling.TrainerConfig import TrainerConfig

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path = _resolve_model_file(model_path, "NMDetectiveAI.safetensors")
    config = TrainerConfig()
    model = NMDetectiveAI(
        hidden_dims=config.dnn_hidden_dims,
        dropout=config.dnn_dropout,
        random_init=config.random_init,
        use_mlm=config.Orthrus_MLM,
        activation_function=config.activation_function,
        use_layer_norm=config.use_layer_norm,
    ).to(device)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state_dict = load_file(str(path), device=str(device))
    else:
        checkpoint = torch.load(path, map_location=device)
        state_dict = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
    model.load_state_dict(state_dict)
    model.eval()
    logger.info(f"Loaded NMDetective-AI from {path} on {device}")
    return model, device


def load_b_plus_model(parameters_path: Union[str, Path] = DEFAULT_B_PLUS_PATH):
    """Load fitted NMDetective-B+ parameters."""
    from NMD.modeling.models.NMDetectiveBPlus import NMDetectiveBPlus

    path = _resolve_model_file(parameters_path, "NMDetectiveBPlus.json")
    return NMDetectiveBPlus.load(path)


# ── Public API ──────────────────────────────────────────────────────────────

class VariantPredictor:
    """Score PTC variants with NMDetective-AI and/or NMDetective-B+.

    Example::

        predictor = VariantPredictor()
        predictor.predict("chr17:7674945:G:A")           # TP53 R196*
        predictor.predict("c.586C>T", gene_name="TP53")
        predictor.predict_many(["TP53:c.586C>T", "BRCA1:c.68_69del"])
    """

    def __init__(
        self,
        models: Sequence[str] = MODELS,
        ai_model_path: Union[str, Path] = DEFAULT_AI_MODEL_PATH,
        b_plus_path: Union[str, Path] = DEFAULT_B_PLUS_PATH,
        gencode_version: str = GENCODE_VERSION,
        device=None,
    ):
        unknown = set(models) - set(MODELS)
        if unknown:
            raise ValueError(f"unknown model(s) {sorted(unknown)}; choose from {MODELS}")
        self.models = tuple(models)
        self.genome = Genome(gencode_version)
        self.gencode_version = gencode_version
        self.resolver = _TranscriptResolver(self.genome)
        self.ai_model, self.device = (
            load_ai_model(ai_model_path, device) if "ai" in self.models else (None, None)
        )
        self.b_plus_model = load_b_plus_model(b_plus_path) if "b-plus" in self.models else None

    def _targets(
        self, variant: ParsedVariant, gene_name: Optional[str], transcript_id: Optional[str]
    ) -> List[TranscriptModel]:
        if transcript_id:
            return [self.resolver.by_transcript_id(transcript_id)]
        if variant.kind == "hgvs_c" and variant.target:
            return [self.resolver.by_target(variant.target)]
        if gene_name:
            return [self.resolver.by_gene_name(gene_name)]
        if variant.kind == "hgvs_c":
            raise VariantError(f"{variant.text}: HGVS c. notation needs a gene or transcript")
        return self.resolver.overlapping(variant.chrom, variant.pos)

    def _score_ai(self, encoding: np.ndarray) -> float:
        sequence = torch.tensor(encoding, dtype=torch.float, device=self.device)[None]
        length = torch.tensor([encoding.shape[0]], dtype=torch.long, device=self.device)
        with torch.no_grad():
            return float(self.ai_model(sequence, length).squeeze().cpu())

    def _score_one(self, variant: ParsedVariant, model: TranscriptModel) -> Dict:
        edit = (
            _edit_from_genomic(model, variant)
            if variant.kind == "genomic"
            else _edit_from_hgvs(model, variant)
        )
        mutant = _apply_edit(model, edit)
        utr5 = model.utr5_length
        ptc_cds = mutant.ptc_mrna0 - utr5
        features = b_plus_features(mutant)
        strand = model.transcript.strand
        if edit.ref:
            genomic_position = min(
                model.mrna_to_genomic(edit.start), model.mrna_to_genomic(edit.end - 1)
            ) + 1
        else:  # insertion: 1-based genomic base the insertion precedes
            genomic_position = model.mrna_to_genomic(
                edit.start if strand == "+" else edit.start - 1
            ) + 1
        ref_genomic = edit.ref if strand == "+" else _reverse_complement(edit.ref)
        alt_genomic = edit.alt if strand == "+" else _reverse_complement(edit.alt)
        row = {
            "variant": variant.text,
            "gene_name": model.gene_name,
            "transcript_id": model.transcript.id,
            "transcript_selection": model.selection,
            "chrom": model.transcript.chrom,
            "genomic_position": genomic_position,
            "ref": ref_genomic or "-",
            "alt": alt_genomic or "-",
            "strand": strand,
            "hgvs_c": _format_hgvs(model, edit),
            "variant_type": _variant_type(edit),
            "ptc_cds_position": ptc_cds + 1,
            "ptc_codon_number": ptc_cds // 3 + 1,
            "ptc_codon": mutant.sequence[mutant.ptc_mrna0:mutant.ptc_mrna0 + 3],
            "cds_length": model.cds_length,
            "exon_number": features["exon_number"],
            "exon_count": features["exon_count"],
            "in_last_exon": bool(features["InLastExon"]),
            "distance_to_start_nt": features["gencode_v26_distance_from_translation_start_nt"],
            "distance_to_last_ejc_nt": (
                features["gencode_v26_distance_to_final_exon_exon_junction_nt"]
                if features["gencode_v26_downstream_coding_junction_count"] > 0
                else np.nan
            ),
            "ptc_exon_length_nt": features["gencode_v26_containing_transcript_exon_length_nt"],
        }
        if self.ai_model is not None:
            row["NMDetectiveAI"] = self._score_ai(six_track_encoding(mutant))
        if self.b_plus_model is not None:
            table = pd.DataFrame([{key: value for key, value in features.items()
                                   if key not in {"exon_number", "exon_count"}}])
            components = self.b_plus_model.predict_components(table).iloc[0]
            row["NMDetectiveBPlus"] = float(components["nmdetective_b_plus_prediction"])
            row["NMDetectiveBPlus_rule"] = components["nmdetective_b_plus_leaf"]
        row["status"] = "ok"
        row["error"] = ""
        return row

    def predict(
        self,
        variant: str,
        gene_name: Optional[str] = None,
        transcript_id: Optional[str] = None,
    ) -> List[Dict]:
        """Score one variant. Returns one dict per affected transcript.

        Raises ``VariantError`` if the variant cannot be scored.
        """
        parsed = parse_variant(variant)
        return [
            self._score_one(parsed, model)
            for model in self._targets(parsed, gene_name, transcript_id)
        ]

    def predict_many(
        self,
        variants: Iterable[str],
        gene_names: Optional[Iterable[Optional[str]]] = None,
        transcript_ids: Optional[Iterable[Optional[str]]] = None,
    ) -> pd.DataFrame:
        """Score many variants; failures are reported in ``status``/``error``."""
        variants = list(variants)
        gene_names = list(gene_names) if gene_names is not None else [None] * len(variants)
        transcript_ids = (
            list(transcript_ids) if transcript_ids is not None else [None] * len(variants)
        )
        rows = []
        for variant, gene_name, transcript_id in zip(variants, gene_names, transcript_ids):
            gene_name = gene_name if isinstance(gene_name, str) and gene_name else None
            transcript_id = (
                transcript_id if isinstance(transcript_id, str) and transcript_id else None
            )
            try:
                rows.extend(self.predict(variant, gene_name, transcript_id))
            except Exception as error:  # report per-variant failures, keep going
                logger.debug(f"{variant}: {error}")
                rows.append({
                    "variant": variant,
                    "gene_name": gene_name or "",
                    "transcript_id": transcript_id or "",
                    "status": "failed",
                    "error": str(error),
                })
        return pd.DataFrame(rows)


def _variant_type(edit: MRNAEdit) -> str:
    if edit.delta == 0:
        return "nonsense" if len(edit.ref) == 1 else "nonsense_mnv"
    return "frameshift" if edit.delta % 3 else "inframe_indel"


def _format_hgvs(model: TranscriptModel, edit: MRNAEdit) -> str:
    if not edit.ref:
        size = len(edit.alt)
        if model.sequence[edit.start - size:edit.start] == edit.alt:
            span = _hgvs_c(model, edit.start - size)
            if size > 1:
                span += f"_{_hgvs_c(model, edit.start - 1)}"
            return f"c.{span}dup"
        return f"c.{_hgvs_c(model, edit.start - 1)}_{_hgvs_c(model, edit.start)}ins{edit.alt}"
    span = _hgvs_c(model, edit.start)
    if edit.end - edit.start > 1:
        span += f"_{_hgvs_c(model, edit.end - 1)}"
    if not edit.alt:
        return f"c.{span}del"
    if len(edit.ref) == 1 and len(edit.alt) == 1:
        return f"c.{span}{edit.ref}>{edit.alt}"
    return f"c.{span}delins{edit.alt}"


# ── CLI ─────────────────────────────────────────────────────────────────────

_SUMMARY_COLUMNS = [
    "variant", "gene_name", "transcript_id", "hgvs_c", "variant_type",
    "ptc_codon_number", "exon_number", "exon_count",
    "NMDetectiveAI", "NMDetectiveBPlus", "NMDetectiveBPlus_rule", "status", "error",
]


def _read_variant_table(path: Path) -> pd.DataFrame:
    separator = "," if path.suffix.lower() == ".csv" else "\t"
    table = pd.read_csv(path, sep=separator, dtype=str, comment="#")
    if "variant" not in table.columns:
        raise typer.BadParameter(f"{path} needs a 'variant' column")
    for column in ("gene_name", "transcript_id"):
        if column not in table.columns:
            table[column] = None
    return table


def variant_command(
    variants: List[str] = typer.Argument(
        None,
        help="One or more variants, e.g. chr17:7674945:G:A or TP53:c.586C>T",
    ),
    input_file: Optional[Path] = typer.Option(
        None, "--input-file", "-i",
        help="TSV/CSV with a 'variant' column (optional 'gene_name', 'transcript_id').",
    ),
    gene_name: Optional[str] = typer.Option(
        None, help="Gene whose MANE Select (else longest coding) transcript to use."
    ),
    transcript_id: Optional[str] = typer.Option(
        None, help="Transcript to use, e.g. ENST00000269305 (version optional)."
    ),
    model: List[str] = typer.Option(
        list(MODELS), "--model", "-m", help="Model(s) to run: ai, b-plus."
    ),
    ai_model_path: str = typer.Option(
        str(DEFAULT_AI_MODEL_PATH), help="NMDetective-AI weights (.pt/.safetensors or hf://repo)."
    ),
    b_plus_path: str = typer.Option(
        str(DEFAULT_B_PLUS_PATH), help="NMDetective-B+ parameters (.json or hf://repo)."
    ),
    output: Optional[Path] = typer.Option(
        None, "--output", "-o", help="Write all result columns to this TSV/CSV file."
    ),
    gencode_version: str = typer.Option(GENCODE_VERSION, help="GenomeKit annotation."),
):
    """Predict NMD efficiency for individual PTC variants (nonsense or frameshift)."""
    if not variants and input_file is None:
        raise typer.BadParameter("give at least one variant or --input-file")

    names, transcripts, specs = [], [], []
    if input_file is not None:
        table = _read_variant_table(input_file)
        specs += table["variant"].tolist()
        names += table["gene_name"].tolist()
        transcripts += table["transcript_id"].tolist()
    for variant in variants or []:
        specs.append(variant)
        names.append(gene_name)
        transcripts.append(transcript_id)

    predictor = VariantPredictor(
        models=model,
        ai_model_path=ai_model_path,
        b_plus_path=b_plus_path,
        gencode_version=gencode_version,
    )
    results = predictor.predict_many(specs, names, transcripts)

    columns = [column for column in _SUMMARY_COLUMNS if column in results.columns]
    with pd.option_context("display.max_columns", None, "display.width", 200,
                           "display.float_format", "{:.3f}".format):
        typer.echo(results[columns].to_string(index=False))

    if output is not None:
        separator = "," if output.suffix.lower() == ".csv" else "\t"
        output.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(output, sep=separator, index=False)
        logger.info(f"Wrote {len(results)} rows to {output}")
    failed = int((results["status"] != "ok").sum())
    if failed:
        logger.warning(f"{failed} variant(s) could not be scored; see the 'error' column")
