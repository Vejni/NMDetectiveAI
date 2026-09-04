"""Generate genome-wide NMD predictions as BED, bedGraph, and bigWig tracks.

NMDetective-AI scores sequence-specific stop-gain variants, whereas
NMDetective-B+ scores the corresponding transcript geometry. Variant-level
predictions are written to BED. Predictions sharing a genomic nucleotide are
averaged for the bedGraph and bigWig signal tracks.
"""

import json
import numpy as np
import pandas as pd
import subprocess
import shutil
import tempfile
import torch
import typer
import urllib.request
from pathlib import Path
from torch.utils.data import DataLoader
from tqdm import tqdm
from loguru import logger
from genome_kit import Genome

from NMD.modeling.models.NMDetectiveAI import NMDetectiveAI
from NMD.modeling.models.NMDetectiveBPlus import NMDetectiveBPlus
from NMD.config import MODELS_DIR, GENCODE_VERSION, OUT_DIR, TABLES_DIR
from NMD.data.transcripts import (
    create_six_track_encoding,
    load_mane_select_transcript_ids,
    select_mane_or_longest_coding_transcript,
)
from NMD.modeling.TrainerConfig import TrainerConfig
from NMD.modeling.SequenceDataset import SequenceDataset
from NMD.utils import load_model, collate_fn

app = typer.Typer()

# ── UCSC tool paths (may live outside the active conda env) ──────────────────
_BEDGRAPH_TO_BIGWIG = shutil.which("bedGraphToBigWig") or "/home/mveiner/anaconda3/bin/bedGraphToBigWig"
B_PLUS_PARAMETERS = TABLES_DIR / "analysis" / "nmdetective_b_plus" / "fitted_parameters.json"
OUTPUT_DIR = OUT_DIR / "predictions"
MODEL_STEMS = {
    "ai": "NMDetectiveAI_stopgain_predictions",
    "b-plus": "NMDetectiveBPlus_stopgain_predictions",
}

# ── Stop-codon one-hot encodings ─────────────────────────────────────────────
_STOP_OHE = {
    "TAG": np.array([[0, 0, 0, 1], [1, 0, 0, 0], [0, 0, 1, 0]]),
    "TAA": np.array([[0, 0, 0, 1], [1, 0, 0, 0], [1, 0, 0, 0]]),
    "TGA": np.array([[0, 0, 0, 1], [0, 0, 1, 0], [1, 0, 0, 0]]),
}

_STOP_CODONS = {"TAG", "TAA", "TGA"}
_INDEX_NUC = {0: "A", 1: "C", 2: "G", 3: "T"}
_NUC_OHE = {
    "A": np.array([1, 0, 0, 0]),
    "C": np.array([0, 1, 0, 0]),
    "G": np.array([0, 0, 1, 0]),
    "T": np.array([0, 0, 0, 1]),
}


# ── Helper functions ─────────────────────────────────────────────────────────

def _setup_model(config: TrainerConfig):
    """Setup model and return (model, device)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NMDetectiveAI(
        hidden_dims=config.dnn_hidden_dims,
        dropout=config.dnn_dropout,
        random_init=config.random_init,
        use_mlm=config.Orthrus_MLM,
        activation_function=config.activation_function,
        use_layer_norm=config.use_layer_norm,
    ).to(device)
    return model, device


def _load_b_plus_model(parameters_path: Path = B_PLUS_PARAMETERS):
    """Restore a fitted NMDetective-B+ model from its parameter artifact."""
    if not parameters_path.exists():
        raise FileNotFoundError(
            f"NMDetective-B+ parameters not found at {parameters_path}. "
            "Run `python -m NMD.analysis.fit_nmdetective_b_plus` first."
        )
    with open(parameters_path) as handle:
        parameters = json.load(handle)

    thresholds = parameters["routing_thresholds"]
    model = NMDetectiveBPlus(
        start_threshold_nt=thresholds["start_threshold_nt"],
        long_exon_threshold_nt=thresholds["long_exon_threshold_nt"],
        ejc_threshold_nt=thresholds["ejc_threshold_nt"],
        ridge_penalty=parameters["ridge_penalty"],
    )
    model.training_leaf_counts_ = parameters["training_leaf_counts"]
    model.leaf_means_ = parameters["leaf_means"]
    model.start_parameters_ = parameters["start_sigmoid"]
    model.long_exon_coefficients_ = {
        name: parameters["long_exon_surface"][name]
        for name in ("intercept", "log_excess_length", "attenuated_position")
    }
    model.ejc_parameters_ = parameters["ejc_sigmoid"]
    model.is_fitted_ = True
    return model


def _predict_sequences_batched(model, sequences, device, batch_size=16):
    """Run batched model inference on a list of encoded sequences."""
    if not sequences:
        return []
    dummy_df = pd.DataFrame({"y": [0.0] * len(sequences)})
    dataset = SequenceDataset(dummy_df, sequences, label_col="y")
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=collate_fn)
    predictions = []
    with torch.no_grad():
        for batch_seqs, batch_lens, _ in loader:
            batch_seqs = batch_seqs.to(device)
            batch_lens = batch_lens.to(device)
            preds = model(batch_seqs, batch_lens).squeeze(-1)
            if preds.dim() == 0:
                predictions.append(float(preds.cpu()))
            else:
                predictions.extend(preds.cpu().tolist())
    return predictions


def _cds_to_genomic_positions(transcript):
    """Map each CDS nucleotide (in 5'→3' mRNA order) to its 0-based genomic coordinate."""
    strand = transcript.strand
    positions = []
    for cds in transcript.cdss:
        if strand == "+":
            positions.extend(range(cds.start, cds.end))
        else:
            positions.extend(range(cds.end - 1, cds.start - 1, -1))
    return positions


def _get_mane_select_transcripts(genome):
    """Return a list of MANE Select transcripts for *genome*.

    Uses the project's archived MANE v1.0 mapping and the same GENCODE-aware
    resolver as ``predict generate-all-mane-predictions``.

    Returns:
        list of genome_kit Transcript objects.
    """
    transcripts = []
    skipped = 0
    mane_transcript_ids = load_mane_select_transcript_ids()
    genes = [
        gene for gene in genome.genes
        if gene.name is not None and gene.type == "protein_coding"
    ]
    for gene in genes:
        transcript, _ = select_mane_or_longest_coding_transcript(
            gene, mane_transcript_ids
        )
        if transcript is None:
            skipped += 1
            continue
        transcripts.append(transcript)

    logger.info(
        f"Resolved {len(transcripts)} MANE-first transcripts "
        f"(skipped {skipped}) using the archived MANE mapping"
    )
    return transcripts


def _process_transcript(transcript, model, device, gencode_version, batch_size):
    """Predict NMD efficiency at every codon in *transcript*.

    Returns a list of (chrom, genomic_pos, prediction) tuples — one per CDS
    nucleotide — with each codon's three nucleotides sharing the mean
    prediction across the three stop-codon types.
    """
    cds_length = sum(len(c) for c in transcript.cdss)
    if cds_length > 30_000:
        logger.warning(
            f"Skipping {transcript.id}: CDS too long ({cds_length} nt)"
        )
        return []

    effective_batch_size = 1 if cds_length > 10_000 else batch_size

    tid = transcript.id.split(".")[0]
    try:
        wt_sequence = create_six_track_encoding(tid, gencode_version=gencode_version)
    except Exception as e:
        logger.debug(f"Skipping {transcript.id}: encoding failed ({e})")
        return []

    utr5_length = sum(len(u) for u in transcript.utr5s)
    n_codons = cds_length // 3
    genomic_pos_map = _cds_to_genomic_positions(transcript)
    chrom = transcript.chrom

    # Predict for all 3 stop codons at every codon position
    stop_predictions: dict[int, list[float]] = {}
    for stop_codon, stop_ohe in _STOP_OHE.items():
        sequences = []
        valid_indices = []
        for ci in range(n_codons):
            ptc_pos = utr5_length + ci * 3
            if ptc_pos + 3 > len(wt_sequence):
                break
            mutated = wt_sequence.copy()
            mutated[ptc_pos : ptc_pos + 3, :4] = stop_ohe
            sequences.append(mutated)
            valid_indices.append(ci)

        if not sequences:
            continue

        preds = _predict_sequences_batched(
            model, sequences, device, effective_batch_size
        )
        for ci, p in zip(valid_indices, preds):
            stop_predictions.setdefault(ci, []).append(p)

    # Average across stop codons → one value per codon → expand to 3 nt
    results = []
    for ci in range(n_codons):
        preds = stop_predictions.get(ci)
        if preds is None:
            continue
        mean_pred = sum(preds) / len(preds)
        for nt_offset in range(3):
            cds_nt = ci * 3 + nt_offset
            if cds_nt < len(genomic_pos_map):
                gpos = genomic_pos_map[cds_nt]
                results.append((chrom, gpos, mean_pred))

    return results


def _build_b_plus_features(transcript, n_codons):
    """Build fitted NMDetective-B+ geometry for each CDS codon start."""
    utr5_length = sum(len(interval) for interval in transcript.utr5s)
    positions = utr5_length + np.arange(n_codons) * 3
    exon_ends = np.cumsum([len(exon) for exon in transcript.exons])
    exon_starts = np.concatenate(([0], exon_ends[:-1]))
    exon_indices = np.searchsorted(exon_ends, positions, side="right")
    last_exon_start = exon_starts[-1]
    in_last_exon = positions >= last_exon_start
    return pd.DataFrame(
        {
            "InLastExon": in_last_exon,
            "gencode_v26_distance_from_translation_start_nt": (
                positions - utr5_length
            ),
            "gencode_v26_containing_transcript_exon_length_nt": (
                exon_ends[exon_indices] - exon_starts[exon_indices]
            ),
            "gencode_v26_distance_to_exon_5prime_end_nt": (
                positions - exon_starts[exon_indices]
            ),
            "gencode_v26_distance_to_final_exon_exon_junction_nt": np.maximum(
                last_exon_start - positions, 0
            ),
            "gencode_v26_downstream_coding_junction_count": (~in_last_exon).astype(int),
        }
    )


def _process_transcript_b_plus(transcript, model, _device, _gencode_version, _batch_size):
    """Predict NMDetective-B+ at every CDS codon and expand values to nucleotides."""
    cds_length = sum(len(cds) for cds in transcript.cdss)
    n_codons = cds_length // 3
    if not n_codons:
        return []
    predictions = model.predict(_build_b_plus_features(transcript, n_codons))
    genomic_positions = _cds_to_genomic_positions(transcript)
    results = []
    for codon_index, prediction in enumerate(predictions):
        for nucleotide_offset in range(3):
            cds_nucleotide = codon_index * 3 + nucleotide_offset
            if cds_nucleotide < len(genomic_positions):
                results.append(
                    (transcript.chrom, genomic_positions[cds_nucleotide], prediction)
                )
    return results


def _get_reachable_stops(codon_ohe):
    """Return the set of stop codons reachable by a single-nucleotide change.

    Args:
        codon_ohe: (3, 4) array — one-hot encoded codon (first 4 columns).

    Returns:
        List of unique stop codon strings reachable by exactly one SNV
        (e.g. ``["TAG", "TGA"]``).  Empty if the codon is already a stop.
    """
    wt_bases = [_INDEX_NUC[int(np.argmax(codon_ohe[i]))] for i in range(3)]
    wt_codon = "".join(wt_bases)
    if wt_codon in _STOP_CODONS:
        return []

    reachable = set()
    for pos in range(3):
        for alt in "ACGT":
            if alt == wt_bases[pos]:
                continue
            mut_bases = list(wt_bases)
            mut_bases[pos] = alt
            mut_codon = "".join(mut_bases)
            if mut_codon in _STOP_CODONS:
                reachable.add(mut_codon)
    return sorted(reachable)


def _process_transcript_snv(transcript, model, device, gencode_version, batch_size):
    """Predict NMD for every possible stop-gain SNV in *transcript*.

    For each codon, determines which stop codons are reachable by a single
    nucleotide change and predicts once per reachable stop type.  Each
    (codon, stop_type) pair becomes a separate set of entries so the BED
    carries per-stop-type predictions.

    Returns a list of dicts with keys: chrom, pos, prediction, gene_name,
    transcript_id, aa_position, ref_codon, mut_codon, strand.
    """
    cds_length = sum(len(c) for c in transcript.cdss)
    if cds_length > 30_000:
        logger.warning(
            f"Skipping {transcript.id}: CDS too long ({cds_length} nt)"
        )
        return []

    effective_batch_size = 1 if cds_length > 10_000 else batch_size

    tid = transcript.id.split(".")[0]
    try:
        wt_sequence = create_six_track_encoding(tid, gencode_version=gencode_version)
    except Exception as e:
        logger.debug(f"Skipping {transcript.id}: encoding failed ({e})")
        return []

    utr5_length = sum(len(u) for u in transcript.utr5s)
    n_codons = cds_length // 3
    genomic_pos_map = _cds_to_genomic_positions(transcript)
    chrom = transcript.chrom
    strand = transcript.strand
    gene_name = transcript.gene.name or tid

    # Collect one sequence per (codon, reachable stop type)
    sequences = []
    seq_info: list[tuple[int, str, str]] = []  # (codon_idx, ref_codon, mut_codon)

    for ci in range(n_codons):
        ptc_pos = utr5_length + ci * 3
        if ptc_pos + 3 > len(wt_sequence):
            break

        codon_ohe = wt_sequence[ptc_pos : ptc_pos + 3, :4]
        reachable = _get_reachable_stops(codon_ohe)
        if not reachable:
            continue

        ref_codon = "".join(
            _INDEX_NUC[int(np.argmax(codon_ohe[j]))] for j in range(3)
        )

        for stop in reachable:
            mutated = wt_sequence.copy()
            mutated[ptc_pos : ptc_pos + 3, :4] = _STOP_OHE[stop]
            sequences.append(mutated)
            seq_info.append((ci, ref_codon, stop))

    if not sequences:
        return []

    # Predict all at once
    preds = _predict_sequences_batched(
        model, sequences, device, effective_batch_size
    )

    # One result per (codon, stop_type) with all genomic positions
    results = []
    for (ci, ref_codon, mut_codon), pred in zip(seq_info, preds):
        positions = []
        for nt_offset in range(3):
            cds_nt = ci * 3 + nt_offset
            if cds_nt < len(genomic_pos_map):
                positions.append(genomic_pos_map[cds_nt])
        if positions:
            results.append({
                "chrom": chrom,
                "positions": positions,
                "prediction": pred,
                "gene_name": gene_name,
                "transcript_id": transcript.id,
                "aa_position": ci + 1,
                "ref_codon": ref_codon,
                "mut_codon": mut_codon,
                "strand": strand,
            })

    return results


def _process_transcript_b_plus_snv(
    transcript, model, _device, gencode_version, _batch_size
):
    """Predict B+ once per codon and emit each reachable stop-gain SNV."""
    cds_length = sum(len(cds) for cds in transcript.cdss)
    n_codons = cds_length // 3
    if not n_codons:
        return []
    transcript_id = transcript.id.split(".")[0]
    try:
        wild_type = create_six_track_encoding(
            transcript_id, gencode_version=gencode_version
        )
    except Exception as error:
        logger.debug(f"Skipping {transcript.id}: encoding failed ({error})")
        return []

    predictions = model.predict(_build_b_plus_features(transcript, n_codons))
    utr5_length = sum(len(interval) for interval in transcript.utr5s)
    genomic_positions = _cds_to_genomic_positions(transcript)
    gene_name = transcript.gene.name or transcript_id
    results = []
    for codon_index, prediction in enumerate(predictions):
        sequence_position = utr5_length + codon_index * 3
        codon_ohe = wild_type[sequence_position : sequence_position + 3, :4]
        if len(codon_ohe) != 3:
            continue
        reference_codon = "".join(
            _INDEX_NUC[int(np.argmax(codon_ohe[position]))]
            for position in range(3)
        )
        positions = genomic_positions[codon_index * 3 : codon_index * 3 + 3]
        for stop_codon in _get_reachable_stops(codon_ohe):
            results.append(
                {
                    "chrom": transcript.chrom,
                    "positions": positions,
                    "prediction": float(prediction),
                    "gene_name": gene_name,
                    "transcript_id": transcript.id,
                    "aa_position": codon_index + 1,
                    "ref_codon": reference_codon,
                    "mut_codon": stop_codon,
                    "strand": transcript.strand,
                }
            )
    return results


def _get_chrom_sizes(tmp_dir):
    """Return local hg38 chromosome sizes, downloading them only if absent."""
    chrom_sizes = OUTPUT_DIR / "hg38.chrom.sizes"
    if chrom_sizes.exists():
        return chrom_sizes
    downloaded = tmp_dir / "hg38.chrom.sizes"
    urllib.request.urlretrieve(
        "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.chrom.sizes",
        str(downloaded),
    )
    shutil.copy2(downloaded, chrom_sizes)
    return chrom_sizes


# ── Main entry point ─────────────────────────────────────────────────────────

@app.command()
def generate(
    gencode_version: str = GENCODE_VERSION,
    batch_size: int = 16,
    max_genes: int = 0,
    model_name: str = typer.Option(
        "ai",
        "--model",
        help="Prediction model: 'ai' or 'b-plus'.",
    ),
    mode: str = typer.Option(
        "snv",
        help="'snv': predict each stop-gain SNV (faster, biologically realistic). "
             "'codon': replace entire codon with TAG/TAA/TGA and average.",
    ),
):
    """Generate genome-wide NMD predictions for MANE Select transcripts.

    Two prediction modes are available:

    - **snv** (default): For each codon, find every single-nucleotide change
      that creates a stop codon, mutate only that nucleotide, predict, and
      average across SNVs.  Codons with no possible stop-gain SNV are skipped,
      making this mode faster.

    - **codon**: Replace the entire codon with each of TAG / TAA / TGA, predict
      all three, and average.  Every codon gets a prediction.

    Args:
        gencode_version: GENCODE annotation version (default from config).
        batch_size: Inference batch size.
        max_genes: Process at most this many genes (0 = all; useful for testing).
        model_name: Prediction model, either 'ai' or 'b-plus'.
        mode: Prediction mode — 'snv' or 'codon'.
    """
    if model_name not in MODEL_STEMS:
        raise typer.BadParameter(
            f"model must be 'ai' or 'b-plus', got '{model_name}'"
        )
    if mode not in ("snv", "codon"):
        raise typer.BadParameter(f"mode must be 'snv' or 'codon', got '{mode}'")

    process_functions = {
        ("ai", "snv"): _process_transcript_snv,
        ("ai", "codon"): _process_transcript,
        ("b-plus", "snv"): _process_transcript_b_plus_snv,
        ("b-plus", "codon"): _process_transcript_b_plus,
    }
    process_fn = process_functions[(model_name, mode)]
    logger.info(f"Prediction model: {model_name}; mode: {mode}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp())

    try:
        # ── 1. Model ──────────────────────────────────────────────────────
        if model_name == "ai":
            config = TrainerConfig()
            model, device = _setup_model(config)
            load_model(model, MODELS_DIR / "NMDetectiveAI.pt", device=device)
            model.eval()
            logger.info(f"NMDetective-AI loaded on {device}")
        else:
            model = _load_b_plus_model()
            device = None
            logger.info(f"NMDetective-B+ loaded from {B_PLUS_PARAMETERS}")

        # ── 2. Genome ─────────────────────────────────────────────────────
        genome = Genome(gencode_version)
        logger.info(f"Found {sum(1 for g in genome.genes if g.type == 'protein_coding')} protein-coding genes")

        # ── 3. MANE Select transcripts ────────────────────────────────────
        mane_transcripts = _get_mane_select_transcripts(genome)

        if max_genes > 0:
            mane_transcripts = mane_transcripts[:max_genes]
            logger.info(f"Test mode: processing only {max_genes} genes")

        # ── 4. Predict every MANE transcript → raw bedGraph ───────────────
        raw_bg = tmp_dir / "raw.bedGraph"
        raw_bed = tmp_dir / "raw.bed" if mode == "snv" else None
        processed = 0
        skipped = 0
        total_entries = 0

        bed_fh = open(raw_bed, "w") if raw_bed else None
        try:
            with open(raw_bg, "w") as fh:
                for transcript in tqdm(mane_transcripts, desc="Processing MANE genes"):
                    gene_name = transcript.gene.name or transcript.id

                    try:
                        results = process_fn(
                            transcript, model, device, gencode_version, batch_size
                        )
                        if mode == "snv":
                            for r in results:
                                # bedGraph: one row per nucleotide
                                for gpos in r["positions"]:
                                    fh.write(
                                        f"{r['chrom']}\t{gpos}\t{gpos + 1}"
                                        f"\t{r['prediction']:.4f}\n"
                                    )
                                # BED: one row per (codon, stop type)
                                bed_start = min(r["positions"])
                                bed_end = max(r["positions"]) + 1
                                bed_score = round(
                                    np.clip(r["prediction"], 0.0, 1.0) * 1000
                                )
                                bed_fh.write(
                                    f"{r['chrom']}\t{bed_start}\t{bed_end}"
                                    f"\t{r['gene_name']}:{r['ref_codon']}{r['aa_position']}{r['mut_codon']}"
                                    f"\t{bed_score}"
                                    f"\t{r['strand']}"
                                    f"\t{bed_start}\t{bed_end}"
                                    f"\t0,0,0"
                                    f"\t{r['prediction']:.4f}"
                                    f"\t{r['gene_name']}"
                                    f"\t{r['transcript_id']}"
                                    f"\t{r['aa_position']}"
                                    f"\t{r['ref_codon']}"
                                    f"\t{r['mut_codon']}\n"
                                )
                        else:
                            for chrom, gpos, pred in results:
                                fh.write(f"{chrom}\t{gpos}\t{gpos + 1}\t{pred:.4f}\n")
                        total_entries += len(results)
                        if results:
                            processed += 1
                    except Exception as e:
                        logger.debug(f"Skipping {gene_name}: {e}")
                        skipped += 1
        finally:
            if bed_fh:
                bed_fh.close()

        logger.info(
            f"Processed {processed} genes, skipped {skipped}, "
            f"wrote {total_entries} prediction records"
        )
        if total_entries == 0:
            raise RuntimeError("No prediction records were generated")

        # ── 5. Sort and deduplicate (mean for overlapping genes) ──────────
        sorted_bg = tmp_dir / "sorted.bedGraph"
        subprocess.run(
            ["sort", "-k1,1", "-k2,2n", str(raw_bg), "-o", str(sorted_bg)],
            check=True,
        )

        deduped_bg = tmp_dir / "deduped.bedGraph"
        awk_script = (
            '{'
            '  key=$1"\\t"$2"\\t"$3;'
            '  if (key == prev) { sum += $4; n++ }'
            '  else {'
            '    if (NR > 1) print prev"\\t"sum/n;'
            '    prev = key; sum = $4; n = 1'
            '  }'
            '}'
            'END { if (n > 0) print prev"\\t"sum/n }'
        )
        with open(deduped_bg, "w") as out:
            subprocess.run(
                ["awk", "-F\t", awk_script, str(sorted_bg)],
                stdout=out,
                check=True,
            )
        logger.info("bedGraph sorted and deduplicated")

        # ── 6. Preserve bedGraph and load chromosome sizes ────────────────
        stem = MODEL_STEMS[model_name]
        bedgraph_path = OUTPUT_DIR / f"{stem}.bedGraph"
        temporary_bedgraph = OUTPUT_DIR / f".{stem}.bedGraph.tmp"
        shutil.copy2(deduped_bg, temporary_bedgraph)
        temporary_bedgraph.replace(bedgraph_path)
        logger.success(f"bedGraph written to {bedgraph_path}")
        chrom_sizes = _get_chrom_sizes(tmp_dir)

        # ── 7. bedGraph → bigWig ─────────────────────────────────────────
        temporary_bw = OUTPUT_DIR / f".{stem}.bw.tmp"
        temporary_bw.unlink(missing_ok=True)
        subprocess.run(
            [
                _BEDGRAPH_TO_BIGWIG,
                str(deduped_bg),
                str(chrom_sizes),
                str(temporary_bw),
            ],
            check=True,
        )
        bw_path = OUTPUT_DIR / f"{stem}.bw"
        temporary_bw.replace(bw_path)
        logger.success(f"bigWig written to {bw_path}")

        # ── 8. Save BED with header ──────────────────────────────────────
        temporary_bed = OUTPUT_DIR / f".{stem}.bed.tmp"
        if mode == "snv":
            # Sort enriched BED by chrom, start
            sorted_bed = tmp_dir / "sorted.bed"
            subprocess.run(
                ["sort", "-k1,1", "-k2,2n", str(raw_bed), "-o", str(sorted_bed)],
                check=True,
            )
            header = (
                "#chrom\tchromStart\tchromEnd\tname\tscore\tstrand"
                "\tthickStart\tthickEnd\titemRgb"
                "\tprediction\tgeneName\ttranscriptId\taaPosition\trefCodon\tmutCodon\n"
            )
            with open(temporary_bed, "w") as out_fh, open(sorted_bed) as in_fh:
                out_fh.write(header)
                shutil.copyfileobj(in_fh, out_fh)
        else:
            with open(temporary_bed, "w") as out_fh, open(deduped_bg) as in_fh:
                out_fh.write("#chrom\tchromStart\tchromEnd\tprediction\n")
                shutil.copyfileobj(in_fh, out_fh)
        bed_path = OUTPUT_DIR / f"{stem}.bed"
        temporary_bed.replace(bed_path)
        logger.success(f"BED written to {bed_path}")

        # ── 9. Summary stats ─────────────────────────────────────────────
        n_lines = sum(1 for _ in open(deduped_bg))
        logger.info(f"Final track: {n_lines} unique genomic positions")

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@app.command()
def generate_from_csvs(
    gencode_version: str = GENCODE_VERSION,
):
    """Generate bigWig from pre-computed per-gene CSV predictions in GW.

    Reads the per-transcript TAG-only PTC prediction CSVs produced by
    ``predict generate-all-mane-predictions``, maps CDS positions back to
    genomic coordinates, expands each codon to 3 nucleotides, and writes
    a bigWig + BED.
    """
    csv_dir = TABLES_DIR / "GW"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp())

    try:
        # ── 1. Genome ─────────────────────────────────────────────────────
        genome = Genome(gencode_version)
        logger.info(f"Loaded genome {gencode_version}")

        # ── 2. Collect all CSV files ──────────────────────────────────────
        csv_files = sorted(csv_dir.glob("*_ptc_predictions.csv"))
        logger.info(f"Found {len(csv_files)} prediction CSVs in {csv_dir}")

        # ── 3. Process each CSV → bedGraph entries ────────────────────────
        raw_bg = tmp_dir / "raw.bedGraph"
        processed = 0
        skipped = 0
        total_entries = 0

        with open(raw_bg, "w") as fh:
            for csv_path in tqdm(csv_files, desc="Processing CSVs"):
                try:
                    df = pd.read_csv(csv_path)
                except Exception as e:
                    logger.debug(f"Failed to read {csv_path.name}: {e}")
                    skipped += 1
                    continue

                if df.empty:
                    skipped += 1
                    continue

                tid_full = df["transcript_id"].iloc[0]
                tid_base = tid_full.split(".")[0]

                # Look up transcript
                try:
                    transcript = genome.transcripts[tid_base]
                except (KeyError, Exception):
                    logger.debug(f"Transcript {tid_full} not found in {gencode_version}")
                    skipped += 1
                    continue

                if not transcript.cdss:
                    logger.debug(f"Transcript {tid_full} has no CDS")
                    skipped += 1
                    continue

                utr5_length = sum(len(u) for u in transcript.utr5s) if transcript.utr5s else 0
                genomic_pos_map = _cds_to_genomic_positions(transcript)
                chrom = transcript.chrom

                for _, row in df.iterrows():
                    ptc_pos = int(row["ptc_position"])
                    pred = float(row["prediction"])

                    # Reverse: ptc_position = utr5_length + codon_idx*3 + 1
                    codon_idx = (ptc_pos - 1 - utr5_length) // 3
                    if codon_idx < 0:
                        continue

                    # Expand codon to 3 nucleotide positions
                    for nt_offset in range(3):
                        cds_nt = codon_idx * 3 + nt_offset
                        if cds_nt < len(genomic_pos_map):
                            gpos = genomic_pos_map[cds_nt]
                            fh.write(f"{chrom}\t{gpos}\t{gpos + 1}\t{pred:.4f}\n")
                            total_entries += 1

                processed += 1

        logger.info(
            f"Processed {processed} transcripts, skipped {skipped}, "
            f"wrote {total_entries} bedGraph entries"
        )

        # ── 4. Sort and deduplicate ───────────────────────────────────────
        sorted_bg = tmp_dir / "sorted.bedGraph"
        subprocess.run(
            ["sort", "-k1,1", "-k2,2n", str(raw_bg), "-o", str(sorted_bg)],
            check=True,
        )

        deduped_bg = tmp_dir / "deduped.bedGraph"
        awk_script = (
            '{'
            '  key=$1"\\t"$2"\\t"$3;'
            '  if (key == prev) { sum += $4; n++ }'
            '  else {'
            '    if (NR > 1) print prev"\\t"sum/n;'
            '    prev = key; sum = $4; n = 1'
            '  }'
            '}'
            'END { if (n > 0) print prev"\\t"sum/n }'
        )
        with open(deduped_bg, "w") as out:
            subprocess.run(
                ["awk", "-F\t", awk_script, str(sorted_bg)],
                stdout=out,
                check=True,
            )
        logger.info("bedGraph sorted and deduplicated")

        # ── 5. Chromosome sizes ───────────────────────────────────────────
        chrom_sizes = tmp_dir / "hg38.chrom.sizes"
        urllib.request.urlretrieve(
            "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.chrom.sizes",
            str(chrom_sizes),
        )

        # ── 6. bedGraph → bigWig ─────────────────────────────────────────
        bw_path = OUTPUT_DIR / "NMDetectiveAI_GW.bw"
        subprocess.run(
            [_BEDGRAPH_TO_BIGWIG, str(deduped_bg), str(chrom_sizes), str(bw_path)],
            check=True,
        )
        logger.success(f"bigWig written to {bw_path}")

        # ── 7. Save BED with header ──────────────────────────────────────
        bed_path = OUTPUT_DIR / "NMDetectiveAI_GW.bed"
        with open(bed_path, "w") as out_fh, open(deduped_bg) as in_fh:
            out_fh.write("#chrom\tchromStart\tchromEnd\tprediction\n")
            shutil.copyfileobj(in_fh, out_fh)
        logger.success(f"BED written to {bed_path}")

        # ── 8. Summary stats ─────────────────────────────────────────────
        n_lines = sum(1 for _ in open(deduped_bg))
        logger.info(f"Final track: {n_lines} unique genomic positions")

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    app()
