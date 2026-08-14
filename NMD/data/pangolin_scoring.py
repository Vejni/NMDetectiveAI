"""
Score PTC variants with Pangolin to obtain splice-altering (splice gain/loss) scores.

Pangolin (https://github.com/tkzeng/Pangolin, Zeng & Li, Genome Biology 2022) is a CNN that
predicts splice site strength directly from sequence. Rather than going through Pangolin's own
CLI (which needs a plain-text reference FASTA + a gffutils annotation database), this module
reuses Pangolin's underlying model/scoring functions directly and pulls genomic sequence windows
via `genome_kit` (the same GENCODE build already used everywhere else in this project), so no
extra reference-genome download is required.

Pangolin package location: cloned + `pip install -e .`'d from
/g/strcombio/fsupek_franklin/mveiner/Data/tools/Pangolin into the `NMD` conda env.

Variants are scored at the level of `data/interim/PTC/*.csv` (already deduplicated to ~one row
per variant/transcript pair), not `data/raw/PTC/*.txt` (which has one row per sample instance and
would massively over-count the same variant).
"""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import typer
from loguru import logger
from tqdm import tqdm
import genome_kit as gk

from NMD.config import INTERIM_DATA_DIR, FIGURES_DIR, GENCODE_VERSION

app = typer.Typer()

D_DEFAULT = 50  # window (nt) on either side of the variant for which scores are reported
FLANK = 5000  # extra flanking context needed on each side for the CNN's receptive field
TISSUE_CHANNELS = [1, 4, 7, 10]  # P(splice) channel index for heart/liver/brain/testis


def _load_pangolin_models(device: torch.device):
    """Load the 12 Pangolin models (4 tissues x 3 replicates), matching pangolin.pangolin.main()."""
    from pangolin.model import Pangolin, L, W, AR
    from importlib.resources import files

    models = []
    for i in [0, 2, 4, 6]:
        for j in range(1, 4):
            model = Pangolin(L, W, AR)
            weights_path = files("pangolin").joinpath(f"models/final.{j}.{i}.3.v2")
            weights = torch.load(str(weights_path), map_location=device)
            model.load_state_dict(weights)
            model.to(device)
            model.eval()
            models.append(model)
    logger.info(f"Loaded {len(models)} Pangolin models onto {device}")
    return models


def _build_transcript_index(genome: gk.Genome) -> dict:
    """Map unversioned transcript ID -> transcript object, built once for fast lookup."""
    return {t.id.split(".")[0]: t for t in genome.transcripts}


def _annovar_to_vcf(genome: gk.Genome, chrom: str, pos: int, ref: str, alt: str):
    """
    Convert an ANNOVAR-style variant (1-based `pos`, `-` used for pure insertions/deletions) into
    a VCF-style (pos, ref, alt) triplet with an explicit anchor base, as required by Pangolin.
    """
    if alt == "-":  # deletion: Ref = deleted bases, anchor is the base immediately before
        anchor_pos = pos - 1
        anchor = genome.dna(gk.Interval(chrom, "+", anchor_pos - 1, anchor_pos, genome))
        return anchor_pos, anchor + ref, anchor
    elif ref == "-":  # insertion: anchor is the base immediately before the insertion point
        anchor_pos = pos
        anchor = genome.dna(gk.Interval(chrom, "+", anchor_pos - 1, anchor_pos, genome))
        return anchor_pos, anchor, anchor + alt
    else:  # SNV / MNV, no anchor needed
        return pos, ref, alt


def _extract_windows(genome: gk.Genome, chrom: str, vcf_pos: int, vcf_ref: str, vcf_alt: str, d: int):
    """Extract the ref/alt genomic sequence windows Pangolin needs (FLANK+d nt on either side)."""
    flank = FLANK + d
    start0 = (vcf_pos - 1) - flank
    end0 = (vcf_pos - 1 + len(vcf_ref)) + flank
    ivl = gk.Interval(chrom, "+", start0, end0, genome)
    seq = genome.dna(ivl)
    offset = flank
    if seq[offset : offset + len(vcf_ref)] != vcf_ref:
        raise ValueError(
            f"Ref mismatch at {chrom}:{vcf_pos} - genome has "
            f"'{seq[offset:offset + len(vcf_ref)]}', expected '{vcf_ref}'"
        )
    alt_seq = seq[:offset] + vcf_alt + seq[offset + len(vcf_ref) :]
    return seq, alt_seq


def _one_hot_encode(seq: str, strand: str) -> np.ndarray:
    """Same encoding as pangolin.pangolin.one_hot_encode (reverse-complements for '-' strand)."""
    in_map = np.asarray([[0, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    s = seq.upper().replace("A", "1").replace("C", "2").replace("G", "3").replace("T", "4").replace("N", "0")
    if strand == "+":
        arr = np.asarray(list(map(int, list(s))))
    else:
        arr = np.asarray(list(map(int, list(s[::-1]))))
        arr = (5 - arr) % 5
    return in_map[arr.astype("int8")]


def _batched_snv_scores(ref_seqs, alt_seqs, strands, d: int, models, device, batch_size: int = 256):
    """
    Vectorized scoring for the common case where ref and alt are both single bases (SNVs), so no
    ref/alt length-alignment padding is required (unlike indels). Returns, per variant, the loss
    and gain score tracks (length 2*d+1, centered on the variant).
    """
    n = len(ref_seqs)
    loss_out = np.zeros((n, 2 * d + 1), dtype=np.float32)
    gain_out = np.zeros((n, 2 * d + 1), dtype=np.float32)
    strands = np.asarray(strands)

    for start in tqdm(range(0, n, batch_size), desc="Pangolin (batched SNVs)"):
        end = min(start + batch_size, n)
        batch_strand = strands[start:end]
        ref_enc = np.stack([_one_hot_encode(s, "+").T for s in ref_seqs[start:end]])
        alt_enc = np.stack([_one_hot_encode(s, "+").T for s in alt_seqs[start:end]])
        ref_t = torch.from_numpy(ref_enc).float().to(device)
        alt_t = torch.from_numpy(alt_enc).float().to(device)

        minus_mask = batch_strand == "-"
        tissue_scores = []
        for j in range(4):
            idx = TISSUE_CHANNELS[j]
            reps = []
            for model in models[3 * j : 3 * j + 3]:
                with torch.no_grad():
                    ref_out = model(ref_t)[:, idx, :].cpu().numpy()
                    alt_out = model(alt_t)[:, idx, :].cpu().numpy()
                diff = alt_out - ref_out
                if minus_mask.any():
                    diff[minus_mask] = diff[minus_mask][:, ::-1]
                reps.append(diff)
            tissue_scores.append(np.mean(reps, axis=0))
        tissue_scores = np.stack(tissue_scores, axis=0)  # (4, batch_n, L_out)
        loss_out[start:end] = tissue_scores.min(axis=0)
        gain_out[start:end] = tissue_scores.max(axis=0)

    return loss_out, gain_out


def _indel_score(ref_seq: str, alt_seq: str, strand: str, d: int, models):
    """Fallback per-variant scoring for indels, reusing Pangolin's own (tested) alignment logic."""
    from pangolin.pangolin import compute_score

    return compute_score(ref_seq, alt_seq, strand, d, models)


def _summarize(loss: np.ndarray, gain: np.ndarray, d: int, exclude_start: Optional[int] = None, exclude_end: Optional[int] = None):
    """
    Reduce a (loss, gain) score track to a single variant-level record.

    For deletions, Pangolin's own `compute_score` zero-pads the (shorter) alt track at the
    deleted positions to align lengths with the ref track before diffing. This makes
    `alt - ref` trivially equal to `-ref_baseline` at those positions - a fabricated "loss"
    that reflects the deleted bases no longer existing, not genuine splice disruption. Pass
    `exclude_start`/`exclude_end` (inclusive, 0-based indices into `loss`/`gain`) to mask that
    fabricated span out of the argmin/argmax search for deletions.
    """
    loss_search, gain_search = loss, gain
    if exclude_start is not None:
        loss_search = loss.copy()
        gain_search = gain.copy()
        loss_search[exclude_start : exclude_end + 1] = 0.0
        gain_search[exclude_start : exclude_end + 1] = 0.0
    max_loss_idx = int(np.argmin(loss_search))
    max_gain_idx = int(np.argmax(gain_search))
    max_loss = float(loss[max_loss_idx])
    max_gain = float(gain[max_gain_idx])
    if abs(max_loss) >= abs(max_gain):
        max_abs, max_abs_pos = max_loss, max_loss_idx - d
    else:
        max_abs, max_abs_pos = max_gain, max_gain_idx - d
    return max_loss, max_gain, max_abs, max_abs_pos


def _score_ptc_dataset_impl(
    name: str,
    d: int,
    batch_size: int,
    output_dir: Optional[Path],
):
    """Implementation for scoring one dataset; used by both CLI and internal callers."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    input_csv = INTERIM_DATA_DIR / "PTC" / f"{name}.csv"
    df = pd.read_csv(input_csv, usecols=["gene_id", "transcript_id", "chr", "start_pos", "Ref", "Alt"])
    n_total = len(df)
    df = df.drop_duplicates(subset=["chr", "start_pos", "Ref", "Alt", "transcript_id"]).reset_index(drop=True)
    logger.info(f"{name}: {n_total} rows -> {len(df)} unique (chr,pos,ref,alt,transcript) after dedup")

    genome = gk.Genome(GENCODE_VERSION)
    tx_by_id = _build_transcript_index(genome)
    df["strand"] = df["transcript_id"].map(lambda t: tx_by_id[t].strand if t in tx_by_id else None)
    n_missing_tx = df["strand"].isna().sum()
    if n_missing_tx:
        logger.warning(f"{n_missing_tx} rows have a transcript_id not found in {GENCODE_VERSION}; dropping them")
    df = df.dropna(subset=["strand"]).reset_index(drop=True)

    models = _load_pangolin_models(device)

    # Convert to VCF representation + extract sequence windows; separate SNVs (batchable) from
    # indels (ref_len != alt_len, need Pangolin's own padding/alignment logic, done per-variant).
    vcf_pos, vcf_ref, vcf_alt, ref_seq, alt_seq, error = [], [], [], [], [], []
    for row in tqdm(df.itertuples(), total=len(df), desc="Extracting sequence windows"):
        try:
            p, r, a = _annovar_to_vcf(genome, row.chr, int(row.start_pos), row.Ref, row.Alt)
            rseq, aseq = _extract_windows(genome, row.chr, p, r, a, d)
            vcf_pos.append(p)
            vcf_ref.append(r)
            vcf_alt.append(a)
            ref_seq.append(rseq)
            alt_seq.append(aseq)
            error.append(None)
        except Exception as e:  # chromosome-end edge cases, ref mismatches, etc.
            vcf_pos.append(None)
            vcf_ref.append(None)
            vcf_alt.append(None)
            ref_seq.append(None)
            alt_seq.append(None)
            error.append(str(e))

    df["vcf_pos"], df["vcf_ref"], df["vcf_alt"] = vcf_pos, vcf_ref, vcf_alt
    df["_ref_seq"], df["_alt_seq"], df["pangolin_error"] = ref_seq, alt_seq, error

    ok = df["pangolin_error"].isna()
    logger.info(f"{ok.sum()}/{len(df)} variants had valid sequence windows extracted")

    max_loss = np.full(len(df), np.nan)
    max_gain = np.full(len(df), np.nan)
    max_abs = np.full(len(df), np.nan)
    max_abs_pos = np.full(len(df), np.nan)

    is_snv = ok & (df["vcf_ref"].str.len() == 1) & (df["vcf_alt"].str.len() == 1)
    snv_idx = df.index[is_snv].tolist()
    if snv_idx:
        loss_arr, gain_arr = _batched_snv_scores(
            df.loc[snv_idx, "_ref_seq"].tolist(),
            df.loc[snv_idx, "_alt_seq"].tolist(),
            df.loc[snv_idx, "strand"].tolist(),
            d,
            models,
            device,
            batch_size,
        )
        for local_i, global_i in enumerate(snv_idx):
            ml, mg, ma, mp = _summarize(loss_arr[local_i], gain_arr[local_i], d)
            max_loss[global_i], max_gain[global_i], max_abs[global_i], max_abs_pos[global_i] = ml, mg, ma, mp

    deletion_masked = np.zeros(len(df), dtype=bool)
    indel_idx = df.index[ok & ~is_snv].tolist()
    for global_i in tqdm(indel_idx, desc="Pangolin (indels, per-variant)"):
        row = df.loc[global_i]
        try:
            loss, gain = _indel_score(row["_ref_seq"], row["_alt_seq"], row["strand"], d, models)
            loss, gain = np.asarray(loss), np.asarray(gain)
            ref_len, alt_len = len(row["vcf_ref"]), len(row["vcf_alt"])
            exclude_start = exclude_end = None
            if ref_len > alt_len:  # deletion: mask the zero-padded (fabricated) span
                ndiff = ref_len - alt_len
                exclude_start = d + 1
                exclude_end = min(d + ndiff, len(loss) - 1)
                deletion_masked[global_i] = True
            ml, mg, ma, mp = _summarize(loss, gain, d, exclude_start, exclude_end)
            max_loss[global_i], max_gain[global_i], max_abs[global_i], max_abs_pos[global_i] = ml, mg, ma, mp
        except Exception as e:
            df.loc[global_i, "pangolin_error"] = str(e)

    df["pangolin_max_loss"] = max_loss
    df["pangolin_max_gain"] = max_gain
    df["pangolin_max_abs"] = max_abs
    df["pangolin_max_abs_pos"] = max_abs_pos
    df["pangolin_deletion_span_masked"] = deletion_masked
    df = df.drop(columns=["_ref_seq", "_alt_seq"])

    out_dir = output_dir or (INTERIM_DATA_DIR / "PTC")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{name}_pangolin.csv"
    df.to_csv(out_path, index=False)
    logger.success(f"Saved Pangolin scores for {name} -> {out_path}")
    return df


@app.command()
def score_ptc_dataset(
    name: str = typer.Argument(..., help="Dataset name: somatic_TCGA, germline_TCGA, or GTEx"),
    d: int = typer.Option(D_DEFAULT, help="Window (nt) on either side of the variant to score"),
    batch_size: int = typer.Option(256, help="Batch size for the vectorized SNV scoring path"),
    output_dir: Optional[Path] = typer.Option(None, help="Output directory (default: data/interim/PTC)"),
):
    """Score all variants in data/interim/PTC/{name}.csv with Pangolin."""
    return _score_ptc_dataset_impl(name=name, d=d, batch_size=batch_size, output_dir=output_dir)


@app.command()
def score_all(
    d: int = typer.Option(D_DEFAULT, help="Window (nt) on either side of the variant to score"),
    batch_size: int = typer.Option(256, help="Batch size for the vectorized SNV scoring path"),
):
    """Score somatic_TCGA, germline_TCGA, and GTEx interim PTC datasets with Pangolin."""
    for name in ["somatic_TCGA", "germline_TCGA", "GTEx"]:
        _score_ptc_dataset_impl(name=name, d=d, batch_size=batch_size, output_dir=None)


def _internal_splice_boundaries(tr) -> list:
    """Genomic (1-based) positions of internal exon-exon junctions (excludes TSS/TES ends)."""
    exons = sorted(tr.exons, key=lambda e: e.start)
    if len(exons) < 2:
        return []
    boundaries = []
    for e in exons[:-1]:
        boundaries.append(e.end)  # 0-based end == 1-based position of last base of the exon
    for e in exons[1:]:
        boundaries.append(e.start + 1)  # 1-based position of first base of the next exon
    return boundaries


@app.command()
def sanity_check(
    name: str = typer.Argument("somatic_TCGA", help="Dataset name: somatic_TCGA, germline_TCGA, or GTEx"),
):
    """
    Sanity check: Pangolin |score| should be larger for variants closer to a real splice junction.
    Merges the Pangolin scores back with each variant's distance to the nearest exon-exon junction
    of its own transcript, reports the correlation, and saves a scatter/box plot.
    """
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr

    scores_path = INTERIM_DATA_DIR / "PTC" / f"{name}_pangolin.csv"
    if not scores_path.exists():
        raise FileNotFoundError(f"{scores_path} not found - run `score-ptc-dataset {name}` first")
    df = pd.read_csv(scores_path)
    df = df.dropna(subset=["pangolin_max_abs", "vcf_pos"]).reset_index(drop=True)

    genome = gk.Genome(GENCODE_VERSION)
    tx_by_id = _build_transcript_index(genome)

    distances = []
    for row in tqdm(df.itertuples(), total=len(df), desc="Computing distance-to-splice-site"):
        tr = tx_by_id.get(row.transcript_id)
        if tr is None:
            distances.append(np.nan)
            continue
        boundaries = _internal_splice_boundaries(tr)
        if not boundaries:
            distances.append(np.nan)
            continue
        distances.append(min(abs(row.vcf_pos - b) for b in boundaries))
    df["dist_to_splice_junction"] = distances
    df = df.dropna(subset=["dist_to_splice_junction"]).reset_index(drop=True)

    rho, pval = spearmanr(df["dist_to_splice_junction"], df["pangolin_max_abs"].abs())
    logger.info(
        f"{name}: Spearman rho(|pangolin_score|, distance-to-splice-junction) = {rho:.3f} "
        f"(p={pval:.2e}), n={len(df)}"
    )

    out_dir = FIGURES_DIR / "data" / "PTC"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(df["dist_to_splice_junction"], df["pangolin_max_abs"].abs(), s=6, alpha=0.4)
    axes[0].set_xlabel("Distance to nearest exon-exon junction (nt)")
    axes[0].set_ylabel("|Pangolin max score|")
    axes[0].set_title(f"{name}: rho={rho:.3f}")

    bins = [0, 3, 10, 25, 50, df["dist_to_splice_junction"].max() + 1]
    labels = ["0-3", "4-10", "11-25", "26-50", ">50"]
    df["dist_bin"] = pd.cut(df["dist_to_splice_junction"], bins=bins, labels=labels, include_lowest=True)
    df.boxplot(column="pangolin_max_abs", by="dist_bin", ax=axes[1])
    axes[1].set_xlabel("Distance to nearest exon-exon junction (nt, binned)")
    axes[1].set_ylabel("Pangolin max score")
    axes[1].set_title("")
    fig.suptitle("")
    fig.tight_layout()
    out_path = out_dir / f"pangolin_sanity_check_{name}.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    logger.success(f"Saved sanity-check plot -> {out_path}")


if __name__ == "__main__":
    app()
