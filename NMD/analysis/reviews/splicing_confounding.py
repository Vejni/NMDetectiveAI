#!/usr/bin/env python
"""Assess coordinate-based and Pangolin-based splicing confounding in PTC data."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

from NMD.config import INTERIM_DATA_DIR, MANUSCRIPT_FIGURES_DIR, PROJ_ROOT, RAW_DATA_DIR


DATASETS = ("somatic_TCGA", "germline_TCGA", "GTEx")
PANGOLIN_THRESHOLD = 0.1
SCATTER_PATH = MANUSCRIPT_FIGURES_DIR / "review_figs" / "pangolin_score_nmdeff_scatter.png"


def _sum_exon_lengths(value):
    """Sum the comma-separated exon lengths used during preprocessing."""
    if pd.isna(value):
        return 0
    try:
        return sum(int(item) for item in str(value).split(","))
    except (TypeError, ValueError):
        return 0


def _add_splice_site_fields(data):
    """Reproduce the exonic three-nucleotide splice-site exclusion rule."""
    data = data.copy()
    data["exons_length_prePTC_sum"] = data["exons_length_prePTC"].map(
        _sum_exon_lengths
    )
    data["PTC_pos_in_exon"] = data["PTC_CDS_pos"] - data["exons_length_prePTC_sum"]
    data["dist_to_exon_end"] = (
        data["PTC_CDS_exon_length"] - data["PTC_pos_in_exon"] - 3
    )
    data["near_exon_start"] = data["PTC_pos_in_exon"].between(0, 2)
    data["near_exon_end"] = data["dist_to_exon_end"].between(0, 2)
    data["near_splice_site"] = data["near_exon_start"] | data["near_exon_end"]
    return data


def _rank_residuals(data, score_column, response_column, control_columns):
    """Rank-residualize score and response values against PTC location and exon length."""
    columns = [score_column, response_column, *control_columns]
    clean = data[columns].apply(pd.to_numeric, errors="coerce").dropna()
    if len(clean) < 5:
        return pd.DataFrame(columns=["score_residual", "response_residual"])

    ranked = clean.rank(method="average", pct=True)
    design = np.column_stack([np.ones(len(ranked)), ranked[control_columns].to_numpy()])
    score_residual = ranked[score_column].to_numpy() - design @ np.linalg.lstsq(
        design, ranked[score_column].to_numpy(), rcond=None
    )[0]
    response_residual = ranked[response_column].to_numpy() - design @ np.linalg.lstsq(
        design, ranked[response_column].to_numpy(), rcond=None
    )[0]
    return pd.DataFrame(
        {
            "score_residual": score_residual,
            "response_residual": response_residual,
        },
        index=clean.index,
    )


def _partial_spearman(data, score_column, response_column, control_columns):
    """Calculate a rank-based partial correlation adjusted for PTC location and exon length."""
    residuals = _rank_residuals(
        data, score_column, response_column, control_columns
    )
    if len(residuals) < 5:
        return np.nan, np.nan, len(residuals)
    rho, pvalue = spearmanr(residuals["score_residual"], residuals["response_residual"])
    return rho, pvalue, len(residuals)


def _analyze_raw_dataset(name):
    """Summarize splice-proximal PTC burden and raw ASE differences."""
    raw = pd.read_csv(RAW_DATA_DIR / "PTC" / f"{name}.txt", sep="\t", low_memory=False)
    annotated = _add_splice_site_fields(raw)
    near_splice = annotated["near_splice_site"]
    response = pd.to_numeric(annotated["ASE_NMD_efficiency_TPM"], errors="coerce")
    near_values = response[near_splice].dropna()
    distal_values = response[~near_splice].dropna()
    if len(near_values) and len(distal_values):
        test = mannwhitneyu(near_values, distal_values, alternative="two-sided")
        pvalue = test.pvalue
    else:
        pvalue = np.nan

    return {
        "dataset": name,
        "raw_rows": len(annotated),
        "near_splice_rows": int(near_splice.sum()),
        "near_splice_fraction": near_splice.mean(),
        "near_exon_start_rows": int(annotated["near_exon_start"].sum()),
        "near_exon_end_rows": int(annotated["near_exon_end"].sum()),
        "rows_after_within_3nt_filter": int((~near_splice).sum()),
        "raw_ase_median_near_splice": near_values.median(),
        "raw_ase_median_not_near_splice": distal_values.median(),
        "raw_ase_mannwhitney_pvalue": pvalue,
    }


def _analyze_pangolin_dataset(name):
    """Join Pangolin scores to processed NMDeff values and test residual confounding."""
    processed = pd.read_csv(INTERIM_DATA_DIR / "PTC" / f"{name}.csv")
    pangolin = pd.read_csv(INTERIM_DATA_DIR / "PTC" / f"{name}_pangolin.csv")
    keys = ["chr", "start_pos", "Ref", "Alt", "transcript_id"]
    score_columns = ["pangolin_max_abs", "pangolin_max_loss", "pangolin_max_gain"]
    processed = processed.drop_duplicates(keys)
    joined = processed.merge(pangolin[keys + score_columns], on=keys, how="inner")
    joined["abs_pangolin_score"] = joined["pangolin_max_abs"].abs()
    joined = joined.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["NMDeff", "abs_pangolin_score"]
    )

    low_score = joined["abs_pangolin_score"] < PANGOLIN_THRESHOLD
    high_score = ~low_score
    low_values = joined.loc[low_score, "NMDeff"]
    high_values = joined.loc[high_score, "NMDeff"]
    if len(low_values) and len(high_values):
        test = mannwhitneyu(low_values, high_values, alternative="two-sided")
        median_difference = high_values.median() - low_values.median()
        group_pvalue = test.pvalue
    else:
        median_difference = group_pvalue = np.nan

    rho, pvalue = spearmanr(joined["abs_pangolin_score"], joined["NMDeff"])
    partial_rho, partial_pvalue, partial_n = _partial_spearman(
        joined,
        "abs_pangolin_score",
        "NMDeff",
        ["PTC_CDS_pos", "PTC_CDS_exon_length"],
    )
    filtered = joined.loc[low_score]
    filtered_rho, filtered_pvalue = spearmanr(
        filtered["abs_pangolin_score"], filtered["NMDeff"]
    )
    residuals = _rank_residuals(
        joined,
        "abs_pangolin_score",
        "NMDeff",
        ["PTC_CDS_pos", "PTC_CDS_exon_length"],
    )
    joined = joined.join(residuals)
    return {
        "dataset": name,
        "processed_rows": len(processed),
        "pangolin_rows": len(pangolin),
        "matched_rows": len(joined),
        "high_score_rows_abs_ge_0.1": int(high_score.sum()),
        "low_score_rows_abs_lt_0.1": int(low_score.sum()),
        "spearman_rho_all": rho,
        "spearman_pvalue_all": pvalue,
        "partial_spearman_rho_geometry_adjusted": partial_rho,
        "partial_spearman_pvalue_geometry_adjusted": partial_pvalue,
        "partial_spearman_n": partial_n,
        "spearman_rho_after_pangolin_threshold": filtered_rho,
        "spearman_pvalue_after_pangolin_threshold": filtered_pvalue,
        "NMDeff_median_high_score_minus_low_score": median_difference,
        "NMDeff_mannwhitney_pvalue_high_vs_low": group_pvalue,
    }, joined


def _plot_pangolin_scatter(data, summary):
    """Plot geometry-adjusted Pangolin score and NMDeff rank residuals."""
    figure, axes = plt.subplots(1, 3, figsize=(13, 4), sharex=True, sharey=True)
    for axis, name in zip(axes, DATASETS):
        subset = data.loc[data["dataset"].eq(name)]
        axis.scatter(
            subset["score_residual"], subset["response_residual"], s=8, alpha=0.25,
            linewidths=0, color="#2778ff",
        )
        stats = summary.loc[summary["dataset"].eq(name)].iloc[0]
        axis.axhline(0, color="0.6", linestyle="--", linewidth=0.8)
        axis.axvline(0, color="0.6", linestyle="--", linewidth=0.8)
        axis.set_title(
            f"{name}\nAdjusted Spearman r="
            f"{stats['partial_spearman_rho_geometry_adjusted']:.3f}, "
            f"p={stats['partial_spearman_pvalue_geometry_adjusted']:.1e}",
            fontsize=11,
        )
        axis.set_xlabel("Pangolin score rank residual", fontsize=10)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    axes[0].set_ylabel("NMDeff rank residual", fontsize=11)
    figure.tight_layout()
    return figure


def main():
    """Run splicing-confounding summaries and save the Pangolin review figure."""
    raw_summaries = []
    pangolin_summaries = []
    pangolin_frames = []
    for name in DATASETS:
        raw_summaries.append(_analyze_raw_dataset(name))
        pangolin_summary, pangolin_data = _analyze_pangolin_dataset(name)
        pangolin_summaries.append(pangolin_summary)
        pangolin_frames.append(pangolin_data.assign(dataset=name))

    raw_summary = pd.DataFrame(raw_summaries)
    pangolin_summary = pd.DataFrame(pangolin_summaries)

    figure = _plot_pangolin_scatter(pd.concat(pangolin_frames), pangolin_summary)
    SCATTER_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(SCATTER_PATH, dpi=300, bbox_inches="tight")
    plt.close(figure)

    print(raw_summary.to_string(index=False))
    print(pangolin_summary.to_string(index=False))


if __name__ == "__main__":
    main()