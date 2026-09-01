#!/usr/bin/env python
"""Generate FigS3b: Pangolin splice scores versus processed NMD efficiency."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

from NMD.config import INTERIM_DATA_DIR, RAW_DATA_DIR
from NMD.manuscript.output import get_paths


SCRIPT_NAME = "splicing_confounding"
DATASETS = ("somatic_TCGA", "germline_TCGA", "GTEx")
PANGOLIN_THRESHOLD = 0.1
FIGURE_SIZE = (16, 5)
DPI = 300


def _sum_exon_lengths(value):
    return 0 if pd.isna(value) else sum(int(item) for item in str(value).split(","))


def _add_splice_site_fields(data):
    data = data.copy()
    data["exons_length_prePTC_sum"] = data["exons_length_prePTC"].map(_sum_exon_lengths)
    data["PTC_pos_in_exon"] = data["PTC_CDS_pos"] - data["exons_length_prePTC_sum"]
    data["dist_to_exon_end"] = data["PTC_CDS_exon_length"] - data["PTC_pos_in_exon"] - 3
    data["near_splice_site"] = data["PTC_pos_in_exon"].between(0, 2) | data["dist_to_exon_end"].between(0, 2)
    return data


def _rank_residuals(data, score_column, response_column, control_columns):
    clean = data[[score_column, response_column, *control_columns]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(clean) < 5:
        return pd.DataFrame(columns=["score_residual", "response_residual"])
    ranked = clean.rank(method="average", pct=True)
    design = np.column_stack([np.ones(len(ranked)), ranked[control_columns].to_numpy()])
    return pd.DataFrame({"score_residual": ranked[score_column].to_numpy() - design @ np.linalg.lstsq(design, ranked[score_column].to_numpy(), rcond=None)[0], "response_residual": ranked[response_column].to_numpy() - design @ np.linalg.lstsq(design, ranked[response_column].to_numpy(), rcond=None)[0]}, index=clean.index)


def _analyze_raw_dataset(name):
    raw = _add_splice_site_fields(pd.read_csv(RAW_DATA_DIR / "PTC" / f"{name}.txt", sep="\t", low_memory=False))
    values = pd.to_numeric(raw["ASE_NMD_efficiency_TPM"], errors="coerce")
    near, distal = values[raw["near_splice_site"]].dropna(), values[~raw["near_splice_site"]].dropna()
    return {"dataset": name, "raw_rows": len(raw), "near_splice_rows": int(raw["near_splice_site"].sum()), "near_splice_fraction": raw["near_splice_site"].mean(), "rows_after_within_3nt_filter": int((~raw["near_splice_site"]).sum()), "raw_ase_median_near_splice": near.median(), "raw_ase_median_not_near_splice": distal.median(), "raw_ase_mannwhitney_pvalue": mannwhitneyu(near, distal, alternative="two-sided").pvalue}


def _analyze_pangolin_dataset(name):
    keys = ["chr", "start_pos", "Ref", "Alt", "transcript_id"]
    processed = pd.read_csv(INTERIM_DATA_DIR / "PTC" / f"{name}.csv").drop_duplicates(keys)
    pangolin = pd.read_csv(INTERIM_DATA_DIR / "PTC" / f"{name}_pangolin.csv")
    joined = processed.merge(pangolin[keys + ["pangolin_max_abs", "pangolin_max_loss", "pangolin_max_gain"]], on=keys, how="inner")
    joined["abs_pangolin_score"] = joined["pangolin_max_abs"].abs()
    joined = joined.replace([np.inf, -np.inf], np.nan).dropna(subset=["NMDeff", "abs_pangolin_score"])
    low = joined["abs_pangolin_score"] < PANGOLIN_THRESHOLD
    rho, pvalue = spearmanr(joined["abs_pangolin_score"], joined["NMDeff"])
    residuals = _rank_residuals(joined, "abs_pangolin_score", "NMDeff", ["PTC_CDS_pos", "PTC_CDS_exon_length"])
    partial_rho, partial_pvalue = spearmanr(residuals["score_residual"], residuals["response_residual"])
    return {"dataset": name, "processed_rows": len(processed), "pangolin_rows": len(pangolin), "matched_rows": len(joined), "high_score_rows_abs_ge_0.1": int((~low).sum()), "low_score_rows_abs_lt_0.1": int(low.sum()), "spearman_rho_all": rho, "spearman_pvalue_all": pvalue, "partial_spearman_rho_geometry_adjusted": partial_rho, "partial_spearman_pvalue_geometry_adjusted": partial_pvalue}, joined


def process_data():
    """Calculate raw splice-proximity and Pangolin-score summaries."""
    raw_summary, pangolin_summary, pangolin_frames = [], [], []
    for name in DATASETS:
        raw_summary.append(_analyze_raw_dataset(name))
        summary, data = _analyze_pangolin_dataset(name)
        pangolin_summary.append(summary)
        pangolin_frames.append(data.assign(dataset=name))
    return pd.DataFrame(raw_summary), pd.DataFrame(pangolin_summary), pd.concat(pangolin_frames, ignore_index=True)


def save_source_data(raw_summary, pangolin_summary, pangolin_data, source_path):
    """Save the FigS3b summaries and plotted Pangolin observations."""
    with pd.ExcelWriter(source_path, engine="openpyxl") as writer:
        raw_summary.to_excel(writer, sheet_name="splice_proximity_summary", index=False)
        pangolin_summary.to_excel(writer, sheet_name="pangolin_summary", index=False)
        pangolin_data[["dataset", "abs_pangolin_score", "NMDeff"]].to_excel(writer, sheet_name="pangolin_observations", index=False)


def load_source_data(source_path):
    """Load FigS3b source data."""
    sheets = pd.read_excel(source_path, sheet_name=None)
    return sheets["splice_proximity_summary"], sheets["pangolin_summary"], sheets["pangolin_observations"]


def plot_from_table(
    pangolin_data, summary, container=None, panel_label=None, panel_labels=None
):
    """Plot unadjusted Pangolin score and NMD-efficiency density by cohort."""
    owns_figure = container is None
    figure = plt.figure(figsize=FIGURE_SIZE) if owns_figure else container
    axes = figure.subplots(1, 3, sharex=True, sharey=True)
    hexbin = None
    for index, (axis, name) in enumerate(zip(axes, DATASETS)):
        subset = pangolin_data.loc[pangolin_data["dataset"].eq(name)]
        hexbin = axis.hexbin(subset["abs_pangolin_score"], subset["NMDeff"], gridsize=40, mincnt=1, bins="log", cmap="Blues", linewidths=0)
        stats = summary.loc[summary["dataset"].eq(name)].iloc[0]
        title = f"{name}: Pangolin association"
        if panel_labels is not None:
            title = f"{panel_labels[index]}  {title}"
        elif panel_label is not None and name == DATASETS[0]:
            title = f"{panel_label}  {title}"
        axis.set_title(
            f"{title}\nSpearman r={stats['spearman_rho_all']:.3f}",
            loc="left",
            fontweight="bold",
        )
        axis.set_xlabel("Absolute Pangolin score")
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Normalized NMD efficiency")
    figure.subplots_adjust(left=0.07, right=0.98, bottom=0.12, top=0.84, wspace=0.18)
    colorbar_axis = figure.add_axes([0.985, 0.18, 0.012, 0.58])
    figure.colorbar(hexbin, cax=colorbar_axis, label="log10(count)")
    return figure


def main(figure_label=None, figure_number=None, regenerate=False):
    """Generate FigS3b through the manuscript figure API."""
    paths = get_paths(SCRIPT_NAME, figure_label, figure_number, ".xlsx")
    raw_summary, pangolin_summary, pangolin_data = load_source_data(paths.source_data) if paths.is_manuscript_mode and paths.source_data.exists() and not regenerate else process_data()
    if paths.is_manuscript_mode and (regenerate or not paths.source_data.exists()):
        save_source_data(raw_summary, pangolin_summary, pangolin_data, paths.source_data)
    figure = plot_from_table(pangolin_data, pangolin_summary)
    figure.savefig(paths.figure_png, dpi=DPI)
    figure.savefig(paths.figure_pdf)
    plt.close(figure)


if __name__ == "__main__":
    main()