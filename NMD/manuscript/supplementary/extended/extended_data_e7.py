"""Create Extended Data Fig. 7 from start-proximal analyses."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger

from NMD.config import MANUSCRIPT_FIGURES_DIR, MANUSCRIPT_SUPPLEMENTARY_FIGURES_DIR
from NMD.manuscript.context import context_hexamers
from NMD.manuscript.output import get_paths
from NMD.manuscript.supplementary import (
    DMS_spliceai_scores,
    SPreinit_downstream_trinuc,
    SPreinit_raw_aug,
    SPreinit_raw_non_aug,
    start_prox_genome_wide_clusters,
)

SCRIPT_NAME = "extended_data_e7"
DPI = 300
FIGURE_SIZE = (18, 18)
LEGACY_SOURCE_DIR = MANUSCRIPT_SUPPLEMENTARY_FIGURES_DIR / "source_data"
# Hexamer panel (7h) was submitted as main Fig. 5h; its submitted source data
HEXAMER_SUBMITTED = MANUSCRIPT_FIGURES_DIR / "source_data" / "Fig5" / "Fig5h.csv"
HEXAMER_COLUMNS = ["hexamer", "position_after_TGA", "mutation", "coeff"]
SOURCE_SHEETS = {
    "spliceai_scores",
    "cluster_averages",
    "non_aug_dms",
    "aug_dms",
    "downstream_trinucleotide",
    "hexamer_coefficients",
}


def _save_source_data(cluster_data, non_aug, aug, trinucleotide, spliceai, hexamers,
                      source_path):
    """Save only values required to redraw Extended Data Fig. 7, in panel order."""
    with pd.ExcelWriter(source_path, engine="openpyxl") as writer:
        spliceai.to_excel(writer, sheet_name="spliceai_scores", index=False)
        cluster_data["cluster_averages"].to_excel(
            writer, sheet_name="cluster_averages", index=False
        )
        non_aug.to_excel(writer, sheet_name="non_aug_dms", index=False)
        aug.to_excel(writer, sheet_name="aug_dms", index=False)
        trinucleotide.to_excel(writer, sheet_name="downstream_trinucleotide", index=False)
        hexamers[HEXAMER_COLUMNS].to_excel(writer, sheet_name="hexamer_coefficients", index=False)


def _load_source_data(source_path):
    """Load plotting data from the Extended Data Fig. 7 workbook."""
    sheets = pd.read_excel(source_path, sheet_name=None)
    cluster_data = {"cluster_averages": sheets["cluster_averages"]}
    return (
        cluster_data,
        sheets["non_aug_dms"],
        sheets["aug_dms"],
        sheets["downstream_trinucleotide"],
        sheets["spliceai_scores"],
        sheets["hexamer_coefficients"] if "hexamer_coefficients" in sheets
        else pd.read_csv(HEXAMER_SUBMITTED),
    )


def _load_legacy_source_data():
    """Load former FigS13 and FigS14 source files for initial migration."""
    legacy_cluster_data = start_prox_genome_wide_clusters._load_source_data(
        LEGACY_SOURCE_DIR / "FigS13" / "FigS13.xlsx"
    )
    cluster_data = {"cluster_averages": legacy_cluster_data["cluster_averages"]}
    sheets = pd.read_excel(
        LEGACY_SOURCE_DIR / "FigS14" / "FigS14.xlsx", sheet_name=None
    )
    return (
        cluster_data,
        sheets["non_aug"],
        sheets["aug"],
        sheets["trinucleotide"],
        sheets["spliceai"],
        pd.read_csv(HEXAMER_SUBMITTED),
    )


def _process_data():
    """Recompute all analyses represented in Extended Data Fig. 7."""
    predictions = start_prox_genome_wide_clusters.load_gw_predictions()
    fits = start_prox_genome_wide_clusters._cluster_fits(
        start_prox_genome_wide_clusters._fit_sigmoids(predictions)
    )
    full_cluster_data = start_prox_genome_wide_clusters._build_source_data(
        predictions, fits
    )
    cluster_data = {"cluster_averages": full_cluster_data["cluster_averages"]}
    return (
        cluster_data,
        SPreinit_raw_non_aug.process_data(),
        SPreinit_raw_aug.process_data(),
        SPreinit_downstream_trinuc.process_data(),
        DMS_spliceai_scores.process_data(),
        context_hexamers.load_data(),
    )


def _plot_cluster_averages(cluster_data, container, panel_labels="bcd"):
    """Plot the three mean start-proximal cluster profiles in one row."""
    averages = cluster_data["cluster_averages"]
    clusters = sorted(averages["cluster"].unique())
    axes = container.subplots(1, len(clusters), sharex=True, sharey=True)
    for panel_label, axis, cluster in zip(panel_labels, axes, clusters):
        data = averages[averages["cluster"].eq(cluster)]
        n_genes = int(data["n_genes"].iloc[0])
        axis.plot(
            data["normalized_cds_position"],
            data["mean_fitted_prediction"],
            color="red",
            linewidth=3,
        )
        axis.set_title(
            f"{panel_label}  Cluster {cluster} mean profile (n={n_genes:,})",
            loc="left",
            fontsize=13,
            fontweight="bold",
        )
        axis.set_xlabel("Normalized CDS position", fontsize=11)
        axis.tick_params(labelsize=10)
        axis.grid(alpha=0.25, linestyle=":")
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("NMDetective-AI prediction", fontsize=11)
    container.subplots_adjust(
        left=0.07, right=0.98, bottom=0.22, top=0.88, wspace=0.18
    )


def plot_from_tables(cluster_data, non_aug, aug, trinucleotide, spliceai, hexamers):
    """Draw Extended Data Fig. 7 with panels in main-text citation order: a SpliceAI,
    b-d genome-wide clusters, e-f reinitiation DMS, g downstream codon, h hexamers."""
    figure = plt.figure(figsize=FIGURE_SIZE)
    top_figure, dms_figure, bottom_figure = figure.subfigures(
        3, 1, height_ratios=(0.75, 1, 1), hspace=0.03
    )
    splice_figure, cluster_figure = top_figure.subfigures(1, 2, width_ratios=(1, 2.6))
    splice_axis = splice_figure.subplots()
    DMS_spliceai_scores.plot_from_table(
        spliceai, splice_axis, "a  SpliceAI scores by NMD response"
    )
    # plot_from_table draws its own key above the axes; move it inside, keeping its entries
    key = splice_axis.get_legend()
    splice_axis.legend(key.legend_handles, [t.get_text() for t in key.get_texts()],
                       title="Splice site", loc="upper left", ncol=1, frameon=True)
    splice_figure.subplots_adjust(left=0.2, right=0.95, bottom=0.22, top=0.88)
    _plot_cluster_averages(cluster_data, cluster_figure, panel_labels="bcd")

    axes = dms_figure.subplots(1, 2)
    SPreinit_raw_non_aug.plot_from_table(
        non_aug, axes[0], "e  DMS RNA levels by stop type"
    )
    axes[0].legend(
        title="Stop type", loc="upper right", ncol=3, frameon=False,
        handlelength=1, columnspacing=0.7,
    )
    SPreinit_raw_aug.plot_from_table(
        aug, axes[1], "f  DMS RNA levels by downstream AUG distance"
    )
    dms_figure.subplots_adjust(left=0.07, right=0.98, bottom=0.12, top=0.92, wspace=0.25)

    codon_figure, hexamer_figure = bottom_figure.subfigures(1, 2)
    codon_axis = codon_figure.subplots()
    SPreinit_downstream_trinuc.plot_from_table(
        trinucleotide, codon_axis, "g  Prediction residuals by downstream codon"
    )
    codon_figure.subplots_adjust(left=0.14, right=0.96, bottom=0.12, top=0.92)
    context_hexamers.plot_hexamers(
        hexamers, container=hexamer_figure,
        title="h  Hexamer context effects on RNA levels",
    )
    return figure


def main(figure_label=None, figure_number=None, regenerate=False):
    """Generate Extended Data Fig. 7 and its plotting-only source workbook."""
    paths = get_paths(SCRIPT_NAME, figure_label, figure_number, ".xlsx")
    legacy_paths = [
        LEGACY_SOURCE_DIR / "FigS13" / "FigS13.xlsx",
        LEGACY_SOURCE_DIR / "FigS14" / "FigS14.xlsx",
    ]
    if paths.source_data.exists() and not regenerate:
        data = _load_source_data(paths.source_data)
        if set(pd.ExcelFile(paths.source_data).sheet_names) != SOURCE_SHEETS:
            _save_source_data(*data, paths.source_data)
    elif not regenerate and all(path.exists() for path in legacy_paths):
        data = _load_legacy_source_data()
        _save_source_data(*data, paths.source_data)
    else:
        data = _process_data()
        _save_source_data(*data, paths.source_data)

    figure = plot_from_tables(*data)
    figure.savefig(paths.figure_png, dpi=DPI, bbox_inches="tight")
    figure.savefig(paths.figure_pdf, bbox_inches="tight")
    plt.close(figure)
    logger.success(f"Extended Data Fig. 7 saved to {paths.figure_png}")


FINAL_FIGURE = "FigE7"
BOX_STYLE = {"showfliers": False, "patch_artist": True, "whis": 1.5,
             "medianprops": {"color": "black", "linewidth": 0.7},
             "whiskerprops": {"linewidth": 0.5}, "capprops": {"linewidth": 0.5},
             "boxprops": {"linewidth": 0.5}}


def _whisker_limits(groups):
    lows, highs = [], []
    for values in groups:
        q1, q3 = np.percentile(values, [25, 75])
        iqr = q3 - q1
        lows.append(values[values >= q1 - 1.5 * iqr].min())
        highs.append(values[values <= q3 + 1.5 * iqr].max())
    return min(lows), max(highs)


def _panel_a(spliceai):
    from matplotlib.patches import Patch
    from NMD.manuscript import figstyle

    fig, ax = figstyle.figure(FINAL_FIGURE, "a")
    groups, positions, colors, rows = [], [], [], []
    for index, (status, label) in enumerate((("No", "NMD-evading"), ("Yes", "NMD-triggering"))):
        for offset, site in zip((-0.17, 0.17), DMS_spliceai_scores.SPLICE_SITE_ORDER):
            values = spliceai.loc[spliceai["RNA_degradation"].eq(status)
                                  & spliceai["splice_site"].eq(site), "score"].dropna().to_numpy()
            groups.append(values)
            positions.append(index + offset)
            colors.append(DMS_spliceai_scores.SPLICE_SITE_COLORS[site])
            rows.append((label, site, len(values)))
    boxes = ax.boxplot(groups, positions=positions, widths=0.28, **BOX_STYLE)
    for box, color in zip(boxes["boxes"], colors):
        box.set_facecolor(color)
    n = {label: count for label, _, count in rows}
    ax.set_xticks([0, 1], [f"NMD-evading\n(n = {n['NMD-evading']})",
                           f"NMD-triggering\n(n = {n['NMD-triggering']})"])
    low, high = _whisker_limits(groups)
    ax.set_ylim(0, high * 1.05)
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylabel("SpliceAI score")
    ax.set_xlabel("Minigenes")
    ax.legend(handles=[Patch(facecolor=DMS_spliceai_scores.SPLICE_SITE_COLORS[site], edgecolor="black",
                             linewidth=0.5, label=site)
                       for site in DMS_spliceai_scores.SPLICE_SITE_ORDER],
              loc="upper left", handlelength=1, handleheight=0.8)
    figstyle.attach_data(fig, {"a SpliceAI scores": spliceai[
        ["gene", "RNA_degradation", "splice_site", "score"]].rename(columns={
            "RNA_degradation": "NMD-triggering", "score": "SpliceAI score"})})
    return fig


def _cluster_panel(panel, averages, cluster, ylabel):
    from NMD.manuscript import figstyle

    fig, ax = figstyle.figure(FINAL_FIGURE, panel)
    data = averages.loc[averages["cluster"].eq(cluster)]
    ax.plot(data["normalized_cds_position"], data["mean_fitted_prediction"],
            color=figstyle.AI_COLOR, linewidth=1.2)
    ax.set_ylim(-0.65, 0.68)
    ax.set_title(f"Cluster {cluster} (n = {int(data['n_genes'].iloc[0]):,} genes)")
    ax.set_xlabel("Scaled start-proximal CDS position")
    ax.set_ylabel(ylabel)
    if not ylabel:
        ax.set_yticklabels([])
    figstyle.attach_data(fig, {f"{panel} cluster {cluster}": data[
        ["cluster", "n_genes", "normalized_cds_position", "mean_fitted_prediction"]].rename(columns={
            "n_genes": "genes", "normalized_cds_position": "scaled start-proximal CDS position",
            "mean_fitted_prediction": "mean fitted NMDetective-AI prediction"})})
    return fig


def _trace(ax, values, color, label):
    ax.errorbar(values["uORF_length"], values["fitness"], yerr=values["sigma"], fmt="o-",
                color=color, markersize=1.4, markeredgewidth=0, linewidth=0.4, elinewidth=0.35,
                capsize=0.6, capthick=0.35, alpha=0.85, label=label)


def _panel_e(non_aug):
    from NMD.manuscript import figstyle

    fig, ax = figstyle.figure(FINAL_FIGURE, "e")
    for stop_type, color in SPreinit_raw_non_aug.STOP_COLORS.items():
        values = non_aug.loc[non_aug["stop_type"].eq(stop_type)].sort_values("uORF_length")
        _trace(ax, values, color, f"{stop_type} (n = {len(values)})")
    ax.legend(loc="upper right", ncol=3, handlelength=1.2, columnspacing=1)
    ax.set_xlabel("PTC position, 5′ to 3′ (codon)")
    ax.set_ylabel("RNA level")
    figstyle.attach_data(fig, {"e RNA levels": non_aug.rename(columns={
        "uORF_length": "PTC position (codon)", "fitness": "RNA level", "sigma": "DiMSum error"})})
    return fig


def _panel_f(aug):
    from matplotlib import colormaps
    from NMD.manuscript import figstyle

    fig, ax = figstyle.figure(FINAL_FIGURE, "f")
    distances = SPreinit_raw_aug.INTERCISTRONIC_DISTANCES
    cmap = colormaps["turbo"]
    for index, distance in enumerate(distances):
        values = aug.loc[aug["PTC_AUG_dist"].eq(distance)].sort_values("uORF_length")
        if not values.empty:
            _trace(ax, values, cmap(index / (len(distances) - 1)), f"{distance} (n = {len(values)})")
    ax.legend(title="Intercistronic distance", loc="upper right", ncol=2, handlelength=1.2,
              columnspacing=0.8)
    ax.set_xlabel("PTC position, 5′ to 3′ (codon)")
    ax.set_ylabel("RNA level (UGA)")
    figstyle.attach_data(fig, {"f RNA levels": aug.rename(columns={
        "uORF_length": "PTC position (codon)", "PTC_AUG_dist": "PTC-AUG distance (nt)",
        "fitness": "RNA level", "sigma": "DiMSum error"})})
    return fig


def _panel_g(trinucleotide):
    from NMD.manuscript import figstyle

    fig, ax = figstyle.figure(FINAL_FIGURE, "g")
    codons = sorted(trinucleotide["nt1to3_downPTC"].unique())
    groups = [trinucleotide.loc[trinucleotide["nt1to3_downPTC"].eq(c), "residual"].to_numpy()
              for c in codons]
    boxes = ax.boxplot(groups, widths=0.6, **BOX_STYLE)
    for box in boxes["boxes"]:
        box.set_facecolor("#b3b3b3")
    ax.axhline(0, color="#d62728", linestyle=(0, (3, 2)), linewidth=0.6, zorder=0)
    sizes = [len(g) for g in groups]
    ax.set_xticks(range(1, len(codons) + 1), [f"{c} ({n})" for c, n in zip(codons, sizes)], rotation=90,
                  fontsize=figstyle.SMALL_PT - 0.5)
    ax.set_xlim(0.3, len(codons) + 0.7)
    ax.set_xlabel("Codon immediately downstream of the PTC (n)")
    ax.set_ylabel("Observed − predicted RNA level")
    counts = pd.Series([len(g) for g in groups], index=codons)
    ax.set_title(f"{len(trinucleotide):,} variants in {trinucleotide['gene'].nunique()} genes; "
                 "variants per codon in parentheses", loc="left")
    figstyle.attach_data(fig, {
        "g residuals": trinucleotide.rename(columns={
            "PTCposition": "PTC position (codon)", "nt1to3_downPTC": "downstream codon",
            "residual": "observed - predicted RNA level"}),
        "g n per codon": counts.rename("n").rename_axis("downstream codon").reset_index(),
    })
    return fig


def _panel_h(hexamers):
    import matplotlib.colors as mcolors
    from matplotlib.cm import ScalarMappable
    from NMD.manuscript import figstyle

    ids = sorted(hexamers["hexamer"].unique())
    fig, axes = figstyle.figure(FINAL_FIGURE, "h", ncols=len(ids))
    abs_max = hexamers["coeff"].abs().max()
    norm = mcolors.TwoSlopeNorm(vmin=-abs_max, vcenter=0, vmax=abs_max)
    cmap = mcolors.LinearSegmentedColormap.from_list("hexamer", ["#022778", "#ffffff", "#ff9e9d"])
    mutations, positions = context_hexamers.MUTATIONS_ORDER, context_hexamers.POSITIONS_ORDER
    for ax, hexamer in zip(axes, ids):
        mat = context_hexamers._make_pivot(hexamers, hexamer).to_numpy()
        for ri in range(len(mutations)):
            for ci in range(len(positions)):
                value = mat[ri, ci]
                color = "#d0d0d0" if np.isnan(value) else cmap(norm(value))
                ax.add_patch(plt.Rectangle((ci, len(mutations) - ri - 1), 1, 1, facecolor=color,
                                           edgecolor="white", linewidth=0.6))
        ax.set_xlim(0, len(positions))
        ax.set_ylim(0, len(mutations))
        ax.set_aspect("equal")
        ax.set_xticks(np.arange(len(positions)) + 0.5,
                      [p.replace("_", " ") for p in positions])
        ax.set_yticks(np.arange(len(mutations)) + 0.5, list(reversed(mutations)))
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        ax.set_title(f"Hexamer {hexamer}")
    axes[0].set_ylabel("Mutation")
    axes[1].set_xlabel("Position after UGA (reference nucleotide)")
    from matplotlib.patches import Patch
    axes[-1].legend(handles=[Patch(facecolor="#d0d0d0", label="Reference")], loc="upper right",
                    bbox_to_anchor=(1.0, -0.22), handlelength=1, handleheight=1, borderaxespad=0)
    sm = ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(sm, ax=list(axes), shrink=0.45, aspect=14, pad=0.03)
    cbar.solids.set_rasterized(False)
    cbar.set_label("Coefficient, RNA level")
    cbar.outline.set_linewidth(0.4)
    figstyle.attach_data(fig, {"h hexamer coefficients": hexamers[HEXAMER_COLUMNS].rename(columns={
        "position_after_TGA": "position after UGA (reference)", "coeff": "regression coefficient"})})
    return fig


def main_final():
    """Extended Data Fig. 7 in journal format from the submitted Source Data workbook."""
    from NMD.config import PROJ_ROOT
    from NMD.manuscript import figstyle

    source = PROJ_ROOT / "manuscript" / "extended" / "source_data" / "FigE7.xlsx"
    cluster_data, non_aug, aug, trinucleotide, spliceai, hexamers = _load_source_data(source)
    figstyle.save(_panel_a(spliceai), FINAL_FIGURE, "a")
    averages = cluster_data["cluster_averages"]
    for panel, cluster in zip("bcd", sorted(averages["cluster"].unique())):
        figstyle.save(_cluster_panel(panel, averages, cluster,
                                     "Mean fitted NMDetective-AI\nprediction" if panel == "b" else ""),
                      FINAL_FIGURE, panel)
    figstyle.save(_panel_e(non_aug), FINAL_FIGURE, "e")
    figstyle.save(_panel_f(aug), FINAL_FIGURE, "f")
    figstyle.save(_panel_g(trinucleotide), FINAL_FIGURE, "g")
    figstyle.save(_panel_h(hexamers), FINAL_FIGURE, "h")


if __name__ == "__main__":
    main()