"""
Start-proximal gene examples with sigmoid fits (Fig 6b).

Plots sigmoid fits for selected genes overlaid on a genomewide PTC LOESS
curve to illustrate gene-level variation in start-proximal NMD evasion.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.nonparametric.smoothers_lowess import lowess
from loguru import logger

from NMD.config import COLOURS, PROCESSED_DATA_DIR
from NMD.manuscript import figstyle
from NMD.manuscript.output import get_paths
from NMD.analysis.dms_sigmoid_fitting import fit_logistic, logistic4

SCRIPT_NAME = "start_prox_examples"

# Input paths
DMS_SP_FILE = PROCESSED_DATA_DIR / "DMS_SP" / "fitness.csv"
PTC_FILE = PROCESSED_DATA_DIR / "PTC" / "somatic_TCGA.csv"

# Filtering
PTC_POS_MAX = 250

# Genes to highlight
HIGHLIGHT_GENES = ["EPHA5", "STK11", "NSD1", "ZFHX3"]
GENE_COLORS = ["#4daf4a", "#ff7f00", "#a65628", "#f781bf"]

FIGURE_SIZE = (12, 8)
DPI = 300


def _process_ptc_data() -> pd.DataFrame:
    """Load and filter PTC TCGA data for the start-proximal region."""
    ptc_df = pd.read_csv(PTC_FILE)
    ptc_df = ptc_df[
        ~ptc_df.Last_Exon
        & ~ptc_df.Penultimate_Exon
        & ~ptc_df.Long_Exon
        & (ptc_df.PTC_CDS_pos <= PTC_POS_MAX)
        & (ptc_df.Ref != "-")
        & (ptc_df.Alt != "-")
    ]
    logger.info(f"Filtered PTC data: {len(ptc_df)} variants")
    return ptc_df


def _build_source_data(dms_data: pd.DataFrame, ptc_data: pd.DataFrame) -> pd.DataFrame:
    """Build a tidy DataFrame containing only the data shown on the plot."""
    rows = []
    # DMS observations for highlighted genes
    for gene in HIGHLIGHT_GENES:
        gene_df = dms_data[dms_data["gene"] == gene].dropna(subset=["PTCposition_nt", "NMDeff"])
        for _, r in gene_df.iterrows():
            rows.append({
                "data_type": "DMS",
                "gene": gene,
                "position": r["PTCposition_nt"],
                "NMDeff": r["NMDeff"],
            })
    # PTC data (for LOESS fit)
    ptc_clean = ptc_data.dropna(subset=["PTC_CDS_pos", "NMDeff_Norm"])
    for _, r in ptc_clean.iterrows():
        rows.append({
            "data_type": "PTC",
            "gene": np.nan,
            "position": r["PTC_CDS_pos"],
            "NMDeff_Norm": r["NMDeff_Norm"],
        })
    return pd.DataFrame(rows)


def plot_normalization_comparison(dms_data: pd.DataFrame, ptc_data: pd.DataFrame,
                                  dms_all: pd.DataFrame):
    """Fig. 4b: DMS observations and 4-parameter logistic fits for four genes, the logistic
    fit to all DMS PTCs and a LOESS fit (frac 0.4) to somatic TCGA start-proximal PTCs.

    dms_data: DMS observations of the highlighted genes (submitted Source Data);
    ptc_data: TCGA PTCs (submitted Source Data); dms_all: all analysed DMS PTCs.
    """
    from matplotlib.lines import Line2D

    fig, ax = figstyle.figure("Fig4", "b")
    curves, stats_rows, inputs = [], [], []

    # TCGA LOESS
    ptc_clean = ptc_data.dropna(subset=["PTC_CDS_pos", "NMDeff_Norm"])
    ptc_smooth = lowess(ptc_clean["NMDeff_Norm"], ptc_clean["PTC_CDS_pos"], frac=0.4)
    ax.plot(ptc_smooth[:, 0], ptc_smooth[:, 1], color="gray", linewidth=1.0, linestyle="--",
            alpha=0.9, zorder=1)
    handles = [Line2D([], [], color="gray", linewidth=1.0, linestyle="--",
                      label=f"TCGA PTCs, LOESS (n = {len(ptc_clean)})")]
    curves.append(pd.DataFrame({"curve": "TCGA LOESS", "position (nt)": ptc_smooth[:, 0],
                                "NMD efficiency": ptc_smooth[:, 1]}))
    inputs.append(pd.DataFrame({"series": "TCGA PTC (input of the LOESS fit)",
                                "gene": np.nan, "position (nt)": ptc_clean["PTC_CDS_pos"].to_numpy(),
                                "NMD efficiency": ptc_clean["NMDeff_Norm"].to_numpy()}))

    # Logistic fit to all DMS PTCs
    dms_clean = dms_all.dropna(subset=["PTCposition_nt", "NMDeff"])
    result = fit_logistic(dms_clean["PTCposition_nt"].values, dms_clean["NMDeff"].values)
    x_smooth = np.linspace(dms_clean["PTCposition_nt"].min(), dms_clean["PTCposition_nt"].max(), 300)
    y_sigmoid = logistic4((x_smooth - result["x_min"]) / (result["x_max"] - result["x_min"]), *result["params"])
    ax.plot(x_smooth, y_sigmoid, color=figstyle.DMS_COLOR, linewidth=1.0, linestyle=":", zorder=2)
    handles.append(Line2D([], [], color=figstyle.DMS_COLOR, linewidth=1.0, linestyle=":",
                          label=f"All DMS genes, logistic fit (R\u00b2 = {result['r2']:.2f})"))
    curves.append(pd.DataFrame({"curve": "All DMS genes, logistic fit", "position (nt)": x_smooth,
                                "NMD efficiency": y_sigmoid}))
    stats_rows.append({"fit": "All DMS genes", "n PTCs": len(dms_clean),
                       "n genes": dms_clean["gene"].nunique(), "R2": result["r2"],
                       **dict(zip(["A", "K", "B", "M"], result["params"]))})
    inputs.append(pd.DataFrame({"series": "DMS PTC, all genes (input of the all-gene fit)",
                                "gene": dms_clean["gene"].to_numpy(),
                                "position (nt)": dms_clean["PTCposition_nt"].to_numpy(),
                                "NMD efficiency": dms_clean["NMDeff"].to_numpy()}))

    points = []
    for gene in HIGHLIGHT_GENES:
        color = GENE_COLORS[HIGHLIGHT_GENES.index(gene)]
        gene_clean = dms_data[dms_data["gene"] == gene].dropna(subset=["PTCposition_nt", "NMDeff"])
        ax.scatter(gene_clean["PTCposition_nt"], gene_clean["NMDeff"], color=color, alpha=0.35,
                   s=3, linewidths=0, zorder=2)
        r = fit_logistic(gene_clean["PTCposition_nt"].values, gene_clean["NMDeff"].values)
        xg = np.linspace(gene_clean["PTCposition_nt"].min(), gene_clean["PTCposition_nt"].max(), 200)
        yg = logistic4((xg - r["x_min"]) / (r["x_max"] - r["x_min"]), *r["params"])
        ax.plot(xg, yg, color=color, linewidth=1.0, zorder=3)
        handles.append(Line2D([], [], color=color, linewidth=1.0, marker="o", markersize=2.2,
                              markeredgewidth=0, label=f"{gene} (n = {len(gene_clean)}, R\u00b2 = {r['r2']:.2f})"))
        curves.append(pd.DataFrame({"curve": f"{gene} logistic fit", "position (nt)": xg, "NMD efficiency": yg}))
        points.append(pd.DataFrame({"gene": gene, "position (nt)": gene_clean["PTCposition_nt"].to_numpy(),
                                    "NMD efficiency": gene_clean["NMDeff"].to_numpy()}))
        stats_rows.append({"fit": gene, "n PTCs": len(gene_clean), "n genes": 1, "R2": r["r2"],
                           **dict(zip(["A", "K", "B", "M"], r["params"]))})

    ax.set_xlabel("PTC position in CDS (nt)")
    ax.set_ylabel("NMD efficiency")
    ax.grid(True, alpha=0.3)
    order = [0, 1, 2, 3, 4, 5]  # filled by column: summary fits, then genes
    fig.legend(handles=[handles[i] for i in order], loc="outside upper center", ncol=3,
               columnspacing=0.8, handlelength=1.8, fontsize=5)

    figstyle.attach_data(fig, {
        "4b points": pd.concat(points, ignore_index=True),
        "4b curves": pd.concat(curves, ignore_index=True),
        "4b fit inputs": pd.concat(inputs, ignore_index=True),
        "4b statistics": pd.DataFrame(stats_rows),
    })
    return fig


def main(
    figure_label: str | None = None,
    figure_number: str | None = None,
    regenerate: bool = False,
):
    """Generate Fig. 4b.

    Args:
        figure_label: Panel label when called from the manuscript app.
        figure_number: Figure number when called from the manuscript app.
        regenerate: If False and source data exists, draw from it (the file is not rewritten).
    """
    paths = get_paths(
        script_name=SCRIPT_NAME,
        figure_label=figure_label,
        figure_number=figure_number,
    )

    # The all-gene logistic fit needs every analysed DMS PTC (not in the panel's source data)
    dms_all = pd.read_csv(DMS_SP_FILE)
    if not regenerate and paths.source_data.exists():
        logger.info(f"Loading existing source data from {paths.source_data}")
        source = pd.read_csv(paths.source_data)
        dms_data = source[source["data_type"] == "DMS"].rename(columns={"position": "PTCposition_nt"})
        ptc_data = source[source["data_type"] == "PTC"].rename(columns={"position": "PTC_CDS_pos"})
    else:
        dms_data = dms_all
        ptc_data = _process_ptc_data()
        source = _build_source_data(dms_data, ptc_data)
        source.to_csv(paths.source_data, index=False)
        logger.info(f"Saved source data to {paths.source_data}")

    fig = plot_normalization_comparison(dms_data, ptc_data, dms_all)
    pdf = figstyle.save(fig, "Fig4", "b")
    logger.success(f"Fig. 4b saved: {pdf}")


if __name__ == "__main__":
    main()
