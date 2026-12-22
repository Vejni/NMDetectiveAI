"""Create Extended Data Fig. 5 from penultimate-exon analyses."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger

from NMD.config import MANUSCRIPT_SUPPLEMENTARY_FIGURES_DIR
from NMD.manuscript.output import get_paths
from NMD.manuscript.supplementary import DMS_PE_raw, penultimate_exon_genome_wide

SCRIPT_NAME = "extended_data_e5"
DPI = 300
FIGURE_SIZE = (16, 16)
LEGACY_SOURCE_DIR = MANUSCRIPT_SUPPLEMENTARY_FIGURES_DIR / "source_data"


def _save_source_data(dms, fits, brca2, tp53, source_path):
    """Save only values required to redraw Extended Data Fig. 5."""
    fit_columns = [
        "gene_name", "a", "d", "c", "c_absolute", "b", "r2",
        "x_min", "x_max",
    ]
    with pd.ExcelWriter(source_path, engine="openpyxl") as writer:
        dms.to_excel(writer, sheet_name="penultimate_exon_dms", index=False)
        fits[fit_columns].to_excel(writer, sheet_name="four_pl_fits", index=False)
        brca2.to_excel(writer, sheet_name="example_BRCA2", index=False)
        tp53.to_excel(writer, sheet_name="example_TP53", index=False)


def _load_source_data(source_path):
    """Load plotting data from the Extended Data Fig. 5 workbook."""
    sheets = pd.read_excel(source_path, sheet_name=None)
    return (
        sheets["penultimate_exon_dms"],
        sheets["four_pl_fits"],
        sheets["example_BRCA2"],
        sheets["example_TP53"],
    )


def _load_legacy_source_data():
    """Load former FigS6 and FigS7 source files for initial migration."""
    dms = DMS_PE_raw.load_source_data(
        LEGACY_SOURCE_DIR / "FigS6" / "FigS6.csv"
    )
    sheets = pd.read_excel(
        LEGACY_SOURCE_DIR / "FigS7" / "FigS7.xlsx", sheet_name=None
    )
    return dms, sheets["fit_parameters"], sheets["Example_BRCA2"], sheets["Example_TP53"]


def _process_data():
    """Recompute all analyses represented in Extended Data Fig. 5."""
    dms = DMS_PE_raw.process_data()
    fits = penultimate_exon_genome_wide.process_genome_wide_predictions()
    genome = penultimate_exon_genome_wide.Genome(
        penultimate_exon_genome_wide.GENCODE_VERSION
    )
    examples = []
    for gene_name in penultimate_exon_genome_wide.EXAMPLE_GENES:
        positions, predictions, _, _ = (
            penultimate_exon_genome_wide.load_example_penultimate_data(
                gene_name, genome, fits
            )
        )
        examples.append(pd.DataFrame({
            "position_from_junction": positions,
            "nmd_efficiency": predictions,
        }))
    return dms, fits, *examples


def plot_from_tables(dms, fits, brca2, tp53):
    """Draw penultimate-exon DMS and genome-wide analyses on one canvas."""
    figure = plt.figure(figsize=FIGURE_SIZE)
    dms_figure, genome_figure = figure.subfigures(
        2, 1, height_ratios=(0.8, 2.4), hspace=0.03
    )
    DMS_PE_raw.plot_from_table(
        dms, container=dms_figure, panel_labels=("a", "b")
    )
    penultimate_exon_genome_wide.plot_from_tables(
        fits,
        {"BRCA2": brca2, "TP53": tp53},
        container=genome_figure,
        panel_labels=tuple("cdefgh"),
    )
    return figure


def main(figure_label=None, figure_number=None, regenerate=False):
    """Generate Extended Data Fig. 5 and its plotting-only source workbook."""
    paths = get_paths(SCRIPT_NAME, figure_label, figure_number, ".xlsx")
    legacy_paths = [
        LEGACY_SOURCE_DIR / "FigS6" / "FigS6.csv",
        LEGACY_SOURCE_DIR / "FigS7" / "FigS7.xlsx",
    ]
    if paths.source_data.exists() and not regenerate:
        data = _load_source_data(paths.source_data)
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
    logger.success(f"Extended Data Fig. 5 saved to {paths.figure_png}")


FINAL_FIGURE = "FigE5"
JUNCTION_LABEL = "Distance to last exon junction (nt)"
BOUNDARY_STYLE = {"color": "0.45", "linestyle": (0, (3, 2)), "linewidth": 0.6}
JUNCTION_STYLE = {"color": "0.45", "linestyle": "-", "linewidth": 0.6}
PREDICTION_COLOR = "#fcbb01"
HIST_COLOR = "#fb731d"
PARAMETERS = (  # panel, column, x-axis label
    ("e", "a", "Upstream plateau, $a$"),
    ("f", "d", "Junction-proximal plateau, $d$"),
    ("g", "c_absolute", "Inflection point, $c$ (nt to junction)"),
    ("h", "b", "Hill slope, $b$"),
)


def _dms_panel(panel, dms, gene, ylabel):
    from NMD.manuscript import figstyle

    fig, ax = figstyle.figure(FINAL_FIGURE, panel)
    data = dms.loc[dms["gene"].eq(gene)].sort_values(["stop_type", "nt_position"])
    ax.axhline(0, **BOUNDARY_STYLE)
    ax.axvline(DMS_PE_raw.FIFTY_NT_BOUNDARY, **BOUNDARY_STYLE)
    for stop_type, color in DMS_PE_raw.STOP_COLORS.items():
        values = data.loc[data["stop_type"].eq(stop_type)]
        ax.errorbar(values["nt_position"], values["fitness_TGG"], yerr=values["sigma"],
                    fmt="o-", color=color, markersize=1.6, markeredgewidth=0, linewidth=0.5,
                    elinewidth=0.4, capsize=0.8, capthick=0.4, alpha=0.9)
    n = data.groupby("stop_type").size()
    ax.set_title(f"{gene} ({n.iloc[0]} positions per stop codon)" if n.nunique() == 1 else gene,
                 loc="left")
    ax.set_xlabel(JUNCTION_LABEL)
    ax.set_ylabel(ylabel)
    figstyle.attach_data(fig, {f"{panel} {gene}": data[[
        "stop_type", "PTC_pos_rev", "nt_position", "fitness_TGG", "sigma"]].rename(columns={
            "PTC_pos_rev": "PTC codon position to last exon junction",
            "nt_position": JUNCTION_LABEL, "fitness_TGG": "RNA level",
            "sigma": "DiMSum error"})})
    return fig


def _example_panel(panel, example, fits, gene, ylabel):
    from NMD.manuscript import figstyle
    from NMD.manuscript.supplementary.penultimate_exon_genome_wide import four_param_logistic

    fig, ax = figstyle.figure(FINAL_FIGURE, panel)
    fit = fits.loc[fits["gene_name"].eq(gene)].iloc[0]
    positions = example["position_from_junction"].to_numpy()
    x_curve = np.linspace(positions.min(), positions.max(), 100)
    y_curve = four_param_logistic((x_curve - fit["x_min"]) / (fit["x_max"] - fit["x_min"]),
                                  fit["a"], fit["d"], fit["c"], fit["b"])
    ax.axvline(0, **JUNCTION_STYLE)
    ax.axvline(-55, **BOUNDARY_STYLE)
    ax.scatter(positions, example["nmd_efficiency"], s=4, color=PREDICTION_COLOR,
               edgecolors="none", alpha=0.8)
    ax.plot(x_curve, y_curve, color="#022778", linewidth=0.9)
    ax.text(0.03, 0.04,
            f"$a$ = {fit['a']:.2f}\n$d$ = {fit['d']:.2f}\n$c$ = {fit['c_absolute']:.0f} nt\n"
            f"$b$ = {fit['b']:.1f}\nR\u00b2 = {fit['r2']:.2f}".replace("-", "\u2212"),
            transform=ax.transAxes, va="bottom", ha="left", linespacing=1.15)
    ax.set_title(f"{gene} ({len(example)} positions)", loc="left")
    ax.set_xlabel(JUNCTION_LABEL)
    ax.set_ylabel(ylabel)
    params = fit[["a", "d", "c", "c_absolute", "b", "r2", "x_min", "x_max"]].to_frame().T
    params.columns = ["a (upstream plateau)", "d (junction-proximal plateau)",
                      "c (inflection, scaled 0-1)", "c (inflection, nt)", "b (Hill slope)", "R2",
                      "x_min (nt)", "x_max (nt)"]
    figstyle.attach_data(fig, {
        f"{panel} {gene} predictions": example.rename(columns={
            "position_from_junction": JUNCTION_LABEL, "nmd_efficiency": "predicted NMD efficiency"}),
        f"{panel} {gene} 4PL fit": params,
        f"{panel} {gene} 4PL curve": pd.DataFrame({JUNCTION_LABEL: x_curve, "4PL fit": y_curve}),
    })
    return fig


def _parameter_panel(panel, fits, column, xlabel, ylabel):
    from NMD.manuscript import figstyle

    fig, ax = figstyle.figure(FINAL_FIGURE, panel)
    values = fits[column].dropna()
    lower, upper = values.quantile([0.01, 0.99])
    kept = fits.loc[values.between(lower, upper).loc[lambda mask: mask].index, ["gene_name", column]]
    ax.hist(kept[column], bins=50, color=HIST_COLOR, alpha=0.8, edgecolor="black", linewidth=0.25)
    median = kept[column].median()
    ax.axvline(median, color="black", linestyle=(0, (3, 2)), linewidth=0.7)
    right = column in ("a", "c_absolute")
    ax.text(0.03 if right else 0.97, 0.97,
            f"n = {len(kept):,}\nmedian {median:.2f}\nmean {kept[column].mean():.2f}\n"
            f"s.d. {kept[column].std():.2f}".replace("-", "\u2212"),
            transform=ax.transAxes, va="top", ha="left" if right else "right", linespacing=1.15)
    ax.set_title(" ")  # headroom so the panel letter clears the top tick label
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    summary = pd.DataFrame({"n": [len(kept)], "median": [median], "mean": [kept[column].mean()],
                            "s.d.": [kept[column].std()], "1st percentile": [lower],
                            "99th percentile": [upper]})
    figstyle.attach_data(fig, {f"{panel} values": kept.rename(columns={column: xlabel.replace("$", "")}),
                               f"{panel} summary": summary})
    return fig


def _key_panel():
    from matplotlib.lines import Line2D
    from NMD.manuscript import figstyle

    fig, ax = figstyle.figure(FINAL_FIGURE, "key")
    ax.axis("off")
    handles = [Line2D([], [], marker="o", markersize=2.5, markeredgewidth=0, linewidth=0.5,
                      color=color, label=stop) for stop, color in DMS_PE_raw.STOP_COLORS.items()]
    handles += [
        Line2D([], [], marker="o", markersize=2.5, markeredgewidth=0, linestyle="none",
               color=PREDICTION_COLOR, label="NMDetective-AI prediction"),
        Line2D([], [], color="#022778", linewidth=0.9, label="4PL fit"),
        Line2D([], [], label="Last exon junction", **JUNCTION_STYLE),
        Line2D([], [], label="55-nt boundary", **BOUNDARY_STYLE),
    ]
    ax.legend(handles=handles, loc="center", ncol=len(handles), columnspacing=1.5,
              handlelength=1.6)
    return fig


def main_final():
    """Extended Data Fig. 5 in journal format from the submitted Source Data workbook."""
    from NMD.config import PROJ_ROOT
    from NMD.manuscript import figstyle

    source = PROJ_ROOT / "manuscript" / "extended" / "source_data" / "FigE5.xlsx"
    dms, fits, brca2, tp53 = _load_source_data(source)
    for panel, gene in zip("ab", DMS_PE_raw.GENES):
        figstyle.save(_dms_panel(panel, dms, gene, "RNA level" if panel == "a" else ""),
                      FINAL_FIGURE, panel)
    for panel, gene, example in (("c", "BRCA2", brca2), ("d", "TP53", tp53)):
        figstyle.save(_example_panel(panel, example, fits, gene,
                                     "Predicted NMD efficiency" if panel == "c" else ""),
                      FINAL_FIGURE, panel)
    for panel, column, xlabel in PARAMETERS:
        figstyle.save(_parameter_panel(panel, fits, column, xlabel,
                                       "Genes" if panel == "e" else ""), FINAL_FIGURE, panel)
    figstyle.save(_key_panel(), FINAL_FIGURE, "key")


if __name__ == "__main__":
    main()