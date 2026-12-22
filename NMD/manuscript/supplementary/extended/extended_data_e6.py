"""Create Extended Data Fig. 6 from long-exon analyses."""

import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import pandas as pd
from loguru import logger

from NMD.config import MANUSCRIPT_SUPPLEMENTARY_FIGURES_DIR
from NMD.manuscript.output import get_paths
from NMD.manuscript.supplementary import (
    DMS_LE_exon_length,
    DMS_LE_raw,
    long_exon_DMS_PTC_comparison_full as ptc_comparison,
)

SCRIPT_NAME = "extended_data_e6"
DMS_COLOR = "#fcbb01"
PREDICTION_COLOR = "#022778"
DPI = 450
FIGURE_SIZE = (20, 27)
LEGACY_SOURCE_DIR = MANUSCRIPT_SUPPLEMENTARY_FIGURES_DIR / "source_data"
COMPARISON_LENGTHS = (
    "125-250bps", "1000bps", "1500bps", "3000bps", "3426bps",
)


def _filter_comparison_data(dms, tcga, predictions):
    """Keep only observations used by the five retained comparison panels."""
    dms_lengths = ("125bps", "250bps", "1000bps", "1500bps", "3000bps", "3426bps")
    dms = dms.loc[dms["exon_length"].isin(dms_lengths), [
        "exon_length", "PTC_EJC_dist", "NMDeff",
    ]].copy()
    predictions = predictions.loc[
        predictions["exon_length"].isin(dms_lengths),
        ["exon_length", "PTC_EJC_dist", "NMDeff_Predicted"],
    ].copy()
    ranges = [ptc_comparison.SUBLIB_RANGES[length_name]
              for length_name in COMPARISON_LENGTHS]
    tcga_mask = pd.Series(False, index=tcga.index)
    for minimum, maximum in ranges:
        tcga_mask |= tcga["PTC_CDS_exon_length"].between(minimum, maximum)
    tcga = tcga.loc[tcga_mask, [
        "PTC_CDS_exon_length", "PTC_EJC_dist", "NMDeff",
    ]].copy()
    return dms, tcga, predictions


def _save_source_data(raw_dms, comparison_dms, tcga, predictions, source_path):
    """Save only values required to redraw Extended Data Fig. 6."""
    with pd.ExcelWriter(source_path, engine="openpyxl") as writer:
        raw_dms.to_excel(writer, sheet_name="raw_long_exon_dms", index=False)
        comparison_dms.to_excel(writer, sheet_name="comparison_dms", index=False)
        tcga.to_excel(writer, sheet_name="comparison_tcga", index=False)
        predictions.to_excel(writer, sheet_name="comparison_ai", index=False)


def _load_source_data(source_path):
    """Load plotting data from the Extended Data Fig. 6 workbook."""
    sheets = pd.read_excel(source_path, sheet_name=None)
    return (
        sheets["raw_long_exon_dms"],
        sheets["comparison_dms"],
        sheets["comparison_tcga"],
        sheets["comparison_ai"],
    )


def _load_legacy_source_data():
    """Load former FigS8-FigS10 source files for initial migration."""
    raw_dms = DMS_LE_raw.load_source_data(
        LEGACY_SOURCE_DIR / "FigS8" / "FigS8.csv"
    )
    comparison_data = ptc_comparison.load_source_data(
        LEGACY_SOURCE_DIR / "FigS10" / "FigS10.xlsx"
    )
    return raw_dms, *_filter_comparison_data(*comparison_data)


def _process_data():
    """Recompute all analyses represented in Extended Data Fig. 6."""
    raw_dms = DMS_LE_raw.process_data()
    comparison_dms, tcga = ptc_comparison.process_data()
    predictions = ptc_comparison.load_and_predict_all_positions()
    return raw_dms, *_filter_comparison_data(comparison_dms, tcga, predictions)


def _fixed_ptc_data(raw_dms):
    """Derive the fixed-PTC plotting subset from the shared raw DMS table."""
    data = raw_dms.loc[
        raw_dms["PTC"].isin(DMS_LE_exon_length.PTC_POSITIONS),
        ["exon_length", "stop_type", "PTC", "fitness", "sigma"],
    ].copy()
    data["exon_length_index"] = data["exon_length"].map({
        exon_length: index
        for index, exon_length in enumerate(DMS_LE_exon_length.EXON_LENGTHS, 1)
    })
    return data


def plot_from_tables(raw_dms, comparison_dms, tcga, predictions):
    """Draw all long-exon analyses on one aligned canvas."""
    figure = plt.figure(figsize=FIGURE_SIZE)
    raw_figure, fixed_figure, comparison_figure = figure.subfigures(
        3, 1, height_ratios=(1.3, 0.85, 1), hspace=0.03
    )
    raw_figure.suptitle(
        "a  RNA levels across long-exon libraries",
        x=0.01, ha="left", fontsize=18, fontweight="bold",
    )
    fixed_figure.suptitle(
        "b  Exon-length effects at fixed PTC positions",
        x=0.01, ha="left", fontsize=18, fontweight="bold",
    )
    comparison_figure.suptitle(
        "c  DMS, genomic, and NMDetective-AI comparisons",
        x=0.01, ha="left", fontsize=18, fontweight="bold",
    )
    DMS_LE_raw.plot_from_table(raw_dms, container=raw_figure)
    DMS_LE_exon_length.plot_from_table(
        _fixed_ptc_data(raw_dms), container=fixed_figure, show_legend=False
    )
    ptc_comparison.plot_combined_figure(
        comparison_dms,
        tcga,
        predictions,
        container=comparison_figure,
        selected_exon_lengths=COMPARISON_LENGTHS,
        legend_fontsize=16,
    )
    return figure


def main(figure_label=None, figure_number=None, regenerate=False):
    """Generate Extended Data Fig. 6 and its plotting-only source workbook."""
    paths = get_paths(SCRIPT_NAME, figure_label, figure_number, ".xlsx")
    legacy_paths = [
        LEGACY_SOURCE_DIR / "FigS8" / "FigS8.csv",
        LEGACY_SOURCE_DIR / "FigS10" / "FigS10.xlsx",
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
    logger.success(f"Extended Data Fig. 6 saved to {paths.figure_png}")


FINAL_FIGURE = "FigE6"
BOUNDARY_STYLE = {"color": "0.45", "linestyle": (0, (3, 2)), "linewidth": 0.5}
DMS_FIT_COLOR = "darkgoldenrod"
TCGA_FIT_COLOR = "darkgray"
COMPARISON_DMS = {"125-250bps": ("125bps", "250bps")}


def _length_label(name):
    return name.replace("-", "–").replace("bps", " bp")


def _stop_traces(ax, data, x, lines):
    """Points with DiMSum error bars and a least-squares line per stop codon; returns fits."""
    fits = []
    for stop_type, color in DMS_LE_raw.STOP_COLORS.items():
        values = data.loc[data["stop_type"].eq(stop_type)].dropna(subset=["fitness", "sigma"])
        values = values.sort_values(x)
        ax.errorbar(values[x], values["fitness"], yerr=values["sigma"], fmt="o-" if lines else "o",
                    color=color, markersize=1.4, markeredgewidth=0, linewidth=0.35,
                    elinewidth=0.35, capsize=0.6, capthick=0.35, alpha=0.85)
        fit_data = values if x != "PTC" else values.loc[values["PTC"].ne(DMS_LE_raw.REGRESSION_EXCLUDED_PTC)]
        if len(fit_data) > 1:
            slope, intercept = np.polyfit(fit_data[x], fit_data["fitness"], 1)
            ends = np.array([fit_data[x].min(), fit_data[x].max()])
            ax.plot(ends, slope * ends + intercept, color=color, linewidth=0.9, zorder=3)
            fits.append({"stop_type": stop_type, "slope": slope, "intercept": intercept,
                         "x_start": ends[0], "x_end": ends[1], "n points fitted": len(fit_data)})
    return pd.DataFrame(fits)


def _panel_a(raw_dms):
    from NMD.manuscript import figstyle

    fig, axes = figstyle.figure(FINAL_FIGURE, "a", nrows=3, ncols=3)
    fits = []
    for ax, length in zip(axes.ravel(), DMS_LE_raw.EXON_LENGTHS):
        data = raw_dms.loc[raw_dms["exon_length"].eq(length)]
        ax.axvline(DMS_LE_raw.FIFTY_NT_BOUNDARY_PTC, **BOUNDARY_STYLE)
        fit = _stop_traces(ax, data, "PTC", lines=True)
        fits.append(fit.assign(exon_length=length))
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        n = data.groupby("stop_type")["fitness"].count().reindex(list(DMS_LE_raw.STOP_COLORS))
        ax.set_title(f"{_length_label(length)} exon (n = {n.iloc[0]})" if n.nunique() == 1
                     else f"{_length_label(length)} exon (n = {', '.join(str(v) for v in n)})", loc="left")
    fig.supylabel("RNA level", fontsize=figstyle.BASE_PT)
    fig.supxlabel("PTC position, 5′ to 3′ (codon)", fontsize=figstyle.BASE_PT)
    fits = pd.concat(fits, ignore_index=True)
    figstyle.attach_data(fig, {
        "a RNA levels": raw_dms[["exon_length", "stop_type", "PTC", "fitness", "sigma"]].rename(
            columns={"PTC": "PTC position (codon)", "fitness": "RNA level", "sigma": "DiMSum error"}),
        "a linear fits": fits[["exon_length", "stop_type", "slope", "intercept", "x_start", "x_end",
                               "n points fitted"]],
    })
    return fig


def _panel_b(raw_dms):
    from NMD.manuscript import figstyle

    data = _fixed_ptc_data(raw_dms)
    fig, axes = figstyle.figure(FINAL_FIGURE, "b", nrows=2, ncols=6)
    fits = []
    for ax, ptc in zip(axes.ravel(), DMS_LE_exon_length.PTC_POSITIONS):
        values = data.loc[data["PTC"].eq(ptc)]
        fit = _stop_traces(ax, values, "exon_length_index", lines=False)
        fits.append(fit.assign(PTC=ptc))
        ax.set_xticks(sorted(values["exon_length_index"].unique()))
        ax.set_title(f"Codon {ptc}", loc="left")
    fig.supylabel("RNA level", fontsize=figstyle.BASE_PT)
    fig.supxlabel("Exon-length library (1–9: 125, 250, 500, 750, 1,000, 1,500, 2,500, 3,000, "
                  "3,426 bp)", fontsize=figstyle.BASE_PT)
    fits = pd.concat(fits, ignore_index=True).rename(columns={"PTC": "PTC position (codon)"})
    figstyle.attach_data(fig, {
        "b RNA levels": data.rename(columns={
            "PTC": "PTC position (codon)", "fitness": "RNA level", "sigma": "DiMSum error",
            "exon_length_index": "exon-length library"})[
            ["PTC position (codon)", "exon_length", "exon-length library", "stop_type",
             "RNA level", "DiMSum error"]],
        "b linear fits": fits[["PTC position (codon)", "stop_type", "slope", "intercept",
                               "x_start", "x_end", "n points fitted"]],
    })
    return fig


def _comparison_sets(name, dms, tcga, predictions):
    lengths = COMPARISON_DMS.get(name, (name,))
    d = dms.loc[dms["exon_length"].isin(lengths)]
    p = predictions.loc[predictions["exon_length"].isin(lengths)]
    lo, hi = ptc_comparison.SUBLIB_RANGES[name]
    t = tcga.loc[tcga["PTC_CDS_exon_length"].between(lo, hi)]
    t = t.loc[t["PTC_EJC_dist"] <= t["PTC_CDS_exon_length"]]
    return (pd.DataFrame({"x": -d["PTC_EJC_dist"], "y": d["NMDeff"], "exon_length": d["exon_length"]}),
            pd.DataFrame({"x": -t["PTC_EJC_dist"], "y": t["NMDeff"],
                          "exon_length": t["PTC_CDS_exon_length"]}),
            pd.DataFrame({"x": p["PTC_EJC_dist"] - (p["PTC_EJC_dist"].max() + 1),
                          "y": p["NMDeff_Predicted"], "exon_length": p["exon_length"]}))


def _panel_c(dms, tcga, predictions):
    from scipy import stats
    from NMD.manuscript import figstyle

    fig, axes = figstyle.figure(FINAL_FIGURE, "c", ncols=len(COMPARISON_LENGTHS), sharey=True)
    sets = {name: _comparison_sets(name, dms, tcga, predictions) for name in COMPARISON_LENGTHS}
    ally = pd.concat([s.y for triple in sets.values() for s in triple])
    pad = (ally.max() - ally.min()) * 0.05
    points, fits, curves = [], [], []
    for ax, (name, (d, t, p)) in zip(axes, sets.items()):
        ax.scatter(t.x, t.y, s=2.5, marker="s", color="lightgray", edgecolors="none", alpha=0.6, zorder=1)
        ax.scatter(p.x, p.y, s=2, marker="x", color=PREDICTION_COLOR, linewidths=0.3, alpha=0.5, zorder=2)
        ax.scatter(d.x, d.y, s=3, color=DMS_COLOR, edgecolors="none", alpha=0.8, zorder=3)
        lines = []
        for label, data, color, style in (("DMS", d, DMS_FIT_COLOR, "-"),
                                          ("TCGA", t, TCGA_FIT_COLOR, (0, (3, 2)))):
            fit = stats.linregress(data.x, data.y)
            xs = np.linspace(data.x.min(), data.x.max(), 100)
            ys = fit.slope * xs + fit.intercept
            ax.plot(xs, ys, color=color, linewidth=0.9, linestyle=style, zorder=4)
            curve = pd.DataFrame({"dataset": label, "PTC-EJC distance (nt)": xs, "fit": ys})
            if label == "TCGA":
                n = len(data)
                resid = np.sum((data.y - (fit.slope * data.x + fit.intercept)) ** 2) / (n - 2)
                sxx = np.sum((data.x - data.x.mean()) ** 2)
                ci = stats.t.ppf(0.975, n - 2) * np.sqrt(resid * (1 / n + (xs - data.x.mean()) ** 2 / sxx))
                ax.fill_between(xs, ys - ci, ys + ci, color=TCGA_FIT_COLOR, alpha=0.2,
                                linewidth=0, zorder=1.5)
                curve["95% CI lower"], curve["95% CI upper"] = ys - ci, ys + ci
            curves.append(curve.assign(exon_length=_length_label(name)))
            lines.append((label, fit.slope * 100))
        rows = []
        for label, data in (("DMS", d), ("NMDetective-AI", p), ("TCGA", t)):
            r = stats.pearsonr(data.x, data.y).statistic
            rows.append({"exon_length": _length_label(name), "dataset": label, "n": len(data),
                         "Pearson r": r})
        slopes = dict(lines)
        for row in rows:
            row["slope per 100 nt"] = slopes.get(row["dataset"], np.nan)
        fits.extend(rows)
        text = "\n".join(f"{row['dataset'].replace('NMDetective-', '')}: r = {row['Pearson r']:.2f}, "
                         f"n = {row['n']:,}" for row in rows)
        text += f"\nSlope per 100 nt:\nDMS {slopes['DMS']:.3f}, TCGA {slopes['TCGA']:.3f}"
        ax.set_title(f"{_length_label(name)} exons", loc="left", pad=37)
        ax.text(0, 1.02, text.replace("-", "\u2212"), transform=ax.transAxes, ha="left",
                va="bottom", fontsize=figstyle.SMALL_PT, linespacing=1.15)
        ax.set_ylim(ally.min() - pad, ally.max() + pad)
        ax.set_xlabel("PTC–EJC distance (nt)")
        for label, data in (("DMS", d), ("TCGA", t), ("NMDetective-AI", p)):
            points.append(data.assign(dataset=label, panel=_length_label(name)))
    axes[0].set_ylabel("NMD efficiency")
    points = pd.concat(points, ignore_index=True).rename(columns={
        "x": "PTC-EJC distance (nt)", "y": "NMD efficiency", "exon_length": "exon length / library"})
    figstyle.attach_data(fig, {
        "c points": points[["panel", "dataset", "exon length / library", "PTC-EJC distance (nt)",
                            "NMD efficiency"]],
        "c linear fits": pd.concat(curves, ignore_index=True),
        "c Pearson r and slopes": pd.DataFrame(fits),
    })
    return fig


def _key_panel():
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from NMD.manuscript import figstyle

    fig, ax = figstyle.figure(FINAL_FIGURE, "key")
    ax.axis("off")
    handles = [Line2D([], [], marker="o", markersize=2.5, markeredgewidth=0, linewidth=0.9,
                      color=color, label=stop) for stop, color in DMS_LE_raw.STOP_COLORS.items()]
    handles += [
        Line2D([], [], label="55-nt boundary", **BOUNDARY_STYLE),
        Line2D([], [], marker="o", markersize=2.5, markeredgewidth=0, linestyle="none",
               color=DMS_COLOR, label="DMS"),
        Line2D([], [], marker="x", markersize=2.5, markeredgewidth=0.5, linestyle="none",
               color=PREDICTION_COLOR, label="NMDetective-AI"),
        Line2D([], [], marker="s", markersize=2.5, markeredgewidth=0, linestyle="none",
               color="lightgray", label="TCGA PTCs"),
        Line2D([], [], color=DMS_FIT_COLOR, linewidth=0.9, label="DMS fit"),
        Line2D([], [], color=TCGA_FIT_COLOR, linewidth=0.9, linestyle=(0, (3, 2)), label="TCGA fit"),
        Patch(facecolor=TCGA_FIT_COLOR, alpha=0.2, label="TCGA 95% CI"),
    ]
    ax.legend(handles=handles, loc="center", ncol=len(handles), columnspacing=1.2, handlelength=1.6)
    return fig


def main_final():
    """Extended Data Fig. 6 in journal format from the submitted Source Data workbook."""
    from NMD.config import PROJ_ROOT
    from NMD.manuscript import figstyle

    source = PROJ_ROOT / "manuscript" / "extended" / "source_data" / "FigE6.xlsx"
    raw_dms, dms, tcga, predictions = _load_source_data(source)
    figstyle.save(_panel_a(raw_dms), FINAL_FIGURE, "a")
    figstyle.save(_panel_b(raw_dms), FINAL_FIGURE, "b")
    figstyle.save(_panel_c(dms, tcga, predictions), FINAL_FIGURE, "c")
    figstyle.save(_key_panel(), FINAL_FIGURE, "key")


if __name__ == "__main__":
    main()