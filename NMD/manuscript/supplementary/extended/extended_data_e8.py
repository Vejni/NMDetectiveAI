"""Create Extended Data Fig. 8 from the NMDetective-B+ summary."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger

from NMD.config import MANUSCRIPT_SUPPLEMENTARY_FIGURES_DIR
from NMD.manuscript.output import get_paths
from NMD.manuscript.supplementary import nmdetective_b_plus_summary

SCRIPT_NAME = "extended_data_e8"
DPI = 300
LEGACY_SOURCE = (
    MANUSCRIPT_SUPPLEMENTARY_FIGURES_DIR / "source_data" / "FigS18" / "FigS18.xlsx"
)
PREDICTION_COLUMNS = [
    "split", "NMDeff_Norm", "nmdetective_b_plus_leaf",
    "gencode_v26_distance_from_translation_start_nt",
    "gencode_v26_distance_to_final_exon_exon_junction_nt",
    "gencode_v26_containing_transcript_exon_length_nt",
    "gencode_v26_distance_to_exon_5prime_end_nt",
]


def _parameter_dict(table):
    """Restore nested fitted parameters from their plotting table."""
    parameters = {}
    for row in table.itertuples(index=False):
        value = row.value
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                pass
        if row.group == "model":
            parameters[row.parameter] = value
        else:
            parameters.setdefault(row.group, {})[row.parameter] = value
    return parameters


def _save_source_data(data, source_path):
    """Save only values required to redraw Extended Data Fig. 8."""
    predictions, parameters, genomic, dms, rule_ablation, smooth_gain = data
    prediction_table = pd.concat(
        [table.assign(split=split) for split, table in predictions.items()],
        ignore_index=True,
    )
    with pd.ExcelWriter(source_path, engine="openpyxl") as writer:
        prediction_table[PREDICTION_COLUMNS].to_excel(
            writer, sheet_name="genomic_predictions", index=False
        )
        nmdetective_b_plus_summary.parameter_table(parameters).to_excel(
            writer, sheet_name="fitted_parameters", index=False
        )
        genomic.to_excel(writer, sheet_name="genomic_performance", index=False)
        dms.to_excel(writer, sheet_name="dms_performance", index=False)
        rule_ablation.to_excel(writer, sheet_name="rule_ablation", index=False)
        smooth_gain.to_excel(writer, sheet_name="smooth_leaf_gain", index=False)


def _load_source_data(source_path):
    """Load plotting data from an Extended Data Fig. 8 workbook."""
    sheets = pd.read_excel(source_path, sheet_name=None)
    prediction_table = sheets["genomic_predictions"]
    predictions = {
        split: prediction_table[prediction_table["split"].eq(split)].copy()
        for split in ("train", "validation", "test_GTex")
    }
    return (
        predictions,
        _parameter_dict(sheets["fitted_parameters"]),
        sheets["genomic_performance"],
        sheets["dms_performance"],
        sheets["rule_ablation"],
        sheets["smooth_leaf_gain"],
    )


def _load_legacy_source_data():
    """Load and reduce the former FigS18 plotting workbook."""
    return _load_source_data(LEGACY_SOURCE)


def main(figure_label=None, figure_number=None, regenerate=False):
    """Generate Extended Data Fig. 8 and its plotting-only source workbook."""
    paths = get_paths(SCRIPT_NAME, figure_label, figure_number, ".xlsx")
    if paths.source_data.exists() and not regenerate:
        data = _load_source_data(paths.source_data)
    elif LEGACY_SOURCE.exists() and not regenerate:
        data = _load_legacy_source_data()
        _save_source_data(data, paths.source_data)
    else:
        raise FileNotFoundError(
            "Regenerate FigS18 analysis outputs before rebuilding Extended Data Fig. 8"
        )

    figure = nmdetective_b_plus_summary.plot_summary(*data)
    figure.savefig(paths.figure_png, dpi=DPI, bbox_inches="tight")
    figure.savefig(paths.figure_pdf, bbox_inches="tight")
    plt.close(figure)
    logger.success(f"Extended Data Fig. 8 saved to {paths.figure_png}")


FINAL_FIGURE = "FigE8"
MODELS = {"NMDetective-B": "NMDetective-B", "NMDetective-B+": "NMDetective-B+",
          "NMDetectiveAI": "NMDetective-AI"}
SPLITS = {"TCGA validation": "validation", "GTEx": "test_GTex"}
SPLIT_COLORS = {"TCGA validation": "#2778ff", "GTEx": "#fb731d"}
DMS_ORDER = ("Start-proximal", "EJC / penultimate exon", "Long exon")
DMS_LABELS = {"Start-proximal": "Start-proximal", "EJC / penultimate exon": "Penultimate exon",
              "Long exon": "Long exon"}
GAIN_LABELS = {"EJC / penultimate exon": "Penultimate exon"}


def _model_colors():
    summary = nmdetective_b_plus_summary
    return {"NMDetective-B": summary.NMDETECTIVE_B_COLOR, "NMDetective-B+": summary.B_PLUS_COLOR,
            "NMDetectiveAI": summary.NMDETECTIVE_AI_COLOR}


def _panel_a(parameters):
    from NMD.manuscript import figstyle

    fig, ax = figstyle.figure(FINAL_FIGURE, "a")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    thresholds = parameters["routing_thresholds"]
    counts = parameters["training_leaf_counts"]
    rows = (
        ("Last coding exon?", "Mean", "last_exon_mean"),
        (f"Distance from start\ncodon \u2264 {thresholds['start_threshold_nt']:.0f} nt?", "Sigmoid", "start_sigmoid"),
        (f"Exon length > {thresholds['long_exon_threshold_nt']:.0f} nt?", "Surface", "long_exon_surface"),
        (f"Distance to last exon\njunction \u2264 {thresholds['ejc_threshold_nt']:.0f} nt?", "Logistic", "ejc_sigmoid"),
        ("Otherwise", "Mean", "baseline_mean"),
    )
    color = figstyle.AI_COLOR
    step = 0.19
    for index, (rule, response, leaf) in enumerate(rows):
        y = 0.9 - index * step
        ax.text(0.04, y, f"{index + 1}", ha="center", va="center", color="white",
                fontsize=figstyle.SMALL_PT,
                bbox={"boxstyle": "circle,pad=0.3", "facecolor": color, "edgecolor": "none"})
        ax.text(0.1, y, rule, va="center", linespacing=1.1)
        if index < len(rows) - 1:
            ax.annotate("", xy=(0.76, y), xytext=(0.6, y),
                        arrowprops={"arrowstyle": "-|>", "color": color, "linewidth": 0.6,
                                    "mutation_scale": 5})
            ax.text(0.68, y + 0.02, "yes", ha="center", va="bottom", fontsize=figstyle.SMALL_PT,
                    color=color)
            ax.annotate("", xy=(0.04, y - step + 0.05), xytext=(0.04, y - 0.05),
                        arrowprops={"arrowstyle": "-|>", "color": color, "linewidth": 0.6,
                                    "mutation_scale": 5})
            ax.text(0.06, y - step / 2, "no", va="center", fontsize=figstyle.SMALL_PT, color=color)
        else:
            ax.annotate("", xy=(0.76, y), xytext=(0.6, y),
                        arrowprops={"arrowstyle": "-|>", "color": color, "linewidth": 0.6,
                                    "mutation_scale": 5})
        ax.text(0.78, y + 0.028, response, va="center")
        ax.text(0.78, y - 0.035, f"n = {counts[leaf]:,.0f}", va="center", fontsize=figstyle.SMALL_PT)
    table = nmdetective_b_plus_summary.parameter_table(parameters)
    table = table.loc[table["group"].isin(["routing_thresholds", "training_leaf_counts"])]
    figstyle.attach_data(fig, {"a decision tree": table.rename(columns={"value": "value (nt or n)"})})
    return fig


def _panel_b(genomic):
    from NMD.manuscript import figstyle

    fig, axes = figstyle.figure(FINAL_FIGURE, "b", ncols=2, sharey=True)
    colors = _model_colors()
    datasets = list(SPLITS)
    width = 0.26
    for ax, metric, label in zip(axes, ("spearman_rho", "r_squared"), ("Spearman ρ", "R²")):
        for index, model in enumerate(MODELS):
            values = genomic.loc[genomic["model"].eq(model)].set_index("dataset").loc[datasets, metric]
            x = np.arange(len(datasets)) + (index - 1) * width
            ax.bar(x, values, width, color=colors[model], label=MODELS[model])
            for xi, value in zip(x, values):
                ax.text(xi, value + 0.012, f"{value:.2f}", ha="center", va="bottom",
                        fontsize=figstyle.SMALL_PT, rotation=90)
        n = genomic.groupby("dataset")["n"].first()
        ax.set_xticks(range(len(datasets)), [f"{d}\n(n = {n[d]:,})".replace("TCGA validation", "TCGA\nvalidation")
                                             for d in datasets])
        ax.set_title(label)
        ax.set_ylim(0, 0.85)
    axes[0].set_ylabel("Held-out performance")
    table = genomic.assign(model=genomic["model"].map(MODELS)).rename(columns={
        "n": "n PTCs", "spearman_rho": "Spearman rho", "r_squared": "R2"})
    figstyle.attach_data(fig, {"b genomic performance": table})
    return fig


def _panel_dms(panel, dms, metric, ylabel):
    from NMD.manuscript import figstyle
    from NMD.manuscript.supplementary.extended.extended_data_e7 import BOX_STYLE

    fig, ax = figstyle.figure(FINAL_FIGURE, panel)
    colors = _model_colors()
    rng = np.random.default_rng(0)
    width = 0.24
    for d_index, dataset in enumerate(DMS_ORDER):
        for m_index, model in enumerate(MODELS):
            data = dms.loc[dms["dataset"].eq(dataset) & dms["model"].eq(model)]
            x = d_index + (m_index - 1) * width
            values = data[metric].to_numpy()
            box = ax.boxplot([values], positions=[x], widths=width * 0.85, **BOX_STYLE)
            box["boxes"][0].set_facecolor(colors[model])
            box["boxes"][0].set_alpha(0.75)
            ax.scatter(x + rng.uniform(-0.07, 0.07, len(values)), values, s=1.2, color="black",
                       alpha=0.5, linewidths=0, zorder=3)
            if data["constant_prediction"].all():
                ax.text(x, values.max() + 0.03, "constant", rotation=90, ha="center", va="bottom",
                        fontsize=figstyle.SMALL_PT)
    n = dms.groupby("dataset")["cohort"].nunique()
    ax.set_xticks(range(len(DMS_ORDER)), [
        f"{DMS_LABELS[d]}\n(n = {n[d]} {'libraries' if d == 'Long exon' else 'genes'})" for d in DMS_ORDER])
    ax.set_xlim(-0.5, len(DMS_ORDER) - 0.5)
    ax.set_ylim(-0.12, 1.02)
    ax.set_ylabel(ylabel)
    table = dms.assign(model=dms["model"].map(MODELS), dataset=dms["dataset"].map(DMS_LABELS))
    figstyle.attach_data(fig, {f"{panel} DMS agreement": table[[
        "dataset", "cohort", "model", "n_positions", metric, "constant_prediction"]].rename(
            columns={metric: ylabel, "n_positions": "PTC positions"})})
    return fig


def _panel_sigmoid(panel, predictions, parameters, leaf, x_column, x_values, decreasing, xlabel,
                   ylabel, invert):
    from NMD.manuscript import figstyle

    summary = nmdetective_b_plus_summary
    target = summary.TARGET_COLUMN
    fig, ax = figstyle.figure(FINAL_FIGURE, panel)
    curve = parameters[leaf]
    argument = curve["midpoint_nt"] - x_values if decreasing else x_values - curve["midpoint_nt"]
    y_values = curve["intercept"] + curve["amplitude"] * summary.sigmoid(argument / curve["width_nt"])
    training = predictions["train"].loc[predictions["train"]["nmdetective_b_plus_leaf"].eq(leaf)]
    sample = training.sample(min(2500, len(training)), random_state=42)
    ax.scatter(sample[x_column], sample[target], color="#c8c8c8", alpha=0.35, s=1, linewidths=0,
               zorder=1)
    ax.plot(x_values, y_values, color=summary.B_PLUS_COLOR, linewidth=1.1, zorder=2)
    bins = np.linspace(x_values.min(), x_values.max(), 16)
    sheets = {f"{panel} training sample": sample[[x_column, target]].rename(columns={
        x_column: xlabel, target: "normalized NMD efficiency"})}
    means = []
    for display, split in SPLITS.items():
        table = predictions[split].loc[predictions[split]["nmdetective_b_plus_leaf"].eq(leaf)
                                       & predictions[split][x_column].between(x_values.min(), x_values.max())]
        binned = summary.binned_means(table, x_column, bins)
        ax.scatter(binned[x_column], binned[target], color=SPLIT_COLORS[display], s=6,
                   edgecolors="white", linewidths=0.3, zorder=3)
        means.append(binned.assign(dataset=display, n_PTCs=len(table)))
    ax.axvline(curve["midpoint_nt"], color="0.45", linewidth=0.5, linestyle=(0, (3, 2)))
    ax.set_xlim(x_values.min(), x_values.max())
    if invert:
        ax.invert_xaxis()
    ax.set_ylim(-2.1, 2.1)
    n = {m["dataset"].iloc[0]: m["n_PTCs"].iloc[0] for m in means}
    ax.text(0.03, 0.03, f"Midpoint {curve['midpoint_nt']:.1f} nt, scale {curve['width_nt']:.1f} nt\n"
            f"Training n = {len(training):,}; TCGA validation n = {n['TCGA validation']}; "
            f"GTEx n = {n['GTEx']}", transform=ax.transAxes, fontsize=figstyle.SMALL_PT, va="bottom",
            linespacing=1.15, bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.7, "pad": 0.5})
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    sheets[f"{panel} bin means"] = pd.concat(means, ignore_index=True).rename(columns={
        x_column: xlabel, target: "mean normalized NMD efficiency", "n_PTCs": "PTCs in leaf"})
    curve_table = pd.DataFrame({xlabel: x_values, "fitted B+ response": y_values})
    sheets[f"{panel} fitted response"] = curve_table
    figstyle.attach_data(fig, sheets)
    return fig


def _panel_g(predictions, parameters):
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.ticker import FixedLocator, FuncFormatter
    from NMD.manuscript import figstyle

    summary = nmdetective_b_plus_summary
    fig, ax = figstyle.figure(FINAL_FIGURE, "g")
    coefficients = parameters["long_exon_surface"]
    threshold = parameters["routing_thresholds"]["long_exon_threshold_nt"]
    lengths = np.geomspace(threshold + 1, 10000, 80)
    positions = np.linspace(0, 1, 80)
    pos_grid, len_grid = np.meshgrid(positions, lengths)
    response = (coefficients["intercept"]
                + coefficients["log_excess_length"] * np.log1p((len_grid - threshold) / threshold)
                + coefficients["attenuated_position"] * pos_grid / (1 + np.maximum(len_grid - 500, 0) / 1000))
    norm = TwoSlopeNorm(vcenter=0, vmin=min(-0.01, response.min()), vmax=max(0.01, response.max()))
    mesh = ax.pcolormesh(pos_grid, len_grid, response, shading="auto", cmap=summary.NMD_EFFICIENCY_CMAP,
                         norm=norm, edgecolors="face", linewidth=0.2)
    mesh.set_rasterized(False)
    training = predictions["train"].loc[
        predictions["train"]["nmdetective_b_plus_leaf"].eq("long_exon_surface")].copy()
    length_col = "gencode_v26_containing_transcript_exon_length_nt"
    training["relative_position"] = (training["gencode_v26_distance_to_exon_5prime_end_nt"]
                                     / (training[length_col] - 1).clip(lower=1))
    sample = training.loc[training[length_col].le(10000)].sample(min(2500, len(training)), random_state=42)
    ax.scatter(sample["relative_position"], sample[length_col], color="black", alpha=0.25, s=0.6,
               linewidths=0)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator([500, 1000, 2000, 5000, 10000]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:g}"))
    ax.yaxis.set_minor_locator(FixedLocator([]))
    ax.set_xlabel("Relative PTC position within exon")
    ax.set_ylabel("Exon length (kb)")
    cbar = fig.colorbar(mesh, ax=ax, pad=0.02, aspect=25)
    cbar.solids.set_rasterized(False)
    cbar.outline.set_linewidth(0.4)
    cbar.set_label("Predicted normalized\nNMD efficiency")
    grid = pd.DataFrame({"relative PTC position": pos_grid.ravel(), "exon length (nt)": len_grid.ravel(),
                         "predicted normalized NMD efficiency": response.ravel()})
    figstyle.attach_data(fig, {
        "g fitted surface": grid,
        "g training sample": sample[["relative_position", length_col]].rename(columns={
            "relative_position": "relative PTC position", length_col: "exon length (nt)"}),
    })
    return fig


def _panel_gain(panel, metrics, category, order, xlabel):
    from NMD.manuscript import figstyle

    fig, ax = figstyle.figure(FINAL_FIGURE, panel)
    y = np.arange(len(order))
    for (display, split), offset in zip(SPLITS.items(), (-0.18, 0.18)):
        values = metrics.loc[metrics["split"].eq(split)].set_index(category).loc[list(order), "r_squared_gain"]
        ax.barh(y + offset, values, height=0.34, color=SPLIT_COLORS[display])
    ax.axvline(0, color="black", linewidth=0.5)
    ax.set_yticks(y, [GAIN_LABELS.get(label, label) for label in order])
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    plotted = metrics.loc[metrics["split"].isin(SPLITS.values())].replace(
        {"split": {v: k for k, v in SPLITS.items()}, category: GAIN_LABELS})
    figstyle.attach_data(fig, {f"{panel} R2 gain": plotted[[category, "split", "r_squared_gain"]].rename(
        columns={"split": "dataset", "r_squared_gain": "R2 gain"})})
    return fig


def _key_panel():
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from NMD.manuscript import figstyle

    fig, ax = figstyle.figure(FINAL_FIGURE, "key")
    ax.axis("off")
    colors = _model_colors()
    handles = [Patch(facecolor=colors[m], label=label) for m, label in MODELS.items()]
    handles += [Line2D([], [], color=nmdetective_b_plus_summary.B_PLUS_COLOR, linewidth=1.1,
                       label="Fitted B+ response"),
                Line2D([], [], marker="o", markersize=2.5, markeredgewidth=0, linestyle="none",
                       color="#c8c8c8", label="Training PTCs")]
    handles += [Patch(facecolor=c, label=d) for d, c in SPLIT_COLORS.items()]
    ax.legend(handles=handles, loc="center", ncol=len(handles), columnspacing=1.4, handlelength=1.4)
    return fig


def main_final():
    """Extended Data Fig. 8 in journal format from the submitted Source Data workbook."""
    from NMD.config import PROJ_ROOT
    from NMD.manuscript import figstyle

    source = PROJ_ROOT / "manuscript" / "extended" / "source_data" / "FigE8.xlsx"
    predictions, parameters, genomic, dms, rule_ablation, smooth_gain = _load_source_data(source)
    figstyle.save(_panel_a(parameters), FINAL_FIGURE, "a")
    figstyle.save(_panel_b(genomic), FINAL_FIGURE, "b")
    figstyle.save(_panel_dms("c", dms, "spearman_rho", "Spearman ρ"), FINAL_FIGURE, "c")
    figstyle.save(_panel_dms("d", dms, "shape_r_squared", "Shape R²"), FINAL_FIGURE, "d")
    figstyle.save(_panel_sigmoid(
        "e", predictions, parameters, "start_sigmoid",
        "gencode_v26_distance_from_translation_start_nt", np.linspace(0, 250, 300), True,
        "Distance from start codon (nt)", "Normalized NMD efficiency", False), FINAL_FIGURE, "e")
    figstyle.save(_panel_sigmoid(
        "f", predictions, parameters, "ejc_sigmoid",
        "gencode_v26_distance_to_final_exon_exon_junction_nt", np.linspace(0, 100, 300), False,
        "Distance to last exon junction (nt)", "", True), FINAL_FIGURE, "f")
    figstyle.save(_panel_g(predictions, parameters), FINAL_FIGURE, "g")
    figstyle.save(_panel_gain("h", rule_ablation, "rule",
                              ("Last exon", "Start-proximal", "Long exon", "EJC / penultimate exon"),
                              "Held-out R² gain after refitting"), FINAL_FIGURE, "h")
    figstyle.save(_panel_gain("i", smooth_gain, "leaf",
                              ("Start-proximal", "Long exon", "EJC / penultimate exon"),
                              "R² gain over threshold-only leaves"), FINAL_FIGURE, "i")
    figstyle.save(_key_panel(), FINAL_FIGURE, "key")


if __name__ == "__main__":
    main()