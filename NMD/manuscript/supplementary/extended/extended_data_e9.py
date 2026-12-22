"""Create Extended Data Fig. 9 from gnomAD sensitivity analyses."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger

from NMD.config import MANUSCRIPT_EXTENDED_DIR, MANUSCRIPT_SUPPLEMENTARY_FIGURES_DIR
from NMD.manuscript.output import get_paths
from NMD.manuscript.supplementary import (
    gnomad_rule_ai_disagreements,
    intermediate_class_sensitivity,
)

SCRIPT_NAME = "extended_data_e9"
DPI = 300
FIGURE_SIZE = (18, 18)
LEGACY_SOURCE_DIR = MANUSCRIPT_SUPPLEMENTARY_FIGURES_DIR / "source_data"
RULE_AI_SOURCE = MANUSCRIPT_EXTENDED_DIR / "source_data" / "FigE9.xlsx"
POLICY_COLUMNS = [
    "gene_symbol", "n_variants", "log_odds_t1", "ci_lower_t1", "ci_upper_t1",
    "log_odds_t2", "ci_lower_t2", "ci_upper_t2", "loeuf_decile",
]


def _save_source_data(
    policy_tables, cohort_scores, parameters, rule_ai_data, source_path
):
    """Save only values required to redraw Extended Data Fig. 9."""
    with pd.ExcelWriter(source_path, engine="openpyxl") as writer:
        for policy, data in policy_tables.items():
            data[POLICY_COLUMNS].to_excel(writer, sheet_name=policy, index=False)
        cohort_scores[["NMDetectiveAI_prediction", "frequency"]].to_excel(
            writer, sheet_name="cohort_scores", index=False
        )
        parameters.to_excel(writer, sheet_name="gmm_parameters", index=False)
        scores, summary, thresholds = rule_ai_data
        scores[["comparison_group", "NMDetectiveAI_prediction"]].to_excel(
            writer, sheet_name="rule_ai_scores", index=False
        )
        summary[["comparison_group", "count", "median_score"]].to_excel(
            writer, sheet_name="rule_ai_summary", index=False
        )
        pd.DataFrame({"lower_boundary": thresholds}).to_excel(
            writer, sheet_name="rule_ai_thresholds", index=False
        )


def _load_source_data(source_path):
    """Load plotting data from the Extended Data Fig. 9 workbook."""
    sheets = pd.read_excel(source_path, sheet_name=None)
    policies = {
        policy: sheets[policy]
        for policy, _ in intermediate_class_sensitivity.POLICIES
    }
    rule_ai_data = (
        sheets["rule_ai_scores"],
        sheets["rule_ai_summary"],
        tuple(sheets["rule_ai_thresholds"]["lower_boundary"].dropna()),
    )
    return (
        policies,
        sheets["cohort_scores"],
        sheets["gmm_parameters"],
        rule_ai_data,
    )


def _load_legacy_source_data():
    """Load former FigS15 and FigS16 plotting workbooks."""
    policy_path = LEGACY_SOURCE_DIR / "FigS15" / "FigS15.xlsx"
    policy_tables = {
        policy: pd.read_excel(policy_path, sheet_name=policy)
        for policy, _ in intermediate_class_sensitivity.POLICIES
    }
    cohort_path = LEGACY_SOURCE_DIR / "FigS16" / "FigS16.xlsx"
    cohort_scores = pd.read_excel(cohort_path, sheet_name="Cohort_Scores")
    parameters = pd.read_excel(cohort_path, sheet_name="GMM_Parameters")
    return policy_tables, cohort_scores, parameters


def _load_rule_ai_source_data(source_path):
    """Load rule/AI plotting tables from supplementary or Extended Data data."""
    sheets = pd.read_excel(source_path, sheet_name=None)
    if "rule_ai_scores" in sheets:
        return (
            sheets["rule_ai_scores"],
            sheets["rule_ai_summary"],
            tuple(sheets["rule_ai_thresholds"]["lower_boundary"].dropna()),
        )
    return gnomad_rule_ai_disagreements._load_rule_ai_source_data(source_path)


def plot_from_tables(policy_tables, cohort_scores, parameters, rule_ai_data):
    """Draw intermediate-call sensitivity and cohort score panels."""
    figure = plt.figure(figsize=FIGURE_SIZE)
    cohort_figure, rule_figure, policy_figure = figure.subfigures(
        3, 1, height_ratios=(0.72, 0.72, 1.35), hspace=0.03
    )
    thresholds = tuple(parameters["lower_boundary"].dropna().tolist())
    gnomad_rule_ai_disagreements.plot_cohort_distributions(
        cohort_scores, parameters, thresholds,
        container=cohort_figure, panel_labels=("a", "b"),
    )
    gnomad_rule_ai_disagreements.plot_rule_ai_panels(
        *rule_ai_data, container=rule_figure, panel_labels=("c", "d")
    )
    intermediate_class_sensitivity.plot_from_tables(
        policy_tables, container=policy_figure, panel_labels=("e", "f")
    )
    return figure


def main(figure_label=None, figure_number=None, regenerate=False):
    """Generate Extended Data Fig. 9 and its plotting-only source workbook."""
    paths = get_paths(SCRIPT_NAME, figure_label, figure_number, ".xlsx")
    legacy_paths = [
        LEGACY_SOURCE_DIR / "FigS15" / "FigS15.xlsx",
        LEGACY_SOURCE_DIR / "FigS16" / "FigS16.xlsx",
    ]
    required_sheets = {
        "rule_ai_scores", "rule_ai_summary", "rule_ai_thresholds"
    }
    source_sheets = (
        pd.read_excel(paths.source_data, sheet_name=None)
        if paths.source_data.exists() and not regenerate
        else {}
    )
    if (
        required_sheets.issubset(source_sheets)
        and list(source_sheets["cohort_scores"].columns)
        == ["NMDetectiveAI_prediction", "frequency"]
    ):
        data = _load_source_data(paths.source_data)
    elif paths.source_data.exists() and not regenerate:
        policy_tables = {
            policy: source_sheets[policy]
            for policy, _ in intermediate_class_sensitivity.POLICIES
        }
        rule_ai_data = (
            source_sheets["rule_ai_scores"],
            source_sheets["rule_ai_summary"],
            tuple(source_sheets["rule_ai_thresholds"]["lower_boundary"].dropna()),
        )
        data = (
            policy_tables,
            source_sheets["cohort_scores"],
            source_sheets["gmm_parameters"],
            rule_ai_data,
        )
        _save_source_data(*data, paths.source_data)
    elif not regenerate and all(path.exists() for path in legacy_paths):
        legacy_data = _load_legacy_source_data()
        rule_ai_data = _load_rule_ai_source_data(RULE_AI_SOURCE)
        data = (*legacy_data, rule_ai_data)
        _save_source_data(*data, paths.source_data)
    else:
        policy_tables = intermediate_class_sensitivity.load_policy_tables()
        cohort_scores, _, _, thresholds = (
            gnomad_rule_ai_disagreements.process_data(regenerate=True)
        )
        parameters = gnomad_rule_ai_disagreements.gmm_parameter_table(thresholds)
        _, scores, summary, rule_thresholds = (
            gnomad_rule_ai_disagreements.process_data(regenerate=True)
        )
        data = (
            policy_tables,
            cohort_scores,
            parameters,
            (scores, summary, rule_thresholds),
        )
        _save_source_data(*data, paths.source_data)

    figure = plot_from_tables(*data)
    figure.savefig(paths.figure_png, dpi=DPI, bbox_inches="tight")
    figure.savefig(paths.figure_pdf, bbox_inches="tight")
    plt.close(figure)
    logger.success(f"Extended Data Fig. 9 saved to {paths.figure_png}")


FINAL_FIGURE = "FigE9"
EVADING_COLOR = "#ff9e9d"
TRIGGERING_COLOR = "#022778"
COMPONENT_COLORS = {"Evading": EVADING_COLOR, "Intermediate": "#9e9e9e", "Triggering": TRIGGERING_COLOR}
THRESHOLD_STYLE = {"linestyle": (0, (1, 1.5)), "linewidth": 0.8}


def _minus(text):
    return text.replace("-", "\u2212")


def _thresholds(ax, thresholds):
    for value, color in zip(thresholds, (EVADING_COLOR, TRIGGERING_COLOR)):
        ax.axvline(value, color=color, **THRESHOLD_STYLE)


def _cohort_panel(panel, cohort_scores, parameters, frequency, ylabel):
    from scipy import stats
    from NMD.manuscript import figstyle

    fig, ax = figstyle.figure(FINAL_FIGURE, panel)
    predictions = cohort_scores.loc[cohort_scores["frequency"].eq(frequency),
                                    "NMDetectiveAI_prediction"].to_numpy()
    x = np.linspace(predictions.min(), predictions.max(), 1000)
    counts, edges, _ = ax.hist(predictions, bins=100, density=True, color="#d9d9d9", linewidth=0)
    components = {row.component: row.weight * stats.norm.pdf(x, row.mean, row.standard_deviation)
                  for row in parameters.itertuples(index=False)}
    ax.plot(x, np.sum(list(components.values()), axis=0), color="black", linewidth=0.9)
    for name, density in components.items():
        ax.plot(x, density, color=COMPONENT_COLORS[name], linestyle=(0, (3, 2)), linewidth=0.8)
    thresholds = tuple(parameters["lower_boundary"].dropna())
    _thresholds(ax, thresholds)
    ax.text(0.98, 0.95, f"{frequency} PTCs\nn = {len(predictions):,}", transform=ax.transAxes,
            ha="right", va="top")
    ax.set_xlabel("NMDetective-AI prediction")
    ax.set_ylabel(ylabel)
    curves = pd.DataFrame({"NMDetective-AI prediction": x, "mixture density": np.sum(list(components.values()), axis=0),
                           **{f"{k} component density": v for k, v in components.items()}})
    figstyle.attach_data(fig, {
        f"{panel} {frequency} scores": pd.DataFrame({"NMDetective-AI prediction": predictions}),
        f"{panel} histogram": pd.DataFrame({"bin start": edges[:-1], "bin end": edges[1:], "density": counts}),
        f"{panel} mixture curves": curves,
        f"{panel} mixture parameters": parameters.rename(columns={"lower_boundary": "class lower boundary"}),
    })
    return fig


def _rule_panel(panel, scores, summary, thresholds, groups, label, ylabel):
    from NMD.manuscript import figstyle

    fig, ax = figstyle.figure(FINAL_FIGURE, panel)
    bins = np.linspace(scores["NMDetectiveAI_prediction"].min(), scores["NMDetectiveAI_prediction"].max(), 70)
    lines, hist_rows = [], []
    for group in groups:
        values = scores.loc[scores["comparison_group"].eq(group), "NMDetectiveAI_prediction"]
        row = summary.loc[summary["comparison_group"].eq(group)].iloc[0]
        color = TRIGGERING_COLOR if group.endswith("AI triggering") else EVADING_COLOR
        counts, _, _ = ax.hist(values, bins=bins, density=True, color=color, alpha=0.6, linewidth=0)
        ai = group.rsplit("AI ", 1)[-1]
        lines.append(f"AI {ai}: n = {int(row['count']):,}\nmedian {row['median_score']:.2f}")
        hist_rows.append(pd.DataFrame({"group": group, "bin start": bins[:-1], "bin end": bins[1:],
                                       "density": counts}))
    _thresholds(ax, thresholds)
    ax.text(0.45, 0.95, label + "\n\n" + _minus("\n".join(lines)), transform=ax.transAxes,
            ha="center", va="top", linespacing=1.2)
    ax.set_xlabel("NMDetective-AI prediction")
    ax.set_ylabel(ylabel)
    figstyle.attach_data(fig, {
        f"{panel} scores": scores.loc[scores["comparison_group"].isin(groups)],
        f"{panel} histogram": pd.concat(hist_rows, ignore_index=True),
        f"{panel} summary": summary.loc[summary["comparison_group"].isin(groups)].rename(columns={
            "count": "n PTCs", "median_score": "median NMDetective-AI prediction"}),
        f"{panel} AI class thresholds": pd.DataFrame({"threshold": ["evading upper", "triggering lower"],
                                                      "NMDetective-AI prediction": thresholds}),
    })
    return fig


def _policy_panel(panel, data, label, colorbar):
    import matplotlib.colors as mcolors
    from matplotlib import cm
    from NMD.manuscript import figstyle

    fig, ax = figstyle.figure(FINAL_FIGURE, panel)
    cmap = mcolors.LinearSegmentedColormap.from_list("loeuf", [EVADING_COLOR, TRIGGERING_COLOR])
    norm = mcolors.Normalize(vmin=0, vmax=9)
    data = data.sort_values("log_odds_t1").reset_index(drop=True)
    for i, row in data.iterrows():
        color = cmap(norm(row["loeuf_decile"])) if pd.notna(row["loeuf_decile"]) else "#808080"
        for test, dy, face in (("t1", 0.2, color), ("t2", -0.2, "white")):
            est, lo, hi = row[f"log_odds_{test}"], row[f"ci_lower_{test}"], row[f"ci_upper_{test}"]
            ax.errorbar(est, i + dy, xerr=[[max(0, est - lo)], [max(0, hi - est)]], fmt="o", markersize=2.6,
                        color=color, markerfacecolor=face, markeredgecolor=color, markeredgewidth=0.6,
                        elinewidth=0.6, capsize=0)
    n_evading = int((data["log_odds_t1"] < 0).sum())
    ax.axhline(n_evading - 0.5, color="gray", linestyle="--", linewidth=figstyle.LINE_PT)
    ax.axvline(0, color="gray", linestyle=":", linewidth=figstyle.LINE_PT)
    ax.set_yticks(range(len(data)), [f"{g} ({int(n)})" for g, n in zip(data["gene_symbol"], data["n_variants"])])
    ax.set_ylim(-0.7, len(data) - 0.3)
    ax.set_xlabel("ln OR, NMD-triggering vs NMD-evading PTCs")
    ax.set_ylabel("Gene (PTCs)")
    ax.set_title(label, loc="left")
    if colorbar:
        cax = ax.inset_axes([0.06, 0.62, 0.025, 0.25])
        cbar = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, ticks=[0, 9])
        cbar.solids.set_rasterized(False)
        cbar.outline.set_linewidth(0.4)
        cbar.ax.set_yticklabels(["0 (constrained)", "9"])
        cbar.set_label("LOEUF decile", fontsize=figstyle.SMALL_PT, labelpad=1)
        cbar.ax.yaxis.set_label_position("left")
        cbar.ax.tick_params(labelsize=figstyle.SMALL_PT, length=1.5, pad=1)
        ax.scatter([], [], s=6, color="#808080", label="LOEUF not available")
        ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.6), handletextpad=0.2, borderaxespad=0)
    figstyle.attach_data(fig, {f"{panel} gene-level selection": data[POLICY_COLUMNS].rename(columns={
        "n_variants": "PTCs", "loeuf_decile": "LOEUF decile",
        "log_odds_t1": "Test 1 ln OR", "ci_lower_t1": "Test 1 95% CI lower", "ci_upper_t1": "Test 1 95% CI upper",
        "log_odds_t2": "Test 2 ln OR", "ci_lower_t2": "Test 2 95% CI lower", "ci_upper_t2": "Test 2 95% CI upper"})})
    return fig


def _key_panel():
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from NMD.manuscript import figstyle

    fig, ax = figstyle.figure(FINAL_FIGURE, "key")
    ax.axis("off")
    handles = [Line2D([], [], color="black", linewidth=0.9, label="Rare-fitted mixture")]
    handles += [Line2D([], [], color=c, linestyle=(0, (3, 2)), linewidth=0.8, label=f"{k} component")
                for k, c in COMPONENT_COLORS.items()]
    handles += [Line2D([], [], color="0.3", label="AI class thresholds", **THRESHOLD_STYLE),
                Patch(facecolor=EVADING_COLOR, alpha=0.6, label="AI evading"),
                Patch(facecolor=TRIGGERING_COLOR, alpha=0.6, label="AI triggering"),
                Line2D([], [], marker="o", linestyle="none", color="#555555", markersize=2.6, label="Test 1"),
                Line2D([], [], marker="o", linestyle="none", color="#555555", markerfacecolor="white",
                       markersize=2.6, markeredgewidth=0.6, label="Test 2")]
    ax.legend(handles=handles, loc="center", ncol=len(handles), columnspacing=1.0, handlelength=1.5,
              handletextpad=0.4)
    return fig


def main_final():
    """Extended Data Fig. 9 in journal format from the submitted Source Data workbook."""
    from NMD.config import PROJ_ROOT
    from NMD.manuscript import figstyle

    source = PROJ_ROOT / "manuscript" / "extended" / "source_data" / "FigE9.xlsx"
    policies, cohort_scores, parameters, (scores, summary, thresholds) = _load_source_data(source)
    figstyle.save(_cohort_panel("a", cohort_scores, parameters, "Rare", "Density"), FINAL_FIGURE, "a")
    figstyle.save(_cohort_panel("b", cohort_scores, parameters, "Common", ""), FINAL_FIGURE, "b")
    groups = gnomad_rule_ai_disagreements.GROUP_ORDER
    figstyle.save(_rule_panel("c", scores, summary, thresholds, groups[:2], "Rule-triggering PTCs", "Density"),
                  FINAL_FIGURE, "c")
    figstyle.save(_rule_panel("d", scores, summary, thresholds, groups[2:], "Rule-evading PTCs", ""),
                  FINAL_FIGURE, "d")
    for (policy, _), panel, label in zip(intermediate_class_sensitivity.POLICIES, "ef",
                                         ("Intermediate calls counted as NMD-evading",
                                          "Intermediate calls counted as NMD-triggering")):
        figstyle.save(_policy_panel(panel, policies[policy], label, panel == "f"), FINAL_FIGURE, panel)
    figstyle.save(_key_panel(), FINAL_FIGURE, "key")


if __name__ == "__main__":
    main()