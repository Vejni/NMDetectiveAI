#!/usr/bin/env python
"""Plot source-stratified sensitivity to regression adjustments."""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from NMD.config import PROJ_ROOT


OUTPUT_PATH = PROJ_ROOT / "manuscript/figures/review_figs/regression_metrics.png"
SOURCE_METRICS_PATH = (
    PROJ_ROOT / "reviews/sensitivity/regression/phase3_regression_source_metrics.csv"
)

# Keep this order aligned with PHASE3_EXPERIMENT_SPECS in NMD/data/data.py.
RUN_ORDER = [
    "phase3_no_regression",
    "phase3_tissue_pcs_regression",
    "phase3_current_regression",
    "phase3_purity_regression",
    "phase3_vaf_regression",
    "phase3_half_life_regression",
    "phase3_half_life_cds_length_regression",
]
RUN_LABELS = {
    "phase3_no_regression": "No adjustment",
    "phase3_tissue_pcs_regression": "Regress out tissue PCs",
    "phase3_current_regression": "+ mRNA levels",
    "phase3_purity_regression": "+ purity & ploidy",
    "phase3_vaf_regression": "+ MAF",
    "phase3_half_life_regression": "+ RNA half-life",
    "phase3_half_life_cds_length_regression": "+ CDS topology",
}

SOURCE_ORDER = ["source_somatic", "source_germline", "source_GTEx"]
SOURCE_LABELS = {
    "source_somatic": "somatic holdout",
    "source_germline": "germline holdout",
    "source_GTEx": "GTEx",
}
SOURCE_COLORS = {
    "somatic holdout": "#1b9e77",
    "germline holdout": "#d95f02",
    "GTEx": "#7570b3",
}
PANELS = [
    ("correlation", "Pearson r (higher is better)", "Pearson r"),
    ("r_squared", r"$R^2$ (higher is better)", r"$R^2$"),
    ("mse", "Mean squared error (lower is better)", "MSE"),
    (
        "spearman_vs_reference_model",
        "Agreement with NMDetective-AI-original",
        r"Spearman $\rho$",
    ),
]


def load_source_metrics() -> pd.DataFrame:
    """Load the preserved source-stratified metrics for the regression experiments."""
    source_metrics = pd.read_csv(SOURCE_METRICS_PATH)
    source_metrics = source_metrics.loc[source_metrics["subset"].isin(SOURCE_ORDER)].copy()
    source_metrics["run"] = pd.Categorical(
        source_metrics["run"], categories=RUN_ORDER, ordered=True
    )
    source_metrics["source"] = source_metrics["subset"].map(SOURCE_LABELS)
    return source_metrics.sort_values(["run", "source"]).reset_index(drop=True)


def main() -> None:
    """Generate the regression-adjustment sensitivity review figure."""
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    source_metrics = load_source_metrics()
    long_metrics = source_metrics.melt(
        id_vars=["run", "source"],
        value_vars=[panel[0] for panel in PANELS],
        var_name="metric",
        value_name="value",
    )

    sns.set_theme(style="whitegrid", context="talk")
    figure, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True)
    for index, (metric, title, ylabel) in enumerate(PANELS):
        axis = axes.flat[index]
        subset = long_metrics.loc[long_metrics["metric"].eq(metric)]
        sns.lineplot(
            data=subset,
            x="run",
            y="value",
            hue="source",
            hue_order=list(SOURCE_LABELS.values()),
            style="source",
            markers=True,
            dashes=False,
            linewidth=2.0,
            palette=SOURCE_COLORS,
            ax=axis,
        )
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.set_xlabel("")
        axis.set_xticks(range(len(RUN_ORDER)))
        if index == 0:
            axis.legend(title="Evaluation set", loc="best")
        else:
            legend = axis.get_legend()
            if legend is not None:
                legend.remove()

    for axis in axes[-1]:
        axis.set_xticklabels(
            [RUN_LABELS[run] for run in RUN_ORDER],
            rotation=20,
            ha="right",
        )

    figure.tight_layout()
    figure.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()