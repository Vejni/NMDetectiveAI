#!/usr/bin/env python
"""Plot representative chromosome-split performance across evaluation datasets."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from NMD.config import PROJ_ROOT


OUTPUT_PATH = PROJ_ROOT / "manuscript/figures/review_figs/chromosome_split_performance.png"
CV_METRICS_PATH = (
    PROJ_ROOT
    / "out/PTC/sensitivity_phase1/CV5fold_phase1_somatic_5fold_normalize/all_folds_stratified_metrics.csv"
)
REFERENCE_PATH = PROJ_ROOT / "reviews/sensitivity/valsplit/nmdetectiveai_dataset_reference.csv"
DATASET_ORDER = ["somatic TCGA", "GTEx", "germline TCGA"]
DATASET_COLORS = {
    "somatic TCGA": "#1b9e77",
    "GTEx": "#7570b3",
    "germline TCGA": "#d95f02",
}
SUBSET_LABELS = {
    "source_somatic": "somatic TCGA",
    "source_GTEx": "GTEx",
    "source_germline_TCGA": "germline TCGA",
}


def main():
    """Generate the retained representative-split performance figure."""
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(CV_METRICS_PATH)
    metrics = metrics.loc[metrics["subset"].isin(SUBSET_LABELS)].copy()
    metrics["dataset"] = metrics["subset"].map(SUBSET_LABELS)
    reference = pd.read_csv(REFERENCE_PATH)
    reference["dataset"] = reference["dataset"].replace(
        {"somatic_TCGA": "somatic TCGA", "germline_TCGA": "germline TCGA"}
    )

    sns.set_theme(style="whitegrid", context="talk")
    figure, axes = plt.subplots(1, 4, figsize=(21, 7.5))
    panels = [
        ("correlation", "Pearson r", "Pearson r"),
        ("r_squared", r"$R^2$", r"$R^2$"),
        ("mse", "Mean squared error", "MSE"),
        (
            "spearman_vs_reference_model",
            "Prediction agreement",
            r"Spearman $\rho$ vs NMDetective-AI-original",
        ),
    ]

    for axis, (metric, title, ylabel) in zip(axes, panels):
        sns.boxplot(
            data=metrics,
            x="dataset",
            y=metric,
            hue="dataset",
            order=DATASET_ORDER,
            palette=DATASET_COLORS,
            showfliers=False,
            legend=False,
            ax=axis,
        )
        sns.stripplot(
            data=metrics,
            x="dataset",
            y=metric,
            order=DATASET_ORDER,
            color="black",
            size=4,
            alpha=0.7,
            ax=axis,
        )
        if metric != "spearman_vs_reference_model":
            for x_position, dataset in enumerate(DATASET_ORDER):
                value = reference.loc[reference["dataset"].eq(dataset), metric].iloc[0]
                axis.scatter(
                    x_position,
                    value,
                    marker="D",
                    s=80,
                    color="#c83e4d",
                    edgecolor="white",
                    linewidth=0.8,
                    zorder=10,
                    label="NMDetective-AI-original" if x_position == 0 else None,
                )
        axis.set_title(title)
        axis.set_xlabel("")
        axis.set_ylabel(ylabel)
        axis.tick_params(axis="x", rotation=20)

    axes[0].legend(frameon=True, fontsize=9, loc="best")
    figure.tight_layout()
    figure.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
