"""Median start-proximal response profiles by cluster for Fig. 4h."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger

from NMD.config import TABLES_DIR
from NMD.manuscript.output import get_paths
from NMD.manuscript.SPvar.start_prox_clustering import CLUSTER_COLORS

SCRIPT_NAME = "start_prox_cluster_profiles"

LOESS_MATRIX_FILE = TABLES_DIR / "SP" / "loess_interpolated_matrix.csv"
CLUSTER_TABLE = TABLES_DIR / "SP" / "cluster_assignments.csv"
PROFILE_COLS = [f"PTC_{position}" for position in range(1, 84)]
CLUSTER_LABELS = {
    1: "Strong early evasion",
    2: "Moderate early evasion",
    3: "Weak or absent early evasion",
}


def _load_data() -> pd.DataFrame:
    """Load LOESS profiles and profile-based cluster assignments."""
    if not LOESS_MATRIX_FILE.exists():
        raise FileNotFoundError(
            f"LOESS profile matrix not found at {LOESS_MATRIX_FILE}. "
            "Run NMD.analysis.dms_pca_analysis.main() first."
        )
    if not CLUSTER_TABLE.exists():
        raise FileNotFoundError(
            f"Cluster assignments not found at {CLUSTER_TABLE}. "
            "Run NMD.analysis.start_prox_clustering.main() first."
        )

    profiles_df = pd.read_csv(LOESS_MATRIX_FILE, index_col=0)
    profiles_df.index.name = "gene"
    profiles_df = profiles_df.reset_index()
    clusters_df = pd.read_csv(CLUSTER_TABLE)
    merged = profiles_df.merge(
        clusters_df, on="gene", how="inner", validate="one_to_one",
    )
    logger.info(f"Loaded {len(merged)} clustered LOESS profiles")
    return merged


def plot_cluster_profiles(profiles_df: pd.DataFrame):
    """Plot cluster medians and interquartile ranges."""
    positions = np.arange(1, 84)
    fig, ax = plt.subplots(figsize=(5.2, 4))

    for cluster, color in zip(
        sorted(profiles_df["cluster"].unique()), CLUSTER_COLORS,
    ):
        cluster_profiles = profiles_df.loc[
            profiles_df["cluster"] == cluster, PROFILE_COLS
        ]
        median_profile = cluster_profiles.median(axis=0).to_numpy()
        lower_profile = cluster_profiles.quantile(0.25).to_numpy()
        upper_profile = cluster_profiles.quantile(0.75).to_numpy()
        label = f"{CLUSTER_LABELS[cluster]} (n={len(cluster_profiles)})"
        ax.plot(
            positions, median_profile, color=color, linewidth=2.5, label=label,
        )
        ax.fill_between(
            positions,
            lower_profile,
            upper_profile,
            color=color,
            alpha=0.16,
            linewidth=0,
        )

    ax.axhline(0, color="black", linewidth=0.8, alpha=0.5)
    ax.set_xlabel(
        "PTC position from CDS start (codon)", fontsize=12, fontweight="bold",
    )
    ax.set_ylabel("NMD efficiency", fontsize=12, fontweight="bold")
    ax.set_xlim(1, 83)
    ax.tick_params(axis="both", labelsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(
        "Start-proximal NMD-evasion profiles by cluster",
        fontsize=14,
        fontweight="bold",
        pad=8,
    )
    ax.legend(frameon=True, fontsize=9, loc="lower right")
    fig.tight_layout()
    return fig


def main(
    figure_label: str | None = None,
    figure_number: str | None = None,
    regenerate: bool = False,
):
    """Generate cluster-level start-proximal response profiles."""
    paths = get_paths(
        SCRIPT_NAME, figure_label=figure_label, figure_number=figure_number,
    )

    if not regenerate and paths.source_data.exists():
        logger.info(f"Loading existing source data from {paths.source_data}")
        profiles_df = pd.read_csv(paths.source_data)
    else:
        profiles_df = _load_data()
        profiles_df[["gene", "cluster"] + PROFILE_COLS].to_csv(
            paths.source_data, index=False,
        )
        logger.info(f"Saved source data to {paths.source_data}")

    fig = plot_cluster_profiles(profiles_df)
    fig.savefig(paths.figure_png, dpi=300, bbox_inches="tight")
    fig.savefig(paths.figure_pdf, bbox_inches="tight")
    logger.info(f"Saved figure to {paths.figure_png}")
    plt.close(fig)


if __name__ == "__main__":
    main()