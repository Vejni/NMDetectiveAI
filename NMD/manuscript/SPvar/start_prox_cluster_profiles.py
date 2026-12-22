"""Median start-proximal response profiles by cluster for Fig. 4h."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger

from NMD.config import TABLES_DIR
from NMD.manuscript import figstyle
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
    """Fig. 4h: median (line) and interquartile range (band) of the LOESS-interpolated DMS
    profiles of the genes in each cluster."""
    positions = np.arange(1, 84)
    fig, ax = figstyle.figure("Fig4", "h")
    rows, n_rows = [], []
    for cluster, color in zip(sorted(profiles_df["cluster"].unique()), CLUSTER_COLORS):
        cluster_profiles = profiles_df.loc[profiles_df["cluster"] == cluster, PROFILE_COLS]
        median = cluster_profiles.median(axis=0).to_numpy()
        lower = cluster_profiles.quantile(0.25).to_numpy()
        upper = cluster_profiles.quantile(0.75).to_numpy()
        ax.plot(positions, median, color=color, linewidth=1.0,
                label=f"{CLUSTER_LABELS[cluster]} (n = {len(cluster_profiles)})")
        ax.fill_between(positions, lower, upper, color=color, alpha=0.16, linewidth=0)
        rows.append(pd.DataFrame({"cluster": cluster, "cluster name": CLUSTER_LABELS[cluster],
                                  "PTC position (codon)": positions, "median": median,
                                  "25th percentile": lower, "75th percentile": upper}))
    ax.axhline(0, color="black", linewidth=0.5, alpha=0.5)
    ax.set_xlabel("PTC position from CDS start (codon)")
    ax.set_ylabel("NMD efficiency")
    ax.set_xlim(1, 83)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.85)

    inputs = profiles_df[["gene", "cluster"] + PROFILE_COLS].rename(
        columns={c: f"codon {c.split('_')[1]}" for c in PROFILE_COLS})
    figstyle.attach_data(fig, {"4h": pd.concat(rows, ignore_index=True), "4h gene profiles": inputs})
    return fig


def main(
    figure_label: str | None = None,
    figure_number: str | None = None,
    regenerate: bool = False,
):
    """Generate Fig. 4h (the source data file is only written when regenerate is True)."""
    paths = get_paths(SCRIPT_NAME, figure_label=figure_label, figure_number=figure_number)

    if not regenerate and paths.source_data.exists():
        logger.info(f"Loading existing source data from {paths.source_data}")
        profiles_df = pd.read_csv(paths.source_data)
    else:
        profiles_df = _load_data()
        profiles_df[["gene", "cluster"] + PROFILE_COLS].to_csv(paths.source_data, index=False)
        logger.info(f"Saved source data to {paths.source_data}")

    fig = plot_cluster_profiles(profiles_df)
    pdf = figstyle.save(fig, "Fig4", "h")
    logger.success(f"Fig. 4h saved: {pdf}")


if __name__ == "__main__":
    main()
