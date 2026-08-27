"""Hierarchical clustering of DMS start-proximal NMD-efficiency profiles."""

import pandas as pd
import numpy as np
from loguru import logger
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

from NMD.config import TABLES_DIR

# Input / output
LOESS_MATRIX_FILE = TABLES_DIR / "SP" / "loess_interpolated_matrix.csv"
CLUSTER_TABLE = TABLES_DIR / "SP" / "cluster_assignments.csv"
CLUSTER_DIAGNOSTICS_FILE = TABLES_DIR / "SP" / "cluster_number_diagnostics.csv"

# Clustering configuration
N_CLUSTERS = 3
MIN_EXPLAINED_VARIANCE = 0.95
MIN_CLUSTERS = 2
MAX_CLUSTERS = 8
N_BOOTSTRAPS = 500
RANDOM_SEED = 42


def _bootstrap_stability(
    profiles: np.ndarray,
    base_labels: np.ndarray,
    n_components: int,
    n_clusters: int,
) -> tuple[float, float, float]:
    """Estimate assignment stability by resampling profiled positions."""
    random_generator = np.random.default_rng(RANDOM_SEED + n_clusters)
    adjusted_rand_indices = []
    for _ in range(N_BOOTSTRAPS):
        sampled_columns = random_generator.choice(
            profiles.shape[1], profiles.shape[1], replace=True,
        )
        sampled_scores = PCA(n_components=n_components).fit_transform(
            profiles[:, sampled_columns]
        )
        sampled_labels = fcluster(
            linkage(sampled_scores, method="ward", metric="euclidean"),
            n_clusters,
            criterion="maxclust",
        )
        adjusted_rand_indices.append(
            adjusted_rand_score(base_labels, sampled_labels)
        )

    return tuple(
        float(value)
        for value in np.quantile(adjusted_rand_indices, [0.25, 0.5, 0.75])
    )


def perform_hierarchical_clustering(
    profiles_df: pd.DataFrame,
    n_clusters: int = N_CLUSTERS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cluster genes by PCA-reduced LOESS NMD-efficiency profiles.

    Args:
        profiles_df: DataFrame with genes as rows and PTC positions as columns.
        n_clusters: Number of clusters for Ward linkage.

    Returns:
        Cluster assignments and cluster-number diagnostics.
    """

    pca = PCA().fit(profiles_df)
    cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
    n_components = int(np.searchsorted(cumulative_variance, MIN_EXPLAINED_VARIANCE) + 1)
    scores = pca.transform(profiles_df)[:, :n_components]
    explained_variance = cumulative_variance[n_components - 1]
    logger.info(
        f"Clustering on {n_components} profile PCs explaining "
        f"{explained_variance:.1%} of variance"
    )

    hierarchy = linkage(scores, method="ward", metric="euclidean")
    diagnostics = []
    for cluster_count in range(MIN_CLUSTERS, MAX_CLUSTERS + 1):
        labels = fcluster(hierarchy, cluster_count, criterion="maxclust")
        cluster_sizes = pd.Series(labels).value_counts()
        stability_q1, stability_median, stability_q3 = _bootstrap_stability(
            profiles_df.to_numpy(), labels, n_components, cluster_count,
        )
        diagnostics.append({
            "n_clusters": cluster_count,
            "silhouette": silhouette_score(scores, labels),
            "davies_bouldin": davies_bouldin_score(scores, labels),
            "calinski_harabasz": calinski_harabasz_score(scores, labels),
            "smallest_cluster": int(cluster_sizes.min()),
            "largest_cluster": int(cluster_sizes.max()),
            "n_profile_pcs": n_components,
            "explained_variance": explained_variance,
            "bootstrap_ari_q1": stability_q1,
            "bootstrap_ari_median": stability_median,
            "bootstrap_ari_q3": stability_q3,
        })

    cluster_labels = fcluster(hierarchy, n_clusters, criterion="maxclust")
    early_profile = profiles_df.iloc[:, :15].median(axis=1)
    early_medians = pd.DataFrame({
        "cluster": cluster_labels,
        "early_nmd_efficiency": early_profile,
    }).groupby("cluster")["early_nmd_efficiency"].median()
    cluster_order = early_medians.sort_values().index
    label_map = {old_label: new_label for new_label, old_label in enumerate(cluster_order, 1)}

    result = pd.DataFrame({
        "gene": profiles_df.index,
        "cluster": [label_map[label] for label in cluster_labels],
    })

    for i in range(1, n_clusters + 1):
        genes = result.loc[result["cluster"] == i, "gene"].tolist()
        logger.info(f"Cluster {i}: {len(genes)} genes — {', '.join(genes[:5])}{'…' if len(genes) > 5 else ''}")

    return result, pd.DataFrame(diagnostics)


def main(force_recompute: bool = False):
    """Load sigmoid params, cluster genes, and save cluster_assignments.csv.

    Args:
        force_recompute: Recompute even if the output file already exists.
    """
    if CLUSTER_TABLE.exists() and not force_recompute:
        logger.info(f"Cluster assignments already exist at {CLUSTER_TABLE}; skipping (use force_recompute=True to override)")
        return pd.read_csv(CLUSTER_TABLE)

    if not LOESS_MATRIX_FILE.exists():
        raise FileNotFoundError(
            f"LOESS profile matrix not found at {LOESS_MATRIX_FILE}. "
            "Run NMD.analysis.dms_pca_analysis.main() first."
        )

    profiles_df = pd.read_csv(LOESS_MATRIX_FILE, index_col=0)
    logger.info(f"Loaded start-proximal profiles for {len(profiles_df)} genes")

    cluster_df, diagnostics_df = perform_hierarchical_clustering(profiles_df)

    CLUSTER_TABLE.parent.mkdir(parents=True, exist_ok=True)
    cluster_df.to_csv(CLUSTER_TABLE, index=False)
    diagnostics_df.to_csv(CLUSTER_DIAGNOSTICS_FILE, index=False)
    logger.success(f"Saved cluster assignments ({len(cluster_df)} genes) to {CLUSTER_TABLE}")
    logger.success(f"Saved cluster-number diagnostics to {CLUSTER_DIAGNOSTICS_FILE}")

    return cluster_df


if __name__ == "__main__":
    main(force_recompute=True)
