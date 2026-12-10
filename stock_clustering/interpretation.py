"""Turn K-Means cluster IDs into business risk categories."""
import pandas as pd

from .config import MODEL_FEATURES, RECOMMENDATIONS, RISK_ORDER


def centroids_original_units(preprocessor, kmeans) -> pd.DataFrame:
    scaler = preprocessor.named_steps["scaler"]
    return pd.DataFrame(scaler.inverse_transform(kmeans.cluster_centers_),
                        columns=MODEL_FEATURES)


def derive_cluster_mapping(centroids: pd.DataFrame) -> dict[int, str]:
    """Lowest centroid stock/minimum ratio -> Kritis, highest -> Aman.

    The mapping comes from the fitted centroids, never from the raw cluster number.
    """
    if len(centroids) != len(RISK_ORDER):
        raise ValueError(f"Mapping needs {len(RISK_ORDER)} clusters, got {len(centroids)}")
    order = centroids["rasio_stok_minimum"].sort_values().index
    return {int(cid): RISK_ORDER[rank] for rank, cid in enumerate(order)}


def cluster_profile(df: pd.DataFrame, labels, mapping) -> pd.DataFrame:
    d = df.assign(cluster_id=labels, risk_category=[mapping[int(l)] for l in labels])
    prof = d.groupby(["cluster_id", "risk_category"]).agg(
        n_products=("product_id", "count"),
        rasio_mean=("rasio_stok_minimum", "mean"),
        rasio_min=("rasio_stok_minimum", "min"),
        rasio_max=("rasio_stok_minimum", "max"),
        selisih_mean=("selisih_stok", "mean"),
        stok_mean=("jumlah_stok", "mean"),
        stok_zero=("jumlah_stok", lambda s: int((s == 0).sum())),
        batas_min_mean=("batas_minimum", "mean"),
    ).round(2).reset_index()
    prof["recommendation"] = prof["risk_category"].map(RECOMMENDATIONS)
    return prof
