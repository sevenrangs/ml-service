"""End-to-end training: clean -> preprocess -> select k -> fit -> interpret -> save."""
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from . import config as C
from .evaluation import (bootstrap_stability, clustering_metrics, elbow_k,
                         scan_k, seed_stability)
from .features import compute_stock_features
from .interpretation import (centroids_original_units, cluster_profile,
                             derive_cluster_mapping)
from .preprocessing import build_preprocessor, clean_dataset, load_dataset
from .serialization import save_artifact


def train(data_path=C.DATA_PATH, n_clusters: int | None = None, save=True, verbose=True):
    raw = load_dataset(data_path)
    df, clean_report = clean_dataset(raw)
    df[C.MODEL_FEATURES] = compute_stock_features(df[C.INPUT_FEATURES])

    preprocessor = build_preprocessor()
    X = preprocessor.fit_transform(df[C.INPUT_FEATURES])  # fit on training data only

    scan = scan_k(X, C.K_RANGE)
    k_elbow = elbow_k(scan)
    k_sil = max(scan, key=lambda r: r["silhouette"])["k"]
    # Business target is 3 risk levels; accept it when the elbow agrees.
    k = n_clusters or (3 if k_elbow == 3 else k_elbow)
    if k != len(C.RISK_ORDER):
        raise ValueError(f"Selected k={k} cannot map to {C.RISK_ORDER}; review analysis.")

    kmeans = KMeans(n_clusters=k, n_init=C.N_INIT, random_state=C.RANDOM_STATE).fit(X)
    labels = kmeans.labels_
    metrics = clustering_metrics(X, labels)
    metrics["inertia"] = round(float(kmeans.inertia_), 4)
    metrics["seed_stability_ari"] = seed_stability(X, k, labels)
    metrics["bootstrap_stability_ari"] = bootstrap_stability(X, k)
    metrics["ari_vs_rule_based_status_stok"] = round(float(
        adjusted_rand_score(df[C.REFERENCE_LABEL_COLUMN], labels)), 4)

    centroids = centroids_original_units(preprocessor, kmeans)
    mapping = derive_cluster_mapping(centroids)
    profile = cluster_profile(df, labels, mapping)
    crosstab = pd.crosstab(pd.Series([mapping[l] for l in labels], name="risk_category"),
                           df[C.REFERENCE_LABEL_COLUMN])

    # Per-cluster distance threshold (max training distance x 1.5) to flag unusual inputs.
    d = kmeans.transform(X)[np.arange(len(X)), labels]
    thresholds = {int(c): round(float(d[labels == c].max() * 1.5), 4) for c in range(k)}

    artifact = {
        "preprocessor": preprocessor, "model": kmeans,
        "feature_names": list(C.INPUT_FEATURES), "model_features": list(C.MODEL_FEATURES),
        "cluster_mapping": mapping, "recommendations": dict(C.RECOMMENDATIONS),
        "distance_thresholds": thresholds, "version": C.MODEL_VERSION,
    }
    metadata = {
        "model_name": C.MODEL_NAME, "model_version": C.MODEL_VERSION,
        "algorithm": "KMeans (scikit-learn)",
        "hyperparameters": {"n_clusters": k, "n_init": C.N_INIT, "random_state": C.RANDOM_STATE},
        "n_clusters": k,
        "feature_names": {"input_features": C.INPUT_FEATURES,
                          "model_features": C.MODEL_FEATURES,
                          "derivation": {"rasio_stok_minimum": "jumlah_stok / batas_minimum",
                                         "selisih_stok": "jumlah_stok - batas_minimum"},
                          "scaling": "StandardScaler (fit on training data)"},
        "excluded_columns": {
            "product_id, nama_produk": "identity",
            "status_stok": "rule-based label derived from stock vs minimum (leakage); used only for external validation",
            "harga_beli_satuan_aktual, harga_jual, margin_rp, margin_persen, nilai_persediaan": "price/value attributes, not stock-out indicators",
            "kategori, satuan, pemasok_referensi": "categorical descriptors, not stock-out indicators",
            "sumber_data_*, catatan_validasi": "provenance/notes"},
        "training_dataset": {"source_file": "data/dataset.csv", **clean_report,
                             "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds")},
        "model_selection": {"k_range": list(C.K_RANGE), "elbow_k": k_elbow,
                            "best_silhouette_k": k_sil, "selected_k": k, "scan": scan},
        "evaluation_metrics": metrics,
        "cluster_interpretation": {
            "mapping_rule": "Clusters sorted by centroid rasio_stok_minimum: lowest=Kritis, middle=Waspada, highest=Aman",
            "cluster_mapping": {str(c): r for c, r in mapping.items()},
            "centroids_original_units": {str(i): {kk: round(v, 4) for kk, v in row.items()}
                                         for i, row in centroids.iterrows()},
            "profile": profile.to_dict(orient="records"),
            "crosstab_vs_status_stok": crosstab.to_dict()},
        "limitations": [
            "Dataset has no sales/demand history; risk reflects stock position vs minimum only, not days-until-stockout.",
            "Stock quantities are synthetic (sumber_data_persediaan = sintetis_terstruktur); clusters mirror that generation pattern and should be re-validated on real stock data.",
            "'Waspada' is relative: these products are above the minimum (status 'Normal' in the rule) but hold the smallest buffer (~2x minimum).",
            "Small training set (126 physical products).",
            "Non-physical products (pulsa/token) are excluded and return 'Tidak Berlaku'."],
        "environment": {"scikit_learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__},
    }
    if save:
        save_artifact(artifact, metadata)
    if verbose:
        print(f"Cleaning: {clean_report}")
        print(f"Elbow k={k_elbow}, best silhouette k={k_sil}, selected k={k}")
        print("Metrics:", metrics)
        print("Mapping:", mapping)
        print(profile.drop(columns="recommendation").to_string(index=False))
        print(crosstab)
    return {"artifact": artifact, "metadata": metadata, "df": df, "X": X,
            "labels": labels, "scan": scan, "profile": profile, "centroids": centroids}
