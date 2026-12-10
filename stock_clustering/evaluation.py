"""Model selection and clustering quality metrics."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)

from .config import N_INIT, RANDOM_STATE


def scan_k(X, k_range):
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=N_INIT, random_state=RANDOM_STATE).fit(X)
        rows.append({"k": k, "inertia": float(km.inertia_),
                     "silhouette": float(silhouette_score(X, km.labels_)),
                     "davies_bouldin": float(davies_bouldin_score(X, km.labels_)),
                     "calinski_harabasz": float(calinski_harabasz_score(X, km.labels_))})
    return rows


def elbow_k(scan):
    """Elbow = k with the largest discrete curvature (second difference) of inertia.

    curvature(k) = (I[k-1] - I[k]) - (I[k] - I[k+1]): the drop in improvement
    after adding cluster k. Defined for interior k of the scanned range.
    """
    k = [r["k"] for r in scan]
    y = [r["inertia"] for r in scan]
    curv = {k[i]: (y[i - 1] - y[i]) - (y[i] - y[i + 1]) for i in range(1, len(k) - 1)}
    return int(max(curv, key=curv.get))


def clustering_metrics(X, labels):
    return {"silhouette": round(float(silhouette_score(X, labels)), 4),
            "davies_bouldin": round(float(davies_bouldin_score(X, labels)), 4),
            "calinski_harabasz": round(float(calinski_harabasz_score(X, labels)), 2)}


def seed_stability(X, k, reference_labels, seeds=range(10)):
    """Mean ARI between the final model and models trained with other seeds."""
    aris = [adjusted_rand_score(reference_labels,
                                KMeans(k, n_init=N_INIT, random_state=s).fit_predict(X))
            for s in seeds]
    return round(float(np.mean(aris)), 4)


def bootstrap_stability(X, k, n_boot=30):
    """Mean ARI of cluster assignments when the model is refit on bootstrap samples."""
    rng = np.random.default_rng(RANDOM_STATE)
    base = KMeans(k, n_init=N_INIT, random_state=RANDOM_STATE).fit(X)
    aris = []
    for _ in range(n_boot):
        idx = rng.choice(len(X), len(X), replace=True)
        km = KMeans(k, n_init=N_INIT, random_state=RANDOM_STATE).fit(X[idx])
        aris.append(adjusted_rand_score(base.predict(X), km.predict(X)))
    return round(float(np.mean(aris)), 4)
