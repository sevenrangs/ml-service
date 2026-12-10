"""Inference utilities. Uses ONLY .transform() / .predict() on fitted components."""
from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import pandas as pd

from .config import MODEL_PATH, PHYSICAL_VALUE
from .serialization import load_artifact


class InputValidationError(ValueError):
    """Raised when the product payload is incomplete or invalid."""


class StockClusteringPredictor:
    """Loads the artifact once and serves predictions."""

    def __init__(self, model_path=MODEL_PATH):
        a = load_artifact(model_path)
        self.preprocessor = a["preprocessor"]
        self.model = a["model"]
        self.feature_names: list[str] = a["feature_names"]
        self.model_features: list[str] = a["model_features"]
        self.cluster_mapping: dict[int, str] = {int(k): v for k, v in a["cluster_mapping"].items()}
        self.recommendations: dict[str, str] = a["recommendations"]
        self.distance_thresholds: dict[int, float] = {
            int(k): v for k, v in a.get("distance_thresholds", {}).items()}
        self.version: str = a["version"]

    # ---------- validation ----------
    def _validate(self, record: dict[str, Any]) -> list[float]:
        missing = [f for f in self.feature_names if record.get(f) is None]
        if missing:
            raise InputValidationError(f"Fitur wajib tidak lengkap: {missing}")
        values = []
        for f in self.feature_names:  # enforce training order
            try:
                v = float(record[f])
            except (TypeError, ValueError):
                raise InputValidationError(f"'{f}' harus berupa angka") from None
            if not np.isfinite(v):
                raise InputValidationError(f"'{f}' harus bernilai hingga")
            values.append(v)
        stok, minimum = values
        if stok < 0:
            raise InputValidationError("'jumlah_stok' tidak boleh negatif")
        if minimum <= 0:
            raise InputValidationError("'batas_minimum' harus lebih dari 0")
        return values

    # ---------- prediction ----------
    def predict_many(self, records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
        records = list(records)
        results: list[dict[str, Any] | None] = [None] * len(records)
        rows, idx = [], []
        for i, r in enumerate(records):
            mgmt = r.get("jenis_pengelolaan", PHYSICAL_VALUE)
            if mgmt != PHYSICAL_VALUE:
                results[i] = {
                    "product_id": r.get("product_id"), "cluster_id": None,
                    "risk_category": "Tidak Berlaku",
                    "recommendation": "Produk non-fisik (mis. pulsa/token) tidak memiliki stok fisik; tidak diklasterkan.",
                    "model_version": self.version}
                continue
            rows.append(self._validate(r)); idx.append(i)

        if rows:
            X_raw = pd.DataFrame(rows, columns=self.feature_names)
            X = self.preprocessor.transform(X_raw)        # no fit here
            labels = self.model.predict(X)                 # no fit here
            dists = self.model.transform(X)[np.arange(len(X)), labels]
            engineered = self.preprocessor.named_steps["feature_engineering"].transform(X_raw)
            for j, i in enumerate(idx):
                cid = int(labels[j]); risk = self.cluster_mapping[cid]
                thr = self.distance_thresholds.get(cid)
                results[i] = {
                    "product_id": records[i].get("product_id"),
                    "cluster_id": cid,
                    "risk_category": risk,
                    "recommendation": self.recommendations[risk],
                    "features": {n: round(float(v), 4) for n, v in zip(self.model_features, engineered[j])},
                    "distance_to_centroid": round(float(dists[j]), 4),
                    "outside_training_range": bool(thr is not None and dists[j] > thr),
                    "model_version": self.version}
        return results  # type: ignore[return-value]

    def predict_one(self, record: dict[str, Any]) -> dict[str, Any]:
        return self.predict_many([record])[0]


_default_predictor: StockClusteringPredictor | None = None


def get_predictor(model_path=MODEL_PATH) -> StockClusteringPredictor:
    """Process-wide singleton so the .pkl is loaded only once."""
    global _default_predictor
    if _default_predictor is None:
        _default_predictor = StockClusteringPredictor(model_path)
    return _default_predictor


def predict_clustering(input_data):
    """Predict cluster and stock risk category for new product data.

    input_data: dict (one product) or list of dicts. Each needs
    'jumlah_stok' and 'batas_minimum'; optional 'product_id', 'jenis_pengelolaan'.
    """
    p = get_predictor()
    if isinstance(input_data, dict):
        return p.predict_one(input_data)
    return p.predict_many(input_data)
