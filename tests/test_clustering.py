"""Run from ml-service/:  python -m pytest tests -q"""
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from stock_clustering.config import DATA_PATH, MODEL_PATH, REFERENCE_LABEL_COLUMN  # noqa: E402
from stock_clustering.inference import InputValidationError, StockClusteringPredictor  # noqa: E402
from stock_clustering.preprocessing import clean_dataset, load_dataset  # noqa: E402
from stock_clustering.serialization import load_artifact  # noqa: E402


@pytest.fixture(scope="module")
def predictor():
    return StockClusteringPredictor(MODEL_PATH)


@pytest.fixture(scope="module")
def train_df():
    return clean_dataset(load_dataset(DATA_PATH))[0]


def test_artifact_structure():
    a = load_artifact()
    assert a["feature_names"] == ["jumlah_stok", "batas_minimum"]
    assert sorted(a["cluster_mapping"].values()) == ["Aman", "Kritis", "Waspada"]
    assert a["model"].n_clusters == 3


def test_no_leakage_features():
    a = load_artifact()
    used = set(a["feature_names"]) | set(a["model_features"])
    assert not used & {REFERENCE_LABEL_COLUMN, "product_id", "nama_produk"}


def test_reload_consistency(predictor, train_df):
    records = train_df[["product_id", "jumlah_stok", "batas_minimum"]].to_dict("records")
    first = predictor.predict_many(records)
    second = StockClusteringPredictor(MODEL_PATH).predict_many(records)
    assert [r["cluster_id"] for r in first] == [r["cluster_id"] for r in second]


def test_inference_matches_training_labels(predictor, train_df):
    a = load_artifact()
    preds = predictor.predict_many(train_df[["jumlah_stok", "batas_minimum"]].to_dict("records"))
    assert np.array_equal([p["cluster_id"] for p in preds], a["model"].labels_)


def test_inference_does_not_refit(predictor):
    scaler = predictor.preprocessor.named_steps["scaler"]
    mean, scale = scaler.mean_.copy(), scaler.scale_.copy()
    centers = predictor.model.cluster_centers_.copy()
    predictor.predict_many([{"jumlah_stok": 999, "batas_minimum": 1}] * 50)
    assert np.array_equal(mean, scaler.mean_) and np.array_equal(scale, scaler.scale_)
    assert np.array_equal(centers, predictor.model.cluster_centers_)


def test_engineered_features_match_dataset(train_df):
    from stock_clustering.features import compute_stock_features
    f = compute_stock_features(train_df[["jumlah_stok", "batas_minimum"]])
    assert np.allclose(f[:, 0], train_df["rasio_stok_minimum"], atol=0.006)
    assert np.allclose(f[:, 1], train_df["selisih_stok"])


def test_kritis_equals_below_minimum(predictor, train_df):
    preds = predictor.predict_many(train_df[["jumlah_stok", "batas_minimum"]].to_dict("records"))
    kritis = np.array([p["risk_category"] == "Kritis" for p in preds])
    below = (train_df[REFERENCE_LABEL_COLUMN].isin(["Habis", "Menipis"])).to_numpy()
    assert np.array_equal(kritis, below)


@pytest.mark.parametrize("rec,risk", [
    ({"jumlah_stok": 0, "batas_minimum": 10}, "Kritis"),
    ({"jumlah_stok": 20, "batas_minimum": 10}, "Waspada"),
    ({"jumlah_stok": 40, "batas_minimum": 10}, "Aman"),
])
def test_new_products(predictor, rec, risk):
    assert predictor.predict_one(rec)["risk_category"] == risk


def test_feature_order_independent(predictor):
    a = predictor.predict_one({"batas_minimum": 8, "jumlah_stok": 3})
    b = predictor.predict_one({"jumlah_stok": 3, "batas_minimum": 8})
    assert a["cluster_id"] == b["cluster_id"]


@pytest.mark.parametrize("bad", [
    {"jumlah_stok": 5}, {"jumlah_stok": -1, "batas_minimum": 5},
    {"jumlah_stok": 5, "batas_minimum": 0}, {"jumlah_stok": "abc", "batas_minimum": 5},
])
def test_validation_errors(predictor, bad):
    with pytest.raises(InputValidationError):
        predictor.predict_one(bad)


def test_non_physical(predictor):
    r = predictor.predict_one({"product_id": "PRD-127", "jenis_pengelolaan": "non_fisik"})
    assert r["cluster_id"] is None and r["risk_category"] == "Tidak Berlaku"


def test_out_of_range_flag(predictor):
    assert predictor.predict_one({"jumlah_stok": 500, "batas_minimum": 5})["outside_training_range"]


# ---------------- FastAPI ----------------
@pytest.fixture(scope="module")
def client():
    from app.main import app
    with TestClient(app) as c:
        yield c


def test_api_single(client):
    r = client.post("/predict/clustering", json={"product_id": 101, "jumlah_stok": 2, "batas_minimum": 10})
    assert r.status_code == 200
    body = r.json()
    assert body["success"] and body["data"]["risk_category"] == "Kritis" and body["data"]["product_id"] == 101


def test_api_batch(client):
    r = client.post("/predict/clustering/batch", json={"products": [
        {"product_id": "A", "jumlah_stok": 0, "batas_minimum": 10},
        {"product_id": "B", "jumlah_stok": 40, "batas_minimum": 10},
        {"product_id": "C", "jenis_pengelolaan": "non_fisik"}]})
    assert r.status_code == 200
    assert r.json()["summary"] == {"Kritis": 1, "Aman": 1, "Tidak Berlaku": 1}


def test_api_validation(client):
    r1 = client.post("/predict/clustering", json={"jumlah_stok": 5})
    assert r1.status_code == 422
    assert r1.json()["success"] is False and "error" in r1.json()

    r2 = client.post("/predict/clustering", json={"jumlah_stok": 5, "batas_minimum": 0})
    assert r2.status_code == 422
    assert r2.json()["success"] is False and "error" in r2.json()

    r3 = client.post("/predict/clustering/batch", json={"products": []})
    assert r3.status_code == 422
    assert r3.json()["success"] is False and "error" in r3.json()


def test_model_loaded_once(client):
    p1 = client.app.state.predictor
    r = client.post("/predict/clustering", json={"jumlah_stok": 5, "batas_minimum": 5})
    assert "x-process-time-ms" in r.headers
    assert client.app.state.predictor is p1
    assert client.get("/health").json()["status"] == "ok"


def test_api_key_authentication(monkeypatch):
    from app.main import create_app

    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("ML_API_KEY", "test-secret-key-123")
    monkeypatch.delenv("ENABLE_DOCS", raising=False)

    with TestClient(create_app()) as c:
        assert c.get("/health").status_code == 200
        assert c.get("/docs").status_code == 404

        r_missing = c.post("/predict/clustering", json={"jumlah_stok": 2, "batas_minimum": 10})
        assert r_missing.status_code == 401
        assert r_missing.json() == {"success": False, "error": "Invalid or missing API key"}

        r_wrong = c.post(
            "/predict/clustering",
            headers={"X-API-Key": "wrong-key"},
            json={"jumlah_stok": 2, "batas_minimum": 10},
        )
        assert r_wrong.status_code == 401

        r_ok = c.post(
            "/predict/clustering",
            headers={"X-API-Key": "test-secret-key-123"},
            json={"product_id": "PRD-1", "jumlah_stok": 2, "batas_minimum": 10},
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["success"] is True

        r_batch = c.post(
            "/predict/clustering/batch",
            headers={"X-API-Key": "test-secret-key-123"},
            json={"products": [{"product_id": "PRD-1", "jumlah_stok": 2, "batas_minimum": 10}]},
        )
        assert r_batch.status_code == 200


def test_production_requires_api_key(monkeypatch):
    from app.main import create_app

    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.delenv("ML_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="ML_API_KEY"):
        with TestClient(create_app()):
            pass


def test_enable_docs_override_in_production(monkeypatch):
    from app.main import create_app

    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("ML_API_KEY", "test-secret-key-123")
    monkeypatch.setenv("ENABLE_DOCS", "true")

    with TestClient(create_app()) as c:
        assert c.get("/docs").status_code == 200
