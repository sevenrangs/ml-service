"""Feature engineering shared by training and inference.

Kept as a module-level function so the pickled pipeline can resolve it on load.
"""
import numpy as np
import pandas as pd

from .config import INPUT_FEATURES, MODEL_FEATURES


def compute_stock_features(X):
    """[jumlah_stok, batas_minimum] -> [rasio_stok_minimum, selisih_stok]."""
    if isinstance(X, pd.DataFrame):
        X = X[INPUT_FEATURES].to_numpy(dtype=float)
    X = np.asarray(X, dtype=float)
    stok, minimum = X[:, 0], X[:, 1]
    rasio = stok / minimum
    selisih = stok - minimum
    return np.column_stack([rasio, selisih])


def feature_names_out(transformer, input_features):
    return np.array(MODEL_FEATURES, dtype=object)
