"""Data loading, cleaning and the fitted preprocessing pipeline."""
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .config import (DATA_PATH, ID_COLUMN, INPUT_FEATURES, MANAGEMENT_COLUMN,
                     PHYSICAL_VALUE)
from .features import compute_stock_features, feature_names_out


def load_dataset(path=DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Keep physical products with valid stock data. Returns (clean_df, report)."""
    report = {"rows_raw": int(len(df)),
              "duplicate_rows": int(df.duplicated().sum()),
              "duplicate_ids": int(df[ID_COLUMN].duplicated().sum())}
    df = df.drop_duplicates(subset=ID_COLUMN)
    non_physical = df[MANAGEMENT_COLUMN] != PHYSICAL_VALUE
    report["excluded_non_physical"] = int(non_physical.sum())
    df = df[~non_physical]
    missing = df[INPUT_FEATURES].isna().any(axis=1)
    invalid = (df["batas_minimum"] <= 0) | (df["jumlah_stok"] < 0)
    report["excluded_missing_stock"] = int(missing.sum())
    report["excluded_invalid_stock"] = int((invalid & ~missing).sum())
    df = df[~missing & ~invalid].reset_index(drop=True)
    report["rows_used"] = int(len(df))
    return df, report


def build_preprocessor() -> Pipeline:
    return Pipeline([
        ("feature_engineering", FunctionTransformer(
            compute_stock_features, feature_names_out=feature_names_out)),
        ("scaler", StandardScaler()),
    ])
