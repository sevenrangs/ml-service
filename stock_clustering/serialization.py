"""Save / load the model artifact and metadata."""
import json

import joblib

from .config import METADATA_PATH, MODEL_PATH

REQUIRED_KEYS = {"preprocessor", "model", "feature_names", "model_features",
                 "cluster_mapping", "recommendations", "version"}


def save_artifact(artifact: dict, metadata: dict,
                  model_path=MODEL_PATH, metadata_path=METADATA_PATH):
    missing = REQUIRED_KEYS - artifact.keys()
    if missing:
        raise ValueError(f"Artifact missing keys: {missing}")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_path, compress=3)
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)


def load_artifact(model_path=MODEL_PATH) -> dict:
    artifact = joblib.load(model_path)
    missing = REQUIRED_KEYS - artifact.keys()
    if missing:
        raise ValueError(f"Artifact at {model_path} missing keys: {missing}")
    return artifact
