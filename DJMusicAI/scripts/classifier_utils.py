import os
import json
import math
import pickle
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict, Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.linear_model import LogisticRegression
from joblib import dump, load

# NOTE: This utility module intentionally avoids recomputing embeddings.
# It assumes embedding vectors are stored externally and referenced by path.


REQUIRED_COLUMNS = [
    "track_id",
    "title",
    "artist",
    "embedding_path",
    "set_tag",
]

OPTIONAL_COLUMNS = [
    "set_tag_trust",
    "vibe_cluster",
    "bpm",
    "energy",
    "energy_tag",
]


@dataclass
class DatasetSplit:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    label_encoder: Dict[str, int]
    label_decoder: Dict[int, str]


def load_embeddings_from_paths(paths: List[str]) -> np.ndarray:
    """Load precomputed embeddings from .npy or .pkl files. No recomputation."""
    vectors: List[np.ndarray] = []
    for p in paths:
        if p is None or (isinstance(p, float) and math.isnan(p)):
            vectors.append(None)
            continue
        if not os.path.isabs(p):
            p = os.path.join(os.getcwd(), p)
        if not os.path.exists(p):
            vectors.append(None)
            continue
        if p.endswith(".npy"):
            vec = np.load(p)
        elif p.endswith(".pkl"):
            with open(p, "rb") as f:
                vec = pickle.load(f)
        else:
            vectors.append(None)
            continue
        vec = np.asarray(vec)
        if vec.ndim > 1:
            vec = vec.squeeze()
        vectors.append(vec)
    # Filter rows without embeddings safely later; return as object to keep alignment
    max_dim = max((v.shape[0] for v in vectors if v is not None), default=0)
    out = np.zeros((len(vectors), max_dim), dtype=np.float32)
    mask = np.zeros((len(vectors),), dtype=bool)
    for i, v in enumerate(vectors):
        if v is None:
            continue
        length = min(max_dim, v.shape[0])
        out[i, :length] = v[:length]
        mask[i] = True
    return out, mask


def load_labeled_dataframe(csv_path: str, min_trust: float = 0.0) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {csv_path}: {missing}")
    if "set_tag_trust" in df.columns:
        df = df[df["set_tag_trust"].fillna(1.0) >= float(min_trust)]
    df = df[df["set_tag"].notna() & (df["set_tag"].astype(str).str.len() > 0)]
    df = df[df["embedding_path"].notna() & (df["embedding_path"].astype(str).str.len() > 0)]
    df = df.drop_duplicates(subset=["track_id"]).reset_index(drop=True)
    return df


def build_feature_matrix(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    X, have = load_embeddings_from_paths(df["embedding_path"].astype(str).tolist())
    keep = have
    X = X[keep]
    y = df.loc[keep, "set_tag"].astype(str).values
    return X, y


def encode_labels(y: np.ndarray) -> Tuple[np.ndarray, Dict[str, int], Dict[int, str]]:
    classes = sorted(pd.unique(y))
    label_encoder = {c: i for i, c in enumerate(classes)}
    label_decoder = {i: c for c, i in label_encoder.items()}
    y_idx = np.array([label_encoder[v] for v in y], dtype=int)
    return y_idx, label_encoder, label_decoder


def create_classifier_pipeline(random_state: int = 42) -> Pipeline:
    model = LogisticRegression(max_iter=2000, n_jobs=None, random_state=random_state, multi_class="auto")
    pipe = Pipeline([
        ("scaler", StandardScaler(with_mean=True)),
        ("clf", model),
    ])
    return pipe


def train_test_prepare(csv_path: str, test_size: float, random_state: int, min_trust: float) -> DatasetSplit:
    df = load_labeled_dataframe(csv_path, min_trust=min_trust)
    X, y = build_feature_matrix(df)
    y_idx, enc, dec = encode_labels(y)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_idx, test_size=test_size, random_state=random_state, stratify=y_idx if len(np.unique(y_idx))>1 else None
    )
    return DatasetSplit(X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test, label_encoder=enc, label_decoder=dec)


def evaluate_classifier(y_true: np.ndarray, y_pred: np.ndarray, label_decoder: Dict[int, str]) -> Dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average="macro")
    report = classification_report(y_true, y_pred, output_dict=True)
    classes_ordered = [label_decoder[i] for i in range(len(label_decoder))]
    return {
        "confusion_matrix": cm.tolist(),
        "f1_macro": float(f1_macro),
        "classification_report": report,
        "classes": classes_ordered,
    }


def save_model_bundle(output_dir: str, pipeline: Pipeline, meta: Dict[str, Any]) -> str:
    os.makedirs(output_dir, exist_ok=True)
    dump(pipeline, os.path.join(output_dir, "model.joblib"))
    with open(os.path.join(output_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return output_dir


def load_model_bundle(model_dir: str) -> Tuple[Pipeline, Dict[str, Any]]:
    pipe = load(os.path.join(model_dir, "model.joblib"))
    with open(os.path.join(model_dir, "meta.json"), "r") as f:
        meta = json.load(f)
    return pipe, meta


def predict_for_dataframe(pipe: Pipeline, df: pd.DataFrame) -> pd.DataFrame:
    X, have = load_embeddings_from_paths(df["embedding_path"].astype(str).tolist())
    X = X[have]
    preds = pipe.predict(X)
    proba = pipe.predict_proba(X) if hasattr(pipe, "predict_proba") else None
    out = df.loc[have].copy()
    out["pred_set_tag_idx"] = preds
    if proba is not None:
        out["pred_confidence"] = proba.max(axis=1)
    return out
