"""
Utility functions for DJ track classifier.
Handles data loading, preprocessing, and metrics computation.
"""

import ast
import json
from collections import Counter
from typing import List, Optional, Tuple, Dict

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


EMBEDDING_CANDIDATE_COLUMNS = [
    "embedding_vector",
    "openl3_embedding",
    "embedding",
    "openl3",
    "audio_embedding",
]


def read_dataset(path: str) -> pd.DataFrame:
    """Read CSV or Parquet dataset."""
    path_lower = path.lower()
    if path_lower.endswith(".parquet") or path_lower.endswith(".pq"):
        return pd.read_parquet(path)
    if path_lower.endswith(".csv") or path_lower.endswith(".tsv"):
        sep = "," if path_lower.endswith(".csv") else "\t"
        return pd.read_csv(path, sep=sep)
    try:
        return pd.read_csv(path)
    except Exception as exc:
        raise ValueError(
            f"Unsupported dataset format: {path}. Expected CSV or Parquet"
        ) from exc


def detect_embedding_column(df: pd.DataFrame) -> Optional[str]:
    """Find the embedding column in the dataframe."""
    for col in EMBEDDING_CANDIDATE_COLUMNS:
        if col in df.columns:
            return col
    return None


def _parse_embedding_value(value) -> Optional[List[float]]:
    """Parse embedding value from various formats."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, (list, tuple, np.ndarray)):
        try:
            return [float(x) for x in value]
        except Exception:
            return None
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        # Try JSON
        try:
            parsed = json.loads(text)
            if isinstance(parsed, (list, tuple)):
                return [float(x) for x in parsed]
        except Exception:
            pass
        # Try Python literal
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, (list, tuple)):
                return [float(x) for x in parsed]
        except Exception:
            pass
        # Fallback: split
        tokens = [t for part in text.split(",") for t in part.split()] if "," in text else text.split()
        try:
            return [float(t) for t in tokens]
        except Exception:
            return None
    return None


def extract_embeddings(
    df: pd.DataFrame, embedding_col: Optional[str]
) -> Tuple[pd.DataFrame, Optional[np.ndarray], Optional[int], dict]:
    """Extract and normalize embeddings from dataframe."""
    if embedding_col is None:
        return df.copy(), None, None, {"found": False}

    parsed: List[Optional[List[float]]] = []
    for v in df[embedding_col].tolist():
        parsed.append(_parse_embedding_value(v))

    lengths = [len(p) for p in parsed if p is not None]
    if not lengths:
        return df.copy(), None, None, {"found": True, "parsed": 0}

    # Use most common length
    length_counts = Counter(lengths)
    target_dim, _ = max(length_counts.items(), key=lambda kv: kv[1])

    fixed: List[List[float]] = []
    num_none = 0
    num_truncated = 0
    num_padded = 0
    for p in parsed:
        if p is None:
            fixed.append([0.0] * target_dim)
            num_none += 1
        else:
            if len(p) > target_dim:
                fixed.append(p[:target_dim])
                num_truncated += 1
            elif len(p) < target_dim:
                fixed.append(p + [0.0] * (target_dim - len(p)))
                num_padded += 1
            else:
                fixed.append(p)

    embeddings = np.asarray(fixed, dtype=float)
    stats = {
        "found": True,
        "parsed": len(parsed),
        "target_dim": target_dim,
        "none": num_none,
        "truncated": num_truncated,
        "padded": num_padded,
    }
    return df.copy(), embeddings, target_dim, stats


def attach_embedding_columns(
    df: pd.DataFrame, embeddings: Optional[np.ndarray]
) -> Tuple[pd.DataFrame, List[str]]:
    """Attach embedding columns to dataframe."""
    if embeddings is None:
        return df.copy(), []
    emb_dim = embeddings.shape[1]
    emb_cols = [f"emb_{i}" for i in range(emb_dim)]
    emb_df = pd.DataFrame(embeddings, columns=emb_cols, index=df.index)
    df_out = pd.concat([df, emb_df], axis=1)
    return df_out, emb_cols


def split_labeled_unlabeled(df: pd.DataFrame, label_col: str = "set_tag") -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split dataframe into labeled and unlabeled rows."""
    def _has_label(x) -> bool:
        if pd.isna(x):
            return False
        if isinstance(x, str):
            return x.strip() != ""
        return True

    mask = df[label_col].apply(_has_label) if label_col in df.columns else pd.Series(False, index=df.index)
    labeled = df[mask].copy()
    unlabeled = df[~mask].copy()
    return labeled, unlabeled


def infer_feature_columns(
    df: pd.DataFrame,
    embedding_cols: List[str],
) -> Tuple[List[str], List[str], List[str]]:
    """Infer which columns to use as features."""
    numeric_candidates = ["tempo", "duration_sec", "energy_score"]
    categorical_candidates = ["energy_tag", "genre"]

    numeric_cols = [c for c in numeric_candidates if c in df.columns]
    categorical_cols = [c for c in categorical_candidates if c in df.columns]
    embedding_cols = embedding_cols or []

    return numeric_cols, categorical_cols, embedding_cols


def build_preprocessor(
    numeric_cols: List[str],
    categorical_cols: List[str],
    embedding_cols: List[str],
) -> Tuple[ColumnTransformer, list]:
    """Build sklearn preprocessor pipeline."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    embedding_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
            ("scaler", StandardScaler()),
        ]
    )

    transformers = []
    if numeric_cols:
        transformers.append(("num", numeric_pipeline, numeric_cols))
    if categorical_cols:
        transformers.append(("cat", categorical_pipeline, categorical_cols))
    if embedding_cols:
        transformers.append(("emb", embedding_pipeline, embedding_cols))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.0,
        n_jobs=None,
    )

    used_columns = numeric_cols + categorical_cols + embedding_cols
    return preprocessor, used_columns


def compute_metrics(y_true, y_pred, y_prob, label_names: List[str]) -> Dict:
    """Compute classification metrics."""
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")

    report = classification_report(
        y_true,
        y_pred,
        target_names=label_names,
        output_dict=True,
        zero_division=0,
    )

    cm = confusion_matrix(y_true, y_pred)

    per_class = {}
    for idx, name in enumerate(label_names):
        c_metrics = report.get(name, {})
        per_class[name] = {
            "precision": float(c_metrics.get("precision", 0.0)),
            "recall": float(c_metrics.get("recall", 0.0)),
            "f1": float(c_metrics.get("f1-score", 0.0)),
        }

    metrics = {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }

    return metrics

