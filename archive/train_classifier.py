#!/usr/bin/env python3
"""
Train a classifier to predict set_tag categories for DJ tracks.
Uses existing embeddings and features from track analysis.
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from rich.console import Console
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

# Add parent directory to path to import classifier_utils
sys.path.insert(0, str(Path(__file__).parent))
from classifier_utils import (
    attach_embedding_columns,
    build_preprocessor,
    compute_metrics,
    detect_embedding_column,
    extract_embeddings,
    infer_feature_columns,
    read_dataset,
    split_labeled_unlabeled,
)

console = Console()


def train_classifier(
    data_path: str,
    output_dir: str = "models",
    test_size: float = 0.2,
    random_state: int = 42,
    min_trust: float = 0.9,
    label_column: str = "set_tag_3cat",
):
    """Train and validate the set_tag classifier."""
    
    console.print(f"[bold]Loading dataset from:[/bold] {data_path}")
    df = read_dataset(data_path)
    console.print(f"Loaded {len(df)} tracks")

    # Extract embeddings
    emb_col = detect_embedding_column(df)
    if emb_col:
        console.print(f"Found embedding column: {emb_col}")
    else:
        console.print("[yellow]No embedding column found, using only metadata features[/yellow]")
    
    df0, embeddings, emb_dim, emb_stats = extract_embeddings(df, emb_col)
    df1, emb_cols = attach_embedding_columns(df0, embeddings)

    # Drop raw embedding column
    if emb_col and emb_col in df1.columns:
        df1 = df1.drop(columns=[emb_col])

    # Get labeled tracks only - using the new 3-category column
    labeled_df, unlabeled_df = split_labeled_unlabeled(df1, label_col=label_column)
    
    if labeled_df.empty:
        console.print(f"[bold red]Error: No labeled tracks found with {label_column}![/bold red]")
        return None
    
    console.print(f"\n[green]Found {len(labeled_df)} labeled tracks[/green]")
    console.print(f"[yellow]Found {len(unlabeled_df)} unlabeled tracks[/yellow]")
    
    # Show distribution of labels
    console.print(f"\n[bold]{label_column} distribution:[/bold]")
    label_counts = labeled_df[label_column].value_counts()
    for label, count in label_counts.items():
        console.print(f"  {label}: {count}")

    # Infer features
    numeric_cols, categorical_cols, embedding_cols = infer_feature_columns(labeled_df, emb_cols)
    
    console.print(f"\n[bold]Using features:[/bold]")
    console.print(f"  Numeric: {numeric_cols}")
    console.print(f"  Categorical: {categorical_cols}")
    console.print(f"  Embeddings: {len(embedding_cols)} dimensions")

    # Prepare X, y
    feature_cols = numeric_cols + categorical_cols + embedding_cols
    X = labeled_df[feature_cols].copy()
    y_raw = labeled_df[label_column].astype(str).fillna("")

    # Encode labels
    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    # Build preprocessor and model
    preprocessor, used_columns = build_preprocessor(numeric_cols, categorical_cols, embedding_cols)

    clf = LogisticRegression(
        max_iter=500,
        solver="lbfgs",
        multi_class="multinomial",
        verbose=0,
    )

    pipeline = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("clf", clf),
    ])

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    console.print(f"\n[bold]Training on {X_train.shape[0]} samples; validating on {X_test.shape[0]} samples[/bold]")

    # Train
    pipeline.fit(X_train, y_train)

    # Predict
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)

    # Compute metrics
    label_names = list(le.classes_)
    metrics = compute_metrics(y_true=y_test, y_pred=y_pred, y_prob=y_prob, label_names=label_names)

    # Display results
    acc = metrics["accuracy"]
    console.print(f"\n[bold green]Accuracy: {acc:.4f}[/bold green]  |  [bold green]Macro F1: {metrics['macro_f1']:.4f}[/bold green]")
    console.print("\n[bold]Per-class metrics:[/bold]")
    for name, vals in metrics["per_class"].items():
        console.print(f"  {name:15s}  Precision={vals['precision']:.3f}  Recall={vals['recall']:.3f}  F1={vals['f1']:.3f}")

    # Trust threshold check
    if acc >= float(min_trust):
        console.print(f"\n[bold green]✓ Meets trust threshold (>= {min_trust:.2f})[/bold green]")
        console.print("[green]This model accurately replicates your categorization system![/green]")
    else:
        console.print(f"\n[bold yellow]⚠ Below trust threshold (< {min_trust:.2f})[/bold yellow]")
        console.print("[yellow]Consider reviewing your labels for consistency or adjusting features.[/yellow]")

    # Save artifacts
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_dir = os.path.join(output_dir, f"set_tag_classifier-{ts}")
    os.makedirs(model_dir, exist_ok=True)

    joblib.dump(pipeline, os.path.join(model_dir, "pipeline.joblib"))
    joblib.dump(le, os.path.join(model_dir, "label_encoder.joblib"))

    meta = {
        "data_path": data_path,
        "used_columns": used_columns,
        "label_names": label_names,
        "label_column": label_column,
        "embedding_dim": int(emb_dim) if emb_dim is not None else None,
        "embedding_stats": emb_stats,
        "test_size": test_size,
        "random_state": random_state,
        "min_trust": min_trust,
    }

    with open(os.path.join(model_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(model_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    console.print(f"\n[bold]✓ Saved model to:[/bold] {model_dir}")
    
    return model_dir


def main():
    parser = argparse.ArgumentParser(
        description="Train DJ track set_tag classifier"
    )
    parser.add_argument(
        "--data",
        default="data/track_analysis_3cat.csv",
        help="Path to track analysis CSV (default: data/track_analysis_3cat.csv)"
    )
    parser.add_argument(
        "--output-dir",
        default="models",
        help="Directory to save model (default: models/)"
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Test split fraction (default: 0.2)"
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed (default: 42)"
    )
    parser.add_argument(
        "--min-trust",
        type=float,
        default=0.9,
        help="Minimum accuracy threshold to trust the model (default: 0.9)"
    )
    parser.add_argument(
        "--label-column",
        default="set_tag_3cat",
        help="Name of the label column (default: set_tag_3cat)"
    )

    args = parser.parse_args()

    train_classifier(
        data_path=args.data,
        output_dir=args.output_dir,
        test_size=args.test_size,
        random_state=args.random_state,
        min_trust=args.min_trust,
        label_column=args.label_column,
    )


if __name__ == "__main__":
    main()
