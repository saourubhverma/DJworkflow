#!/usr/bin/env python3
"""
Predict set_tag categories for uncategorized DJ tracks using trained classifier.
"""

import argparse
import os
import sys
from pathlib import Path

import joblib
import numpy as np
from rich.console import Console

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))
from classifier_utils import (
    attach_embedding_columns,
    detect_embedding_column,
    extract_embeddings,
    infer_feature_columns,
    read_dataset,
    split_labeled_unlabeled,
)

console = Console()


def predict_tags(
    data_path: str,
    model_dir: str,
    output_csv: str,
    only_uncategorized: bool = False,
):
    """Predict set_tag for tracks using trained classifier."""
    
    console.print(f"[bold]Loading dataset from:[/bold] {data_path}")
    df = read_dataset(data_path)
    console.print(f"Loaded {len(df)} tracks")

    # Load model
    pipeline_path = os.path.join(model_dir, "pipeline.joblib")
    le_path = os.path.join(model_dir, "label_encoder.joblib")

    if not os.path.exists(pipeline_path) or not os.path.exists(le_path):
        console.print(f"[bold red]Error: Missing model files in {model_dir}[/bold red]")
        console.print("Expected: pipeline.joblib and label_encoder.joblib")
        return None

    console.print(f"[bold]Loading model from:[/bold] {model_dir}")
    pipeline = joblib.load(pipeline_path)
    le = joblib.load(le_path)

    # Extract embeddings
    emb_col = detect_embedding_column(df)
    df0, embeddings, emb_dim, _ = extract_embeddings(df, emb_col)
    df1, emb_cols = attach_embedding_columns(df0, embeddings)
    if emb_col and emb_col in df1.columns:
        df1 = df1.drop(columns=[emb_col])

    # Filter to uncategorized if requested
    if only_uncategorized:
        labeled_df, df_pred = split_labeled_unlabeled(df1, label_col="set_tag")
        console.print(f"\n[yellow]Predicting for {len(df_pred)} uncategorized tracks[/yellow]")
        console.print(f"[green]Skipping {len(labeled_df)} already labeled tracks[/green]")
    else:
        df_pred = df1
        console.print(f"\n[yellow]Predicting for all {len(df_pred)} tracks[/yellow]")

    if df_pred.empty:
        console.print("[bold yellow]No tracks to predict![/bold yellow]")
        return None

    # Prepare features
    numeric_cols, categorical_cols, embedding_cols = infer_feature_columns(df_pred, emb_cols)
    feature_cols = numeric_cols + categorical_cols + embedding_cols
    X = df_pred[feature_cols].copy()

    # Predict
    console.print("[bold]Making predictions...[/bold]")
    y_prob = pipeline.predict_proba(X)
    y_idx = np.argmax(y_prob, axis=1)
    y_pred_labels = le.inverse_transform(y_idx)
    confidences = y_prob[np.arange(len(y_idx)), y_idx]

    # Add predictions to dataframe
    out = df_pred.copy()
    out["pred_set_tag"] = y_pred_labels
    out["confidence"] = confidences

    # Add individual class probabilities
    for i, cls in enumerate(le.classes_):
        out[f"prob_{cls}"] = y_prob[:, i]

    # Reorder columns for readability
    cols_front = [
        c for c in [
            "filename",
            "artist",
            "genre",
            "tempo",
            "duration_sec",
            "energy_score",
            "set_tag",
            "pred_set_tag",
            "confidence",
        ]
        if c in out.columns
    ]
    remaining = [c for c in out.columns if c not in cols_front]
    out = out[cols_front + remaining]

    # Save predictions
    out.to_csv(output_csv, index=False)
    console.print(f"\n[bold green]✓ Saved predictions to:[/bold green] {output_csv}")

    # Show confidence distribution
    console.print("\n[bold]Confidence distribution:[/bold]")
    high_conf = (confidences >= 0.9).sum()
    med_conf = ((confidences >= 0.7) & (confidences < 0.9)).sum()
    low_conf = (confidences < 0.7).sum()
    
    console.print(f"  High confidence (≥0.9): {high_conf} tracks ({high_conf/len(confidences)*100:.1f}%)")
    console.print(f"  Medium confidence (0.7-0.9): {med_conf} tracks ({med_conf/len(confidences)*100:.1f}%)")
    console.print(f"  Low confidence (<0.7): {low_conf} tracks ({low_conf/len(confidences)*100:.1f}%)")

    # Show prediction distribution
    console.print("\n[bold]Predicted set_tag distribution:[/bold]")
    pred_counts = out["pred_set_tag"].value_counts()
    for label, count in pred_counts.items():
        console.print(f"  {label}: {count}")

    return output_csv


def main():
    parser = argparse.ArgumentParser(
        description="Predict set_tag for DJ tracks using trained classifier"
    )
    parser.add_argument(
        "--data",
        default="data/track_analysis_with_vibes.csv",
        help="Path to track analysis CSV (default: data/track_analysis_with_vibes.csv)"
    )
    parser.add_argument(
        "--model-dir",
        required=True,
        help="Path to trained model directory (e.g., models/set_tag_classifier-20241003_123456)"
    )
    parser.add_argument(
        "--output",
        default="export/reports/predictions.csv",
        help="Output CSV path (default: export/reports/predictions.csv)"
    )
    parser.add_argument(
        "--only-uncategorized",
        action="store_true",
        help="Only predict for tracks without existing set_tag"
    )

    args = parser.parse_args()

    predict_tags(
        data_path=args.data,
        model_dir=args.model_dir,
        output_csv=args.output,
        only_uncategorized=args.only_uncategorized,
    )


if __name__ == "__main__":
    main()
