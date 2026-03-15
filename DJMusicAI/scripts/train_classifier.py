#!/usr/bin/env python
import argparse
import os
import time
from datetime import datetime

import numpy as np
from rich import print as rprint
from rich.table import Table

from classifier_utils import (
    train_test_prepare,
    create_classifier_pipeline,
    evaluate_classifier,
    save_model_bundle,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train set_tag classifier using precomputed embeddings")
    parser.add_argument("--csv", default="data/track_analysis_with_vibes.csv", help="Path to canonical CSV")
    parser.add_argument("--output-dir", default="models/", help="Directory to write model bundle")
    parser.add_argument("--test-size", type=float, default=0.2, help="Holdout fraction for testing")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed")
    parser.add_argument("--min-trust", type=float, default=0.0, help="Min set_tag_trust to include")
    return parser.parse_args()


def main():
    args = parse_args()
    t0 = time.time()

    split = train_test_prepare(args.csv, test_size=args.test_size, random_state=args.random_state, min_trust=args.min_trust)

    pipe = create_classifier_pipeline(random_state=args.random_state)
    pipe.fit(split.X_train, split.y_train)

    y_pred = pipe.predict(split.X_test)
    metrics = evaluate_classifier(split.y_test, y_pred, split.label_decoder)

    rprint(f"[bold green]F1 (macro):[/] {metrics['f1_macro']:.3f}")

    # Pretty print class-wise metrics
    table = Table(title="Classification report")
    table.add_column("Class")
    table.add_column("F1")
    table.add_column("Precision")
    table.add_column("Recall")
    for cls in metrics["classes"]:
        row = metrics["classification_report"].get(cls, {})
        table.add_row(cls, f"{row.get('f1-score', float('nan')):.3f}", f"{row.get('precision', float('nan')):.3f}", f"{row.get('recall', float('nan')):.3f}")
    rprint(table)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_dir = os.path.join(args.output_dir, f"set_tag_classifier-{timestamp}")
    meta = {
        "timestamp": timestamp,
        "csv": os.path.abspath(args.csv),
        "classes": metrics["classes"],
        "test_size": args.test_size,
        "random_state": args.random_state,
        "min_trust": args.min_trust,
        "f1_macro": metrics["f1_macro"],
    }
    save_model_bundle(model_dir, pipe, meta)

    rprint(f"[bold cyan]Saved model:[/] {model_dir}")
    rprint(f"[dim]Elapsed: {time.time() - t0:.1f}s[/]")


if __name__ == "__main__":
    main()
