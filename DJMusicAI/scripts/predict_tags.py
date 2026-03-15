#!/usr/bin/env python
import argparse
import os
import pandas as pd
from rich import print as rprint

from classifier_utils import load_model_bundle, predict_for_dataframe


def parse_args():
    parser = argparse.ArgumentParser(description="Predict set_tag using trained classifier")
    parser.add_argument("--data", default="data/track_analysis_with_vibes.csv", help="CSV to score")
    parser.add_argument("--model-dir", required=True, help="Path to trained model bundle directory")
    parser.add_argument("--output", default="export/reports/predictions.csv", help="Where to save predictions CSV")
    parser.add_argument("--only-uncategorized", action="store_true", help="Only score rows without set_tag")
    return parser.parse_args()


def main():
    args = parse_args()

    df = pd.read_csv(args.data)
    if args.only_uncategorized:
        df = df[df["set_tag"].isna() | (df["set_tag"].astype(str).str.len() == 0)]

    pipe, meta = load_model_bundle(args.model_dir)
    out = predict_for_dataframe(pipe, df)

    # Map predicted indices back to class labels if available in meta
    classes = meta.get("classes")
    if classes is not None:
        out["pred_set_tag"] = out["pred_set_tag_idx"].map(lambda i: classes[int(i)] if pd.notna(i) else None)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    out.to_csv(args.output, index=False)

    rprint(f"[bold cyan]Wrote predictions:[/] {args.output}  rows={len(out)}")


if __name__ == "__main__":
    main()
