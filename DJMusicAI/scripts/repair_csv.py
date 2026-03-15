#!/usr/bin/env python
import argparse
import os
import pandas as pd
import numpy as np
from rich import print as rprint


REQUIRED = ["track_id", "title", "artist", "embedding_path"]


def parse_args():
    ap = argparse.ArgumentParser(description="QC and clean track CSV without recomputing embeddings")
    ap.add_argument("--input", default="data/track_analysis_with_vibes.csv")
    ap.add_argument("--output", default="data/track_analysis_with_vibes.clean.csv")
    ap.add_argument("--report", default="export/reports/csv_qc.csv")
    return ap.parse_args()


def validate_embeddings(paths):
    exists = []
    for p in paths:
        if pd.isna(p) or not str(p):
            exists.append(False)
            continue
        path = str(p)
        if not os.path.isabs(path):
            path = os.path.join(os.getcwd(), path)
        exists.append(os.path.exists(path))
    return np.array(exists, dtype=bool)


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.report), exist_ok=True)

    df = pd.read_csv(args.input)

    # Basic required fields
    missing_required = pd.Series(False, index=df.index)
    for col in REQUIRED:
        if col not in df.columns:
            df[col] = np.nan
        missing_required |= df[col].isna() | (df[col].astype(str).str.len() == 0)

    # Duplicates
    is_dup = df.duplicated(subset=["track_id"], keep="first")

    # Embedding files
    has_emb = validate_embeddings(df.get("embedding_path", pd.Series(index=df.index)))

    qc = pd.DataFrame({
        "track_id": df.get("track_id"),
        "missing_required": missing_required,
        "is_duplicate": is_dup,
        "has_embedding": has_emb,
    })

    qc.to_csv(args.report, index=False)

    # Cleaned dataframe: drop duplicates and rows missing required fields or missing embeddings
    cleaned = df[~is_dup & ~missing_required & has_emb].copy()
    cleaned.to_csv(args.output, index=False)

    rprint(f"[bold cyan]QC report:[/] {args.report}")
    rprint(f"[bold green]Cleaned CSV:[/] {args.output}  rows={len(cleaned)}")


if __name__ == "__main__":
    main()
