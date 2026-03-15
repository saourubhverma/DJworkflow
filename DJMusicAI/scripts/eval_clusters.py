#!/usr/bin/env python
import argparse
import os
import json
import pandas as pd
import numpy as np
from rich import print as rprint
import umap
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from classifier_utils import load_embeddings_from_paths


def parse_args():
    ap = argparse.ArgumentParser(description="Evaluate clusters and visualize UMAP (no recompute of embeddings)")
    ap.add_argument("--data", default="data/track_analysis_with_vibes.csv")
    ap.add_argument("--outdir", default="export/reports/")
    ap.add_argument("--n_neighbors", type=int, default=15)
    ap.add_argument("--min_dist", type=float, default=0.1)
    return ap.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    df = pd.read_csv(args.data)
    X, have = load_embeddings_from_paths(df["embedding_path"].astype(str).tolist())
    df2 = df.loc[have].reset_index(drop=True)
    X = X[: len(df2)]

    reducer = umap.UMAP(n_neighbors=args.n_neighbors, min_dist=args.min_dist, random_state=42)
    coords = reducer.fit_transform(X)

    df2["umap_x"] = coords[:, 0]
    df2["umap_y"] = coords[:, 1]

    # Basic metrics if labels available
    metrics = {}
    if "vibe_cluster" in df2.columns and "set_tag" in df2.columns:
        # Convert to categorical labels
        vc = pd.Categorical(df2["vibe_cluster"].astype(str)).codes
        st = pd.Categorical(df2["set_tag"].astype(str)).codes
        metrics["ARI_vibe_set"] = float(adjusted_rand_score(vc, st))
        metrics["NMI_vibe_set"] = float(normalized_mutual_info_score(vc, st))

        ctab = pd.crosstab(df2["vibe_cluster"], df2["set_tag"]).reset_index()
        ctab_path = os.path.join(args.outdir, "crosstab_vibe_vs_set_tag.csv")
        ctab.to_csv(ctab_path, index=False)
        metrics["crosstab_path"] = ctab_path

        # Misfits: where set_tag is minority within cluster
        misfits = []
        for cluster, group in df2.groupby("vibe_cluster"):
            counts = group["set_tag"].value_counts()
            if not counts.empty:
                majority = counts.idxmax()
                cluster_misfits = group[group["set_tag"] != majority]
                misfits.append(cluster_misfits)
        if misfits:
            misfits_df = pd.concat(misfits, ignore_index=True)
            misfits_path = os.path.join(args.outdir, "cluster_misfits.csv")
            misfits_df.to_csv(misfits_path, index=False)
            metrics["misfits_path"] = misfits_path

    # Save projection
    proj_path = os.path.join(args.outdir, "umap_projection.csv")
    df2.to_csv(proj_path, index=False)
    metrics["umap_projection_path"] = proj_path

    with open(os.path.join(args.outdir, "cluster_eval.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    rprint(f"[bold cyan]Wrote UMAP projection:[/] {proj_path}")
    if metrics:
        rprint(f"[bold green]Metrics:[/] {metrics}")


if __name__ == "__main__":
    main()
