#!/usr/bin/env python
import argparse
import os
import pandas as pd
from typing import List
from rich import print as rprint


def parse_args():
    ap = argparse.ArgumentParser(description="Export playlists filtered by tags, clusters, BPM, energy")
    ap.add_argument("--data", default="data/track_analysis_with_vibes.csv")
    ap.add_argument("--out", default="export/playlists/")
    ap.add_argument("--format", default="m3u,csv", help="Comma-separated: m3u,csv")
    ap.add_argument("--cluster", help="Filter by vibe_cluster value")
    ap.add_argument("--set-tag", help="Filter by set_tag, e.g., peak")
    ap.add_argument("--bpm", help="Range like 120-128")
    ap.add_argument("--energy", help="Range like 0.5-0.9")
    return ap.parse_args()


def parse_range(spec: str):
    try:
        lo, hi = spec.split("-")
        return float(lo), float(hi)
    except Exception:
        return None


def filter_df(df: pd.DataFrame, args) -> pd.DataFrame:
    g = df.copy()
    if args.cluster is not None and "vibe_cluster" in g.columns:
        g = g[g["vibe_cluster"].astype(str) == str(args.cluster)]
    if args.set_tag is not None and "set_tag" in g.columns:
        g = g[g["set_tag"].astype(str) == str(args.set_tag)]
    if args.bpm is not None and "bpm" in g.columns:
        r = parse_range(args.bpm)
        if r:
            g = g[g["bpm"].between(r[0], r[1])]
    if args.energy is not None and "energy" in g.columns:
        r = parse_range(args.energy)
        if r:
            g = g[g["energy"].between(r[0], r[1])]
    return g


def write_csv(df: pd.DataFrame, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)


def write_m3u(df: pd.DataFrame, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("#EXTM3U\n")
        for _, row in df.iterrows():
            title = f"{row.get('artist', '')} - {row.get('title', '')}".strip()
            duration = int(row.get("duration_sec", -1)) if pd.notna(row.get("duration_sec")) else -1
            track_path = row.get("path") or row.get("preview_path")
            if pd.isna(track_path) or not track_path:
                continue
            f.write(f"#EXTINF:{duration},{title}\n")
            f.write(str(track_path) + "\n")


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)

    df = pd.read_csv(args.data)
    g = filter_df(df, args)

    base = []
    if args.cluster: base.append(f"cluster-{args.cluster}")
    if args.set_tag: base.append(f"set-{args.set_tag}")
    if args.bpm: base.append(f"bpm-{args.bpm}")
    if args.energy: base.append(f"energy-{args.energy}")
    name = "playlist" if not base else "playlist_" + "_".join(base)

    formats: List[str] = [x.strip() for x in args.format.split(",") if x.strip()]
    if "csv" in formats:
        path_csv = os.path.join(args.out, f"{name}.csv")
        write_csv(g, path_csv)
        rprint(f"[bold cyan]Wrote CSV:[/] {path_csv}  rows={len(g)}")
    if "m3u" in formats:
        path_m3u = os.path.join(args.out, f"{name}.m3u")
        write_m3u(g, path_m3u)
        rprint(f"[bold cyan]Wrote M3U:[/] {path_m3u}  rows={len(g)}")


if __name__ == "__main__":
    main()
