"""
export_playlists.py - Export filtered playlists from DJ track analysis.

This script filters tracks by various criteria (cluster, set_tag, BPM, energy)
and exports them as CSV and M3U playlist files.

Usage:
    python scripts/export_playlists.py [options]

Options:
    --cluster INT           Filter by vibe cluster ID
    --set_tag STR          Filter by set tag (opener, build, peak, wind_down, etc.)
    --bpm_min FLOAT        Minimum tempo in BPM
    --bpm_max FLOAT        Maximum tempo in BPM
    --energy_tag STR       Filter by energy tag
    --name STR             Custom name for output files (auto-generated if not provided)

Examples:
    # Export all tracks by set_tag
    python scripts/export_playlists.py

    # Export specific cluster
    python scripts/export_playlists.py --cluster 2

    # Export with multiple filters
    python scripts/export_playlists.py --set_tag peak --bpm_min 125 --bpm_max 140

    # Export with custom name
    python scripts/export_playlists.py --cluster 1 --name my_custom_playlist
"""

import argparse
import sys
from pathlib import Path
from typing import Optional, List, Tuple

import pandas as pd


def load_data(data_dir: Path) -> pd.DataFrame:
    """Load track analysis data from CSV, trying clean version first."""
    clean_path = data_dir / "track_analysis_with_vibes.clean.csv"
    fallback_path = data_dir / "track_analysis_with_vibes.csv"

    if clean_path.exists():
        print(f"Loading clean data from {clean_path}")
        return pd.read_csv(clean_path)
    elif fallback_path.exists():
        print(f"Loading data from {fallback_path}")
        return pd.read_csv(fallback_path)
    else:
        raise FileNotFoundError(
            f"Could not find data at {clean_path} or {fallback_path}"
        )


def validate_columns(df: pd.DataFrame) -> None:
    """Validate that required columns exist in the DataFrame."""
    required = ['vibe_cluster', 'set_tag']
    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def apply_filters(
    df: pd.DataFrame,
    cluster: Optional[int] = None,
    set_tag: Optional[str] = None,
    bpm_min: Optional[float] = None,
    bpm_max: Optional[float] = None,
    energy_tag: Optional[str] = None
) -> pd.DataFrame:
    """Apply filters to track DataFrame."""
    filtered = df.copy()

    if cluster is not None:
        filtered = filtered[filtered['vibe_cluster'] == cluster]
        print(f"  Filtered by cluster {cluster}: {len(filtered)} tracks")

    if set_tag is not None:
        filtered = filtered[filtered['set_tag'] == set_tag]
        print(f"  Filtered by set_tag '{set_tag}': {len(filtered)} tracks")

    if bpm_min is not None:
        filtered = filtered[filtered['tempo'] >= bpm_min]
        print(f"  Filtered by BPM >= {bpm_min}: {len(filtered)} tracks")

    if bpm_max is not None:
        filtered = filtered[filtered['tempo'] <= bpm_max]
        print(f"  Filtered by BPM <= {bpm_max}: {len(filtered)} tracks")

    if energy_tag is not None:
        filtered = filtered[filtered['energy_tag'] == energy_tag]
        print(f"  Filtered by energy_tag '{energy_tag}': {len(filtered)} tracks")

    return filtered


def generate_playlist_name(
    cluster: Optional[int] = None,
    set_tag: Optional[str] = None,
    bpm_min: Optional[float] = None,
    bpm_max: Optional[float] = None,
    energy_tag: Optional[str] = None
) -> str:
    """Generate a descriptive playlist name from filters."""
    parts = []

    if cluster is not None:
        parts.append(f"cluster{cluster}")

    if set_tag is not None:
        parts.append(f"set_{set_tag}")

    if bpm_min is not None or bpm_max is not None:
        if bpm_min is not None and bpm_max is not None:
            parts.append(f"bpm{int(bpm_min)}-{int(bpm_max)}")
        elif bpm_min is not None:
            parts.append(f"bpm{int(bpm_min)}up")
        else:
            parts.append(f"bpmto{int(bpm_max)}")

    if energy_tag is not None:
        parts.append(f"energy_{energy_tag}")

    if parts:
        return "_".join(parts)
    else:
        return "all_tracks"


def export_csv(
    df: pd.DataFrame,
    output_path: Path
) -> None:
    """Export DataFrame to CSV."""
    df.to_csv(output_path, index=False)
    print(f"  Exported CSV: {output_path}")


def export_m3u(
    df: pd.DataFrame,
    output_path: Path,
    audio_dir: Path
) -> None:
    """Export tracks as M3U playlist with absolute paths to audio files.

    M3U format:
    #EXTM3U
    #EXTINF:<duration>,<title>
    <absolute_path_to_audio_file>
    """
    with open(output_path, 'w', encoding='utf-8') as f:
        # Write M3U header
        f.write("#EXTM3U\n")

        # Write playlist entries
        for _, row in df.iterrows():
            # Get title from available columns
            title = row.get('track_name', '') or row.get('title', '') or 'Unknown'
            artist = row.get('artist', '')

            if artist:
                display_title = f"{artist} - {title}"
            else:
                display_title = title

            # Get duration (convert to seconds if needed)
            duration = int(row.get('duration', 0))

            # Get audio file path (try multiple column names)
            audio_file = None
            for col in ['audio_file', 'file_path', 'filepath', 'audio_path']:
                if col in row.index and pd.notna(row[col]):
                    audio_file = row[col]
                    break

            if audio_file is None:
                print(f"  Warning: No audio file found for track '{display_title}'")
                continue

            # Construct absolute path
            audio_path = audio_dir / audio_file
            audio_path_abs = audio_path.resolve()

            # Write entry
            f.write(f"#EXTINF:{duration},{display_title}\n")
            f.write(f"{audio_path_abs}\n")

    print(f"  Exported M3U: {output_path}")


def export_by_set_tag(
    df: pd.DataFrame,
    playlist_dir: Path,
    audio_dir: Path
) -> List[Tuple[str, int]]:
    """Export one playlist per unique set_tag.

    Returns list of (playlist_name, num_tracks) tuples.
    """
    results = []

    unique_tags = df['set_tag'].unique()
    print(f"\nExporting {len(unique_tags)} playlists by set_tag...\n")

    for tag in sorted(unique_tags):
        tag_df = df[df['set_tag'] == tag]
        playlist_name = f"set_{tag}"

        csv_path = playlist_dir / f"{playlist_name}.csv"
        m3u_path = playlist_dir / f"{playlist_name}.m3u"

        print(f"Exporting '{playlist_name}' ({len(tag_df)} tracks)")
        export_csv(tag_df, csv_path)
        export_m3u(tag_df, m3u_path, audio_dir)

        results.append((playlist_name, len(tag_df)))

    return results


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description="Export filtered playlists from DJ track analysis"
    )

    parser.add_argument('--cluster', type=int, help='Filter by vibe cluster ID')
    parser.add_argument('--set_tag', type=str, help='Filter by set tag')
    parser.add_argument('--bpm_min', type=float, help='Minimum tempo in BPM')
    parser.add_argument('--bpm_max', type=float, help='Maximum tempo in BPM')
    parser.add_argument('--energy_tag', type=str, help='Filter by energy tag')
    parser.add_argument('--name', type=str, help='Custom name for output files')

    args = parser.parse_args()

    try:
        # Setup paths
        project_root = Path(__file__).parent.parent
        data_dir = project_root / "data"
        playlist_dir = project_root / "export" / "playlists"
        audio_dir = project_root / "audio"

        playlist_dir.mkdir(parents=True, exist_ok=True)

        print(f"Project root: {project_root}")
        print(f"Data directory: {data_dir}")
        print(f"Playlist export directory: {playlist_dir}")
        print(f"Audio directory: {audio_dir}\n")

        # Load data
        df = load_data(data_dir)
        print(f"Loaded {len(df)} tracks\n")

        # Validate data
        validate_columns(df)

        # Check if any filters were specified
        has_filters = any([
            args.cluster is not None,
            args.set_tag is not None,
            args.bpm_min is not None,
            args.bpm_max is not None,
            args.energy_tag is not None
        ])

        # Export playlists
        if has_filters:
            # Export single filtered playlist
            print("Applying filters...")
            filtered_df = apply_filters(
                df,
                cluster=args.cluster,
                set_tag=args.set_tag,
                bpm_min=args.bpm_min,
                bpm_max=args.bpm_max,
                energy_tag=args.energy_tag
            )

            if filtered_df.empty:
                print("Error: No tracks match the specified filters")
                sys.exit(1)

            # Generate playlist name
            if args.name:
                playlist_name = args.name
            else:
                playlist_name = generate_playlist_name(
                    cluster=args.cluster,
                    set_tag=args.set_tag,
                    bpm_min=args.bpm_min,
                    bpm_max=args.bpm_max,
                    energy_tag=args.energy_tag
                )

            csv_path = playlist_dir / f"{playlist_name}.csv"
            m3u_path = playlist_dir / f"{playlist_name}.m3u"

            print(f"\nExporting filtered playlist '{playlist_name}'...")
            print(f"Total tracks: {len(filtered_df)}\n")

            export_csv(filtered_df, csv_path)
            export_m3u(filtered_df, m3u_path, audio_dir)

            # Print summary
            print("\n" + "="*60)
            print("EXPORT SUMMARY")
            print("="*60)
            print(f"Playlist: {playlist_name}")
            print(f"Tracks: {len(filtered_df)}")
            print(f"CSV: {csv_path}")
            print(f"M3U: {m3u_path}\n")

        else:
            # Export by set_tag
            results = export_by_set_tag(df, playlist_dir, audio_dir)

            # Print summary
            print("\n" + "="*60)
            print("EXPORT SUMMARY")
            print("="*60)
            for playlist_name, num_tracks in results:
                print(f"{playlist_name}: {num_tracks} tracks")
            print(f"\nTotal playlists exported: {len(results)}")
            print(f"Total tracks exported: {sum(count for _, count in results)}\n")

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
