"""
Preview generation script for DJ track analysis.

This script:
1. Loads the cleaned CSV (falls back to original if clean version missing)
2. Extracts 24-second audio clips from each track
3. Saves clips as MP3 files to cache/previews/
4. Logs any skipped files with reasons
"""

import pandas as pd
from pathlib import Path
from pydub import AudioSegment
import warnings


def get_project_root():
    """Get the project root directory."""
    return Path(__file__).parent.parent


def get_duration_ms(audio_file_path):
    """
    Get duration of audio file in milliseconds.
    Returns None if file cannot be read.
    """
    try:
        audio = AudioSegment.from_file(str(audio_file_path))
        return len(audio)
    except Exception as e:
        return None


def extract_preview(audio_file_path, output_path, clip_duration_sec=24, start_offset_sec=60):
    """
    Extract a preview clip from an audio file.

    Args:
        audio_file_path: Path to source audio file
        output_path: Path to save preview MP3
        clip_duration_sec: Length of preview in seconds (default: 24)
        start_offset_sec: Start time in seconds (default: 60)

    Returns:
        tuple (success: bool, message: str)
    """
    try:
        # Load audio
        audio = AudioSegment.from_file(str(audio_file_path))
        duration_ms = len(audio)
        duration_sec = duration_ms / 1000

        # Calculate start time
        if duration_sec < 90:
            # For short tracks, use 25% into the track
            start_time_ms = int(duration_sec * 0.25 * 1000)
        else:
            # Standard: start at 60 seconds
            start_time_ms = start_offset_sec * 1000

        # Calculate end time
        end_time_ms = start_time_ms + (clip_duration_sec * 1000)

        # Ensure we don't exceed track length
        if start_time_ms >= duration_ms:
            return False, f"Start time ({start_offset_sec}s) exceeds track length ({duration_sec:.1f}s)"

        if end_time_ms > duration_ms:
            # Trim to end of track if necessary
            preview = audio[start_time_ms:]
        else:
            preview = audio[start_time_ms:end_time_ms]

        # Export as MP3
        preview.export(str(output_path), format="mp3", bitrate="192k")
        return True, f"Preview created ({len(preview)/1000:.1f}s)"

    except Exception as e:
        return False, f"Error reading audio: {str(e)}"


def main():
    """Main preview generation workflow."""
    root = get_project_root()
    data_dir = root / "data"
    audio_dir = root / "audio"
    cache_dir = root / "cache"
    previews_dir = cache_dir / "previews"

    # Create preview directory
    previews_dir.mkdir(parents=True, exist_ok=True)
    print(f"Preview directory: {previews_dir}")

    # Load CSV (try clean version first)
    clean_csv = data_dir / "track_analysis_with_vibes.clean.csv"
    original_csv = data_dir / "track_analysis_with_vibes.csv"

    if clean_csv.exists():
        csv_path = clean_csv
        print(f"Using clean CSV: {csv_path}")
    elif original_csv.exists():
        csv_path = original_csv
        print(f"Clean CSV not found, using original: {csv_path}")
    else:
        print(f"Error: No CSV found at {clean_csv} or {original_csv}")
        return

    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} tracks\n")

    # Check audio directory
    if not audio_dir.exists():
        print(f"Error: Audio directory not found at {audio_dir}")
        return

    # Track results
    created = 0
    skipped = 0
    skip_log = []

    # Process each track
    for idx, row in df.iterrows():
        filename = row["filename"]
        filename_stem = Path(filename).stem
        preview_path = previews_dir / f"{filename_stem}.mp3"

        # Skip if preview already exists
        if preview_path.exists():
            continue

        # Find audio file
        audio_file = audio_dir / filename

        if not audio_file.exists():
            skip_log.append({
                "filename": filename,
                "reason": "Audio file not found"
            })
            skipped += 1
            continue

        # Extract preview
        success, message = extract_preview(audio_file, preview_path)

        if success:
            created += 1
            print(f"[{created + skipped}/{len(df)}] Created: {filename_stem}.mp3 - {message}")
        else:
            skipped += 1
            skip_log.append({
                "filename": filename,
                "reason": message
            })
            print(f"[{created + skipped}/{len(df)}] Skipped: {filename} - {message}")

    # Print summary
    print("\n" + "="*60)
    print("PREVIEW GENERATION SUMMARY")
    print("="*60)
    print(f"Previews created:       {created}")
    print(f"Skipped:                {skipped}")
    print(f"Total processed:        {created + skipped}")
    if skip_log:
        print("\nSkipped files:")
        for entry in skip_log:
            print(f"  - {entry['filename']}: {entry['reason']}")
    print("="*60)


if __name__ == "__main__":
    main()
