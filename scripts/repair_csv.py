"""
CSV repair and quality control script for DJ track analysis.

This script:
1. Removes duplicate rows (by filename)
2. Normalizes filename column
3. Validates embedding dimensions (512)
4. Checks for missing preview files
5. Outputs QC report and cleaned CSV
"""

import pandas as pd
import numpy as np
from pathlib import Path
import ast
import json


def get_project_root():
    """Get the project root directory."""
    return Path(__file__).parent.parent


def parse_embedding(embedding_value):
    """
    Parse embedding from string or array format.
    Returns tuple (embedding_array, is_valid) or (None, False) if invalid.
    """
    if embedding_value is None or (isinstance(embedding_value, float) and pd.isna(embedding_value)):
        return None, False

    try:
        # If it's already a list or array
        if isinstance(embedding_value, (list, np.ndarray)):
            return np.array(embedding_value), True

        # If it's a string representation of a list
        if isinstance(embedding_value, str):
            parsed = ast.literal_eval(embedding_value)
            if isinstance(parsed, (list, np.ndarray)):
                return np.array(parsed), True

        return None, False
    except (ValueError, SyntaxError):
        return None, False


def validate_embedding_dimension(embedding_array, expected_dim=512):
    """Check if embedding has the expected dimension."""
    if embedding_array is None:
        return False
    return len(embedding_array) == expected_dim


def main():
    """Main repair and QC workflow."""
    root = get_project_root()
    data_dir = root / "data"
    cache_dir = root / "cache"
    previews_dir = cache_dir / "previews"
    export_dir = root / "export"
    reports_dir = export_dir / "reports"

    # Create directories
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Load CSV
    csv_path = data_dir / "track_analysis_with_vibes.csv"
    if not csv_path.exists():
        print(f"Error: CSV file not found at {csv_path}")
        return

    print(f"Loading CSV from {csv_path}...")
    df = pd.read_csv(csv_path)
    initial_count = len(df)
    print(f"Initial row count: {initial_count}")

    # Track issues
    issues = []

    # 1. Remove duplicates by filename
    print("\nStep 1: Removing duplicates...")
    df_before_dedup = len(df)
    df = df.drop_duplicates(subset=["filename"], keep="first")
    duplicates_removed = df_before_dedup - len(df)
    print(f"Duplicates removed: {duplicates_removed}")

    # 2. Normalize filename column
    print("\nStep 2: Normalizing filenames...")
    df["filename"] = df["filename"].str.strip()

    # 3. Find embedding column
    embedding_col = None
    if "embedding_vector" in df.columns:
        embedding_col = "embedding_vector"
    elif "openl3_embedding" in df.columns:
        embedding_col = "openl3_embedding"
    else:
        print("Warning: No embedding column found (looking for 'embedding_vector' or 'openl3_embedding')")

    # 4. Validate embeddings
    print("\nStep 3: Validating embedding dimensions...")
    invalid_embeddings = 0

    if embedding_col:
        for idx, row in df.iterrows():
            filename = row["filename"]
            embedding, is_valid = parse_embedding(row[embedding_col])

            if not is_valid:
                issues.append({
                    "filename": filename,
                    "issue_type": "missing_embedding",
                    "detail": f"Could not parse {embedding_col}"
                })
                invalid_embeddings += 1
            elif not validate_embedding_dimension(embedding):
                dim = len(embedding) if embedding is not None else 0
                issues.append({
                    "filename": filename,
                    "issue_type": "embedding_dimension_mismatch",
                    "detail": f"Expected 512 dimensions, got {dim}"
                })
                invalid_embeddings += 1

        print(f"Invalid embeddings found: {invalid_embeddings}")

    # 5. Check for missing preview files
    print("\nStep 4: Checking for missing previews...")
    missing_previews = 0

    if previews_dir.exists():
        existing_previews = {f.stem for f in previews_dir.glob("*.mp3")}

        for idx, row in df.iterrows():
            filename = row["filename"]
            filename_stem = Path(filename).stem

            if filename_stem not in existing_previews:
                issues.append({
                    "filename": filename,
                    "issue_type": "missing_preview",
                    "detail": f"Preview not found: {filename_stem}.mp3"
                })
                missing_previews += 1

        print(f"Missing previews found: {missing_previews}")
    else:
        print(f"Note: Preview cache directory not yet created")

    # Write QC report
    print("\nStep 5: Writing QC report...")
    if issues:
        issues_df = pd.DataFrame(issues)
        qc_report_path = reports_dir / "csv_qc.csv"
        issues_df.to_csv(qc_report_path, index=False)
        print(f"QC report written to {qc_report_path}")
    else:
        # Write empty report with correct columns
        empty_report = pd.DataFrame(columns=["filename", "issue_type", "detail"])
        qc_report_path = reports_dir / "csv_qc.csv"
        empty_report.to_csv(qc_report_path, index=False)
        print(f"No issues found. Empty QC report written to {qc_report_path}")

    # Save cleaned CSV
    print("\nStep 6: Saving cleaned CSV...")
    clean_csv_path = data_dir / "track_analysis_with_vibes.clean.csv"
    df.to_csv(clean_csv_path, index=False)
    print(f"Cleaned CSV saved to {clean_csv_path}")

    # Print summary
    print("\n" + "="*60)
    print("REPAIR SUMMARY")
    print("="*60)
    print(f"Initial rows:           {initial_count}")
    print(f"Duplicates removed:     {duplicates_removed}")
    print(f"Final rows:             {len(df)}")
    print(f"Invalid embeddings:     {invalid_embeddings}")
    print(f"Missing previews:       {missing_previews}")
    print(f"Total issues found:     {len(issues)}")
    print("="*60)


if __name__ == "__main__":
    main()
