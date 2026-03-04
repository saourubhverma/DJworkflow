"""
eval_clusters.py - Evaluate and visualize DJ music clustering results.

This script loads embeddings and cluster labels, performs UMAP visualization,
computes clustering metrics, and exports analysis reports.

Usage:
    python scripts/eval_clusters.py
"""

import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import umap
from sklearn.metrics import silhouette_score, silhouette_samples

# Set dark background style for DJ aesthetic
plt.style.use('dark_background')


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


def parse_embeddings(df: pd.DataFrame) -> np.ndarray:
    """Parse embeddings from string representation in DataFrame.

    Tries 'openl3_embedding' column first, then falls back to 'embedding_vector'.
    Uses ast.literal_eval to safely parse string representations.
    """
    embedding_col = None

    if 'openl3_embedding' in df.columns:
        embedding_col = 'openl3_embedding'
    elif 'embedding_vector' in df.columns:
        embedding_col = 'embedding_vector'
    else:
        raise ValueError(
            f"No embedding column found. Available columns: {df.columns.tolist()}"
        )

    print(f"Using embedding column: {embedding_col}")

    embeddings = []
    for idx, row in df.iterrows():
        try:
            embedding = ast.literal_eval(row[embedding_col])
            embeddings.append(embedding)
        except (ValueError, SyntaxError) as e:
            print(f"Error parsing embedding at row {idx}: {e}")
            raise

    return np.array(embeddings)


def validate_data(df: pd.DataFrame) -> None:
    """Validate required columns exist in DataFrame."""
    required_cols = ['vibe_cluster']
    missing = [col for col in required_cols if col not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def compute_umap_projection(embeddings: np.ndarray) -> np.ndarray:
    """Compute 2D UMAP projection for visualization."""
    print("Computing UMAP projection...")
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
    projection = reducer.fit_transform(embeddings)
    print(f"UMAP projection shape: {projection.shape}")
    return projection


def compute_silhouette_metrics(
    embeddings: np.ndarray,
    labels: np.ndarray
) -> tuple:
    """Compute silhouette score and per-sample silhouette values.

    Excludes noise points (label == -1) from computation.
    """
    # Filter out noise points for silhouette computation
    mask = labels != -1

    if mask.sum() < 2:
        print("Warning: Not enough non-noise points for silhouette computation")
        return None, None

    filtered_embeddings = embeddings[mask]
    filtered_labels = labels[mask]

    if len(np.unique(filtered_labels)) < 2:
        print("Warning: Not enough clusters for silhouette computation")
        return None, None

    score = silhouette_score(filtered_embeddings, filtered_labels)
    samples = silhouette_samples(filtered_embeddings, filtered_labels)

    print(f"Silhouette Score (excluding noise): {score:.4f}")
    return score, samples


def identify_misfits(
    df: pd.DataFrame,
    silhouette_vals: np.ndarray
) -> pd.DataFrame:
    """Identify misfits: noise points or low silhouette contribution."""
    misfits = []

    # Add all noise points
    noise_mask = df['vibe_cluster'] == -1
    misfits.append(df[noise_mask].copy())

    # Add tracks with low silhouette contribution (if we have silhouette values)
    if silhouette_vals is not None:
        # Create a mapping from filtered indices back to original
        non_noise_mask = df['vibe_cluster'] != -1
        low_silhouette_threshold = np.percentile(silhouette_vals, 10)

        low_sil_indices = np.where(silhouette_vals < low_silhouette_threshold)[0]

        # Map back to original dataframe indices
        non_noise_indices = np.where(non_noise_mask)[0]
        original_indices = non_noise_indices[low_sil_indices]

        misfits.append(df.iloc[original_indices].copy())

    if misfits:
        misfits_df = pd.concat(misfits, ignore_index=True).drop_duplicates()
        return misfits_df
    else:
        return pd.DataFrame()


def plot_cluster_scatter(
    umap_proj: np.ndarray,
    df: pd.DataFrame,
    output_path: Path
) -> None:
    """Plot scatter of clusters colored by vibe_cluster."""
    fig, ax = plt.subplots(figsize=(12, 9))

    scatter = ax.scatter(
        umap_proj[:, 0],
        umap_proj[:, 1],
        c=df['vibe_cluster'],
        cmap='viridis',
        alpha=0.7,
        s=50,
        edgecolors='white',
        linewidth=0.5
    )

    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Vibe Cluster', rotation=270, labelpad=20)

    ax.set_xlabel('UMAP 1', fontsize=12)
    ax.set_ylabel('UMAP 2', fontsize=12)
    ax.set_title('Track Clusters (Vibe-Based)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved cluster scatter plot to {output_path}")


def plot_set_tag_scatter(
    umap_proj: np.ndarray,
    df: pd.DataFrame,
    output_path: Path
) -> None:
    """Plot scatter of tracks colored by set_tag."""
    fig, ax = plt.subplots(figsize=(12, 9))

    # Get unique set_tags and create a color map
    unique_tags = df['set_tag'].unique()
    colors = plt.cm.tab20(np.linspace(0, 1, len(unique_tags)))
    color_map = {tag: colors[i] for i, tag in enumerate(unique_tags)}

    for tag in unique_tags:
        mask = df['set_tag'] == tag
        ax.scatter(
            umap_proj[mask, 0],
            umap_proj[mask, 1],
            label=tag,
            alpha=0.7,
            s=50,
            edgecolors='white',
            linewidth=0.5,
            color=color_map[tag]
        )

    ax.set_xlabel('UMAP 1', fontsize=12)
    ax.set_ylabel('UMAP 2', fontsize=12)
    ax.set_title('Tracks by Set Tag', fontsize=14, fontweight='bold')
    ax.legend(loc='best', framealpha=0.9)
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved set_tag scatter plot to {output_path}")


def plot_cluster_sizes(
    df: pd.DataFrame,
    output_path: Path
) -> None:
    """Plot histogram of cluster sizes."""
    fig, ax = plt.subplots(figsize=(12, 6))

    cluster_counts = df['vibe_cluster'].value_counts().sort_index()

    # Separate noise and regular clusters
    noise_count = cluster_counts.get(-1, 0)
    regular_counts = cluster_counts[cluster_counts.index != -1]

    bars = ax.bar(
        regular_counts.index.astype(str),
        regular_counts.values,
        color='steelblue',
        alpha=0.8,
        edgecolor='white',
        linewidth=1.5
    )

    # Add noise cluster separately if present
    if noise_count > 0:
        ax.bar(
            ['Noise (-1)'],
            [noise_count],
            color='red',
            alpha=0.8,
            edgecolor='white',
            linewidth=1.5
        )

    ax.set_xlabel('Cluster', fontsize=12)
    ax.set_ylabel('Number of Tracks', fontsize=12)
    ax.set_title('Cluster Size Distribution', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.2, axis='y')

    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.,
            height,
            f'{int(height)}',
            ha='center',
            va='bottom',
            fontsize=10
        )

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved cluster sizes plot to {output_path}")


def print_crosstab(df: pd.DataFrame) -> None:
    """Print cross-tabulation of vibe_cluster vs set_tag."""
    print("\n" + "="*60)
    print("CROSS-TABULATION: vibe_cluster vs set_tag")
    print("="*60)
    crosstab = pd.crosstab(df['vibe_cluster'], df['set_tag'], margins=True)
    print(crosstab)
    print()


def main():
    """Main execution function."""
    try:
        # Setup paths
        project_root = Path(__file__).parent.parent
        data_dir = project_root / "data"
        export_dir = project_root / "export" / "reports"
        export_dir.mkdir(parents=True, exist_ok=True)

        print(f"Project root: {project_root}")
        print(f"Data directory: {data_dir}")
        print(f"Export directory: {export_dir}\n")

        # Load data
        df = load_data(data_dir)
        print(f"Loaded {len(df)} tracks\n")

        # Validate data
        validate_data(df)

        # Parse embeddings
        embeddings = parse_embeddings(df)
        print(f"Embeddings shape: {embeddings.shape}\n")

        # Compute UMAP projection
        umap_proj = compute_umap_projection(embeddings)

        # Compute silhouette metrics
        silhouette_score_val, silhouette_vals = compute_silhouette_metrics(
            embeddings,
            df['vibe_cluster'].values
        )

        # Identify misfits
        misfits_df = identify_misfits(df, silhouette_vals)

        # Create and save plots
        print("\nGenerating visualizations...")
        plot_cluster_scatter(umap_proj, df, export_dir / "cluster_scatter.png")
        plot_set_tag_scatter(umap_proj, df, export_dir / "set_tag_scatter.png")
        plot_cluster_sizes(df, export_dir / "cluster_sizes.png")

        # Print cross-tab
        print_crosstab(df)

        # Export misfits
        if not misfits_df.empty:
            misfits_output = export_dir / "misfits.csv"
            misfits_df.to_csv(misfits_output, index=False)
            print(f"Exported {len(misfits_df)} misfits to {misfits_output}")
        else:
            print("No misfits identified")

        # Print summary stats
        print("\n" + "="*60)
        print("SUMMARY STATISTICS")
        print("="*60)
        print(f"Total tracks: {len(df)}")
        print(f"Number of clusters: {len(df[df['vibe_cluster'] != -1]['vibe_cluster'].unique())}")
        print(f"Noise points: {(df['vibe_cluster'] == -1).sum()}")
        if silhouette_score_val is not None:
            print(f"Silhouette Score: {silhouette_score_val:.4f}")
        print()

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
