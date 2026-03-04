# Track Analysis Schema

## Source File
`track_analysis_with_vibes.csv` — the single source of truth for all analyzed tracks.

## Column Definitions

### Core Metadata
| Column | Type | Description |
|--------|------|-------------|
| `filename` | string | Relative path to the audio file in `audio/` |
| `tempo` | float | BPM detected by librosa beat tracker |
| `duration_sec` | float | Track length in seconds |

### Energy Analysis
| Column | Type | Description |
|--------|------|-------------|
| `energy_score` | float (0–1) | RMS-derived energy level |
| `energy_tag` | string | Categorical energy level |

#### Energy Thresholds
| Tag | Score Range | Description |
|-----|------------|-------------|
| `low` | 0.00 – 0.33 | Ambient, downtempo, minimal energy |
| `mid` | 0.34 – 0.66 | Moderate groove, building energy |
| `high` | 0.67 – 1.00 | Peak energy, driving rhythms |

### DJ Set Positioning
| Column | Type | Description |
|--------|------|-------------|
| `set_tag` | string | DJ set position category |
| `set_tag_color` | string | Hex color for visualization |

#### Set Tag Definitions
| Tag | Musical Meaning | Typical Characteristics |
|-----|----------------|----------------------|
| `opener` | Warm-up track, sets the mood | Low-mid energy, slower BPM, atmospheric |
| `build` | Transitioning toward peak energy | Rising energy, mid-tempo to uptempo |
| `peak` | Main room / peak hour energy | High energy, driving BPM, maximum impact |
| `cooldown` | Easing down from peak | Declining energy, melodic elements |
| `closer` | Final track(s), winding down the set | Low energy, emotional, memorable |

### Embeddings & Clustering
| Column | Type | Description |
|--------|------|-------------|
| `openl3_embedding` / `embedding_vector` | serialized list or .npy path | 512-dimensional OpenL3 embedding |
| `vibe_cluster` | integer | Cluster ID from HDBSCAN; `-1` = noise/unclustered |

### Optional Fields
| Column | Type | Description |
|--------|------|-------------|
| `genre` | string | Manually tagged or inferred genre label |
| `status` | string | QC field: `ok`, `missing_preview`, `low_confidence`, etc. |

## Vibe Cluster Naming Convention
Clusters are integer-indexed starting from 0. Cluster `-1` represents noise points that did not fit any cluster. Cluster names can be assigned manually based on listening to representative tracks from each cluster.

## Notes
- Embeddings were generated using OpenL3 (music content mode, mel256, 512-dim)
- Clustering was performed using HDBSCAN with default parameters
- UMAP was used for 2D visualization only, not for clustering
- Energy scores are derived from RMS energy normalized to 0–1 range
