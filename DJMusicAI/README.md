## DJMusicAI

Unified DJ AI system combining analysis, clustering, classification, and export utilities. This project integrates prior analysis scripts with a `dj_categorizer` classifier, without regenerating embeddings or recalculating features.

### Folder structure
- `data/`: Canonical CSVs, schema, seeds
- `audio/`: Local audio files (gitignored)
- `cache/`: Pre-rendered previews and waveforms (gitignored)
- `embeddings/`: Precomputed embeddings (do not recompute)
- `models/`: Trained classifier artifacts
- `notebooks/`: Analysis notebooks
- `ui_mvp/`: Streamlit UI prototype
- `export/`: Playlists and reports
- `scripts/`: All CLI scripts (analysis, classifier, utils)
- `archive/`: Archived legacy files

### Quickstart

1. Install dependencies:
```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

2. Repair and validate CSV:
```bash
python scripts/repair_csv.py --input data/track_analysis_with_vibes.csv \
  --output data/track_analysis_with_vibes.clean.csv \
  --report export/reports/csv_qc.csv
```

3. Train classifier (uses existing embeddings):
```bash
python scripts/train_classifier.py --output-dir models/ --test-size 0.2 --min-trust 0.6
```

4. Predict set tags for new/unlabeled rows:
```bash
python scripts/predict_tags.py --data data/track_analysis_with_vibes.clean.csv \
  --model-dir models/set_tag_classifier-YYYYMMDD_HHMMSS \
  --output export/reports/predictions.csv --only-uncategorized
```

5. Evaluate clusters and export playlists:
```bash
python scripts/eval_clusters.py --data data/track_analysis_with_vibes.clean.csv
python scripts/export_playlists.py --data data/track_analysis_with_vibes.clean.csv \
  --out export/playlists/ --format m3u,csv --filter peak:energy>0.7:125-132
```

### Workflow
- Feature extraction (existing, no recompute)
- Embedding and clustering (existing OpenL3 + UMAP + HDBSCAN)
- Supervised classification of `set_tag` from embeddings and metadata
- Prediction and curation
- Export reports and playlists

See `data/schema.md` for column definitions.
