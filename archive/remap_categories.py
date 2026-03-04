#!/usr/bin/env python3
"""Remap set_tag to 3 categories: Early, Peak, Wind Down"""

import pandas as pd

# Load data
print("Loading data/track_analysis_with_vibes.csv...")
df = pd.read_csv('data/track_analysis_with_vibes.csv')
print(f"Loaded {len(df)} tracks")

# Show current distribution
print("\nCurrent set_tag distribution:")
print(df['set_tag'].value_counts())

# Define mapping from 6 categories to 3
mapping = {
    'Openers': 'Early',
    'Come Up': 'Early',
    'Sub-Peaking': 'Peak',
    'Peak Time': 'Peak',
    'Wind Down': 'Wind Down',
    'Closers': 'Wind Down',
    'Cool Down': 'Wind Down',
}

# Apply mapping
df['set_tag_3cat'] = df['set_tag'].map(mapping)

# Show new distribution
print("\nNew 3-category distribution:")
counts_3cat = df['set_tag_3cat'].value_counts()
print(counts_3cat)

# Count unmapped (tracks that need manual categorization)
unmapped = df[df['set_tag_3cat'].isna()]
print(f"\nTracks needing categorization: {len(unmapped)}")

# Show percentage distribution
print("\nPercentage breakdown:")
total_mapped = len(df) - len(unmapped)
for cat in ['Early', 'Peak', 'Wind Down']:
    count = counts_3cat.get(cat, 0)
    pct = (count / total_mapped * 100) if total_mapped > 0 else 0
    print(f"  {cat}: {count} tracks ({pct:.1f}%)")

# Save to new file
output_path = 'data/track_analysis_3cat.csv'
df.to_csv(output_path, index=False)
print(f"\n✓ Saved to {output_path}")
print("\nNext: Manually categorize the unmapped tracks, then train the classifier!")
