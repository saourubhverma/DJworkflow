#!/usr/bin/env python3
"""
Simple UI for manually categorizing DJ tracks into Early/Peak/Wind Down.
Run with: streamlit run scripts/categorize_tracks.py
"""

import streamlit as st
import pandas as pd
from pathlib import Path
import os

st.set_page_config(page_title="DJ Track Categorizer", layout="wide")

# Paths
DATA_PATH = "data/track_analysis_3cat.csv"
PREVIEW_DIR = "cache/previews"

# Load data
@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

def save_data(df):
    df.to_csv(DATA_PATH, index=False)
    st.cache_data.clear()

@st.cache_data
def build_preview_lookup():
    """Build a lookup dict of track stems to preview paths - only once."""
    lookup = {}
    preview_dir = Path(PREVIEW_DIR)
    
    if not preview_dir.exists():
        return lookup
    
    for preview_file in preview_dir.iterdir():
        if preview_file.is_file() and preview_file.suffix == '.wav':
            # Extract track name from preview filename
            name = preview_file.stem
            # Remove prefixes like "full_" or "intro_(0-20s)_"
            for prefix in ['full_', 'intro_(0–20s)_', 'intro_(0-20s)_']:
                if name.startswith(prefix):
                    name = name[len(prefix):]
                    break
            
            lookup[name] = str(preview_file)
    
    return lookup

def find_preview(filename, lookup):
    """Find preview using pre-built lookup."""
    if not filename:
        return None
    
    # Try exact match first
    base = Path(filename).stem
    if base in lookup:
        return lookup[base]
    
    # Try partial match
    for key, path in lookup.items():
        if base in key or key in base:
            return path
    
    return None

# Initialize session state
if 'current_index' not in st.session_state:
    st.session_state.current_index = 0

# Load data and build preview lookup
df = load_data()
preview_lookup = build_preview_lookup()

# Title
st.title("🎧 DJ Track Categorizer")
st.markdown("Categorize tracks into: **Early** / **Peak** / **Wind Down**")

# Show statistics
col1, col2, col3 = st.columns(3)
with col1:
    early_count = (df['set_tag_3cat'] == 'Early').sum()
    st.metric("Early", early_count, delta=f"Need {max(0, 100-early_count)} more")
with col2:
    peak_count = (df['set_tag_3cat'] == 'Peak').sum()
    st.metric("Peak", peak_count)
with col3:
    winddown_count = (df['set_tag_3cat'] == 'Wind Down').sum()
    st.metric("Wind Down", winddown_count)

st.markdown("---")

# FILTER: Show uncategorized OR Peak tracks only (exclude Early and Wind Down)
filtered_df = df[
    (df['set_tag_3cat'] != 'Early') &  # Never show confirmed Early
    (df['set_tag_3cat'] != 'Wind Down') &  # Don't show Wind Down
    (
        (df['set_tag_3cat'].isna()) |  # Include uncategorized
        (df['set_tag_3cat'] == '') |    # Include empty strings
        (df['set_tag_3cat'] == 'Peak')  # Include Peak (for correction)
    ) &
    (df['energy_score'] < 0.7) &  # Focus on lower energy
    (df['tempo'] < 128)  # Focus on lower BPM
].copy()

# Sort by energy score (lowest first - most likely to be Early)
filtered_df = filtered_df.sort_values('energy_score')

st.info(f"Showing {len(filtered_df)} uncategorized + Peak tracks that might be Early. Already categorized Early/Wind Down tracks excluded.")

if len(filtered_df) == 0:
    st.success("🎉 No more tracks to review in this filter! Ready to train!")
    st.balloons()
    st.info("You have enough data. Close this app and run the training script!")
    st.stop()

# Navigation
total = len(filtered_df)
st.write(f"**Track {st.session_state.current_index + 1} of {total}**")

# Reset index if out of bounds
if st.session_state.current_index >= total:
    st.session_state.current_index = 0

col1, col2 = st.columns(2)
with col1:
    if st.button("⬅️ Previous", use_container_width=True) and st.session_state.current_index > 0:
        st.session_state.current_index -= 1
        st.rerun()
with col2:
    if st.button("➡️ Next", use_container_width=True) and st.session_state.current_index < total - 1:
        st.session_state.current_index += 1
        st.rerun()

# Get current track
track = filtered_df.iloc[st.session_state.current_index]

# Display track info
st.markdown("### Track Information")
col1, col2 = st.columns(2)

with col1:
    st.write(f"**Filename:** {track.get('filename', 'N/A')}")
    st.write(f"**Genre:** {track.get('genre', 'N/A')}")
    current_cat = track.get('set_tag_3cat', 'Uncategorized')
    if pd.isna(current_cat) or current_cat == '':
        current_cat = 'Uncategorized'
    st.write(f"**Current:** {current_cat}")

with col2:
    st.write(f"**BPM:** {track.get('tempo', 'N/A'):.1f}")
    st.write(f"**Duration:** {track.get('duration_sec', 0):.0f}s")
    st.write(f"**Energy:** {track.get('energy_score', 'N/A'):.2f}")

# Preview audio
preview_path = find_preview(track.get('filename', ''), preview_lookup)
if preview_path:
    st.audio(preview_path)
else:
    st.warning("⚠️ No preview")

st.markdown("---")

# Categorization buttons
st.markdown("### Assign Category")
col1, col2, col3, col4 = st.columns(4)

with col1:
    if st.button("🌅 EARLY", use_container_width=True, type="primary"):
        df.loc[df['filename'] == track['filename'], 'set_tag_3cat'] = 'Early'
        save_data(df)
        if st.session_state.current_index >= total - 1:
            st.session_state.current_index = max(0, total - 2)
        st.rerun()

with col2:
    if st.button("🔥 PEAK", use_container_width=True):
        df.loc[df['filename'] == track['filename'], 'set_tag_3cat'] = 'Peak'
        save_data(df)
        if st.session_state.current_index >= total - 1:
            st.session_state.current_index = max(0, total - 2)
        st.rerun()

with col3:
    if st.button("🌙 WIND DOWN", use_container_width=True):
        df.loc[df['filename'] == track['filename'], 'set_tag_3cat'] = 'Wind Down'
        save_data(df)
        if st.session_state.current_index >= total - 1:
            st.session_state.current_index = max(0, total - 2)
        st.rerun()

with col4:
    if st.button("⏭️ SKIP", use_container_width=True):
        if st.session_state.current_index < total - 1:
            st.session_state.current_index += 1
        st.rerun()

st.markdown("---")
st.info("💡 Review uncategorized + Peak tracks. Early/Wind Down tracks won't reappear.")
