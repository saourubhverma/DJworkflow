import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="DJMusicAI — Track Explorer",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Dark theme is default in modern Streamlit versions
st.markdown("""
    <style>
    .block-container {
        padding-top: 2rem;
    }
    </style>
""", unsafe_allow_html=True)

# Load data
@st.cache_data
def load_data():
    data_dir = Path(__file__).parent.parent / 'data'
    clean_csv = data_dir / 'track_analysis_with_vibes.clean.csv'
    fallback_csv = data_dir / 'track_analysis_with_vibes.csv'

    if clean_csv.exists():
        return pd.read_csv(clean_csv)
    else:
        return pd.read_csv(fallback_csv)

try:
    df = load_data()
except FileNotFoundError:
    st.error("Data file not found. Please ensure track_analysis_with_vibes.csv exists in the data directory.")
    st.stop()

# Sidebar title
st.sidebar.title("DJMusicAI — Track Explorer")
st.sidebar.markdown("---")

# Sidebar filters
st.sidebar.subheader("Filters")

# Vibe cluster filter
vibe_clusters = sorted(df['vibe_cluster'].unique())
selected_vibes = st.sidebar.multiselect(
    "Vibe Cluster",
    options=vibe_clusters,
    default=vibe_clusters
)

# Set tag filter
set_tags = sorted(df['set_tag'].unique())
selected_sets = st.sidebar.multiselect(
    "Set Tag",
    options=set_tags,
    default=set_tags
)

# BPM range slider
bpm_min = float(df['tempo'].min())
bpm_max = float(df['tempo'].max())
bpm_range = st.sidebar.slider(
    "BPM Range",
    min_value=bpm_min,
    max_value=bpm_max,
    value=(bpm_min, bpm_max),
    step=1.0
)

# Energy tag filter
energy_tags = sorted(df['energy_tag'].unique())
selected_energy = st.sidebar.multiselect(
    "Energy Tag",
    options=energy_tags,
    default=energy_tags
)

# Apply filters
filtered_df = df[
    (df['vibe_cluster'].isin(selected_vibes)) &
    (df['set_tag'].isin(selected_sets)) &
    (df['tempo'] >= bpm_range[0]) &
    (df['tempo'] <= bpm_range[1]) &
    (df['energy_tag'].isin(selected_energy))
].copy()

# Show track count in sidebar
st.sidebar.markdown("---")
st.sidebar.metric("Filtered Tracks", len(filtered_df), f"of {len(df)}")

# Main panel
st.title("Track Explorer")

# Display filtered track table
st.subheader(f"Tracks ({len(filtered_df)} results)")

# Select columns to display
display_columns = ['filename', 'tempo', 'energy_tag', 'set_tag', 'vibe_cluster']
available_columns = [col for col in display_columns if col in filtered_df.columns]

# Create a dataframe for display
display_df = filtered_df[available_columns].reset_index(drop=True)

# Display table
st.dataframe(
    display_df,
    use_container_width=True,
    height=400
)

# Audio player section
st.markdown("---")
st.subheader("Preview Track")

if len(filtered_df) > 0:
    selected_idx = st.selectbox(
        "Select a track to preview:",
        options=range(len(filtered_df)),
        format_func=lambda i: f"{filtered_df.iloc[i]['filename']}"
    )

    selected_track = filtered_df.iloc[selected_idx]
    preview_dir = Path(__file__).parent.parent / 'cache' / 'previews'
    preview_file = preview_dir / f"{selected_track['filename']}.mp3"

    col1, col2 = st.columns([3, 1])

    with col1:
        st.write(f"**Now Playing:** {selected_track['filename']}")
        st.write(f"Tempo: {selected_track['tempo']} BPM | Energy: {selected_track['energy_tag']} | Vibe: {selected_track['vibe_cluster']}")

    if preview_file.exists():
        with col2:
            st.audio(str(preview_file), format='audio/mp3')
    else:
        st.info(f"Preview file not found: {preview_file.name}")
else:
    st.info("No tracks match the current filters. Adjust your selections above.")

# Export section
st.markdown("---")
st.subheader("Export")

if len(filtered_df) > 0:
    csv = filtered_df.to_csv(index=False)
    st.download_button(
        label="Download Filtered List as CSV",
        data=csv,
        file_name="dj_filtered_tracks.csv",
        mime="text/csv"
    )
else:
    st.warning("No tracks to export. Adjust your filters.")

# Footer
st.markdown("---")
st.markdown("<small style='text-align: center; color: gray;'>DJMusicAI Track Explorer — Analysis & Curation Tool</small>", unsafe_allow_html=True)
