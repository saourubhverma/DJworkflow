import streamlit as st
import pandas as pd
import numpy as np
import ast
import os
from sklearn.manifold import TSNE
import plotly.express as px
from pydub import AudioSegment

# Paths
MUSIC_FOLDER = "/Users/saourubhverma/Music/Sonus Vici Backup"
CSV_FILE = "track_analysis_with_vibes.csv"
PREVIEW_FOLDER = "cache_previews"

# Ensure preview cache folder exists
os.makedirs(PREVIEW_FOLDER, exist_ok=True)

# Load data
@st.cache_data
def load_data():
    df = pd.read_csv(CSV_FILE)
    df["embedding_vector"] = df["openl3_embedding"].apply(ast.literal_eval)
    df = df[df["embedding_vector"].notnull()]
    return df

df = load_data()

# Generate or load t-SNE
@st.cache_data
def compute_tsne(df):
    X = np.stack(df["embedding_vector"].values)
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)
    X_2d = tsne.fit_transform(X)
    df["x"] = X_2d[:, 0]
    df["y"] = X_2d[:, 1]
    return df

df = compute_tsne(df)

# Sidebar filter
vibes = sorted(df["vibe_cluster"].unique())
chosen_vibe = st.sidebar.selectbox("🎛️ Filter by Vibe Cluster", ["All"] + vibes)

if chosen_vibe != "All":
    filtered_df = df[df["vibe_cluster"] == chosen_vibe]
else:
    filtered_df = df

# Map plot
st.title("🎧 Visual Vibe Map")
st.markdown("Click a dot or choose a track to preview")

fig = px.scatter(
    filtered_df,
    x="x",
    y="y",
    color="vibe_cluster",
    hover_name="filename",
    hover_data={"tempo": True, "energy_score": True}
)

click_event = st.plotly_chart(fig, use_container_width=True)

# Track selection fallback
if "clicked_filename" not in st.session_state:
    st.session_state.clicked_filename = None

selected_file = st.selectbox("🔍 Or select a track manually:", filtered_df["filename"].tolist())
if selected_file:
    st.session_state.clicked_filename = selected_file

# Playback section
if st.session_state.clicked_filename:
    st.markdown(f"### 🔊 Now playing: `{st.session_state.clicked_filename}`")
    full_play = st.checkbox("▶️ Play full track?", value=False)

    file_path = os.path.join(MUSIC_FOLDER, st.session_state.clicked_filename)

    # Set preview file path
    preview_file = os.path.join(PREVIEW_FOLDER, f"{'full_' if full_play else 'short_'}{st.session_state.clicked_filename}.wav")

    # Generate and cache if not exists
    if not os.path.exists(preview_file):
        try:
            audio = AudioSegment.from_file(file_path)
            preview = audio if full_play else audio[:20000]  # First 20s
            preview.export(preview_file, format="wav")
        except Exception as e:
            st.error(f"Failed to generate preview: {e}")
            preview_file = None

    if preview_file and os.path.exists(preview_file):
        audio_file = open(preview_file, "rb")
        st.audio(audio_file.read(), format="audio/wav")
