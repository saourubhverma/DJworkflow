# vibe_auto_sampler_with_waveforms_and_sequential_play.py

import streamlit as st
import pandas as pd
import numpy as np
import ast
import os
import random
from pydub import AudioSegment
import librosa
import librosa.display
import matplotlib.pyplot as plt

# Paths
MUSIC_FOLDER = "/Users/saourubhverma/Music/Sonus Vici Backup"
CSV_FILE = "track_analysis_with_vibes.csv"
PREVIEW_FOLDER = "cache_previews"
WAVEFORM_FOLDER = "cache_waveforms"
SESSION_FILE = "sampled_tracks_session.json"

os.makedirs(PREVIEW_FOLDER, exist_ok=True)
os.makedirs(WAVEFORM_FOLDER, exist_ok=True)

# Load data
@st.cache_data
def load_data():
    df = pd.read_csv(CSV_FILE)
    df["embedding_vector"] = df["openl3_embedding"].apply(ast.literal_eval)
    df = df[df["embedding_vector"].notnull()]
    return df

df = load_data()

# Define color palette for moods
MOOD_COLORS = {
    "happy": "#ffe066",
    "chill": "#70d6ff",
    "dark": "#4b4b4b",
    "aggressive": "#ff6b6b",
    "uplifting": "#b2f7ef",
    "romantic": "#fcb0b3",
    "mysterious": "#a29bfe",
    "party": "#f15bb5",
    "melancholy": "#9e9d89"
}

# Sidebar
st.sidebar.title("🔧 Settings")
section_choice = st.sidebar.selectbox(
    "Preview section of track:",
    ["Intro (0–30s)", "Middle", "Drop (final 30s)"]
)
reshuffle = st.sidebar.button("🔀 Reshuffle Tracks")

st.title("🔊 Auto Sampler by Vibe")
st.markdown("Waveforms + previews for each vibe cluster. Scroll to listen or preview.")

# Store sampled tracks to avoid repetition
if "sampled_tracks" not in st.session_state or reshuffle:
    st.session_state.sampled_tracks = {}

def get_preview_slice(audio, section):
    if section == "Intro (0–30s)":
        return audio[:30000]
    elif section == "Middle":
        start = len(audio) // 3
        end = start + 30000
        return audio[start:end]
    elif section == "Drop (final 30s)":
        return audio[-30000:]
    return audio[:30000]  # default

def generate_waveform_image(audio_path, filename):
    waveform_img_path = os.path.join(WAVEFORM_FOLDER, f"{filename}.png")
    if os.path.exists(waveform_img_path):
        return waveform_img_path
    try:
        y, sr = librosa.load(audio_path, sr=None, mono=True)
        plt.figure(figsize=(6, 1.5))
        plt.axis("off")
        librosa.display.waveshow(y, sr=sr, color="black")
        plt.tight_layout()
        plt.savefig(waveform_img_path, bbox_inches="tight", pad_inches=0)
        plt.close()
        return waveform_img_path
    except Exception as e:
        st.warning(f"⚠️ Waveform failed for {filename}: {e}")
        return None

unique_vibes = sorted(df["vibe_cluster"].unique())

for vibe in unique_vibes:
    vibe_df = df[df["vibe_cluster"] == vibe]
    if len(vibe_df) == 0:
        continue

    available_files = list(vibe_df["filename"].values)

    if vibe not in st.session_state.sampled_tracks or reshuffle:
        st.session_state.sampled_tracks[vibe] = random.sample(
            available_files, min(10, len(available_files))
        )

    with st.expander(f"🎧 Vibe {vibe} — Track Preview"):
        for filename in st.session_state.sampled_tracks[vibe]:
            filepath = os.path.join(MUSIC_FOLDER, filename)
            preview_key = f"{section_choice.replace(' ', '_').lower()}_{filename}"
            preview_file = os.path.join(PREVIEW_FOLDER, f"{preview_key}.wav")
            waveform_img = os.path.join(WAVEFORM_FOLDER, f"{filename}.png")

            if not os.path.exists(preview_file):
                try:
                    audio = AudioSegment.from_file(filepath)
                    preview = get_preview_slice(audio, section_choice)
                    preview.export(preview_file, format="wav")
                except Exception as e:
                    st.error(f"⚠️ Error processing {filename}: {e}")
                    continue

            st.markdown(f"**{filename}**")
            if waveform_img and os.path.exists(waveform_img):
                st.image(waveform_img, use_container_width=True)
            else:
                generate_waveform_image(filepath, filename)
                if os.path.exists(waveform_img):
                    st.image(waveform_img, use_container_width=True)

            # Show parameters under waveform
            track_row = vibe_df[vibe_df["filename"] == filename]
            if not track_row.empty:
                energy = round(float(track_row["energy"].values[0]), 2) if "energy" in track_row else "N/A"
                tempo = round(float(track_row["tempo"].values[0]), 2) if "tempo" in track_row else "N/A"
                mood = track_row["mood"].values[0] if "mood" in track_row else "N/A"
                genre = track_row["genre"].values[0] if "genre" in track_row else "N/A"
                mood_color = MOOD_COLORS.get(str(mood).lower(), "#dddddd")

                st.markdown(
                    f"<div style='padding:4px;border-radius:5px;background-color:{mood_color}'>"
                    f"<strong>Mood:</strong> {mood} &nbsp;&nbsp; | &nbsp;&nbsp; "
                    f"<strong>Energy:</strong> {energy} &nbsp;&nbsp; | &nbsp;&nbsp; "
                    f"<strong>Tempo:</strong> {tempo} &nbsp;&nbsp; | &nbsp;&nbsp; "
                    f"<strong>Genre:</strong> {genre}"
                    f"</div>", unsafe_allow_html=True
                )

            with st.expander("▶️ Preview Track"):
                with open(preview_file, "rb") as f:
                    st.audio(f.read(), format="audio/wav")
