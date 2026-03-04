import pandas as pd
from pydub import AudioSegment
from pydub.playback import play
import os

# 🔧 UPDATE THIS to your actual music folder
MUSIC_FOLDER = "/Users/saourubhverma/Music/Sonus Vici Backup"

# Load analyzed data
df = pd.read_csv("track_analysis_with_vibes.csv")

# Show clusters
clusters = sorted(df["vibe_cluster"].unique())
print("Available vibe clusters:", clusters)

# Ask user for cluster
chosen = input("🎧 Enter a vibe cluster to preview (e.g., Vibe 1): ").strip()
if chosen not in clusters:
    print("❌ Cluster not found.")
    exit()

# Filter tracks from that cluster
cluster_df = df[df["vibe_cluster"] == chosen].head(5)

# Preview each one
for _, row in cluster_df.iterrows():
    filename = row["filename"]
    filepath = os.path.join(MUSIC_FOLDER, filename)
    print(f"\n🔊 Playing: {filename} | Tempo: {row['tempo']} | Energy: {round(row['energy_score'], 3)}")

    try:
        audio = AudioSegment.from_file(filepath)
        preview = audio[:20000]  # 20 seconds
        play(preview)
    except Exception as e:
        print(f"❌ Could not play {filename}: {e}")
