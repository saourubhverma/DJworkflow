import os
import librosa
import pandas as pd
import openl3

# Set music folder path
AUDIO_DIR = "/Users/saourubhverma/Music/Sonus Vici Backup"
CACHE_PATH = "track_analysis.csv"

# Energy tag mapping
def get_energy_tag(score):
    if score < 0.03:
        return "low"
    elif score < 0.07:
        return "medium"
    else:
        return "high"

# Set role tag based on tempo and energy
def get_set_tag(tempo, energy_score):
    if energy_score < 0.015:
        return "Openers"
    elif energy_score < 0.03 and tempo < 110:
        return "Warm-ups"
    elif energy_score < 0.07 and 110 <= tempo <= 122:
        return "Sub Peaking"
    elif energy_score >= 0.07 and tempo > 122:
        return "Peak Time"
    elif energy_score < 0.05 and tempo < 115:
        return "Cool Down"
    else:
        return "Closers"

# Assign a color to the set role tag
def get_tag_color(tag):
    color_map = {
        "Openers": "#A9A9A9",
        "Warm-ups": "#ADD8E6",
        "Sub Peaking": "#FFD700",
        "Peak Time": "#FF4500",
        "Cool Down": "#90EE90",
        "Closers": "#9370DB"
    }
    return color_map.get(tag, "#FFFFFF")

# Guess genre from filename
def detect_genre(filename):
    genres = [
        "house", "techno", "ambient", "breaks", "hiphop", "trap",
        "trance", "disco", "funk", "garage"
    ]
    filename_lower = filename.lower()
    for genre in genres:
        if genre in filename_lower:
            return genre
    return "unknown"

# Get OpenL3 embedding using correct waveform input
def get_openl3_embedding(file_path):
    try:
        y, sr = librosa.load(file_path, sr=None)
        emb, ts = openl3.get_audio_embedding(
            audio=y,
            sr=sr,
            input_repr="mel256",
            content_type="music",
            embedding_size=512
        )
        if emb is not None and len(emb) > 0:
            print(f"✅ OpenL3 success for: {os.path.basename(file_path)}")
            return emb.mean(axis=0)
        else:
            print(f"⚠️ No embedding returned for: {os.path.basename(file_path)}")
            return None
    except Exception as e:
        print(f"❌ OpenL3 failed for {os.path.basename(file_path)}: {e}")
        return None

# Analyze a single track
def analyze_track(file_path):
    try:
        y, sr = librosa.load(file_path, sr=None)
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        duration = librosa.get_duration(y=y, sr=sr)
        energy = sum(abs(y)) / len(y)
        energy_score = round(float(energy), 5)
        energy_tag = get_energy_tag(energy_score)
        set_tag = get_set_tag(tempo, energy_score)
        color = get_tag_color(set_tag)
        genre = detect_genre(os.path.basename(file_path))
        embedding = get_openl3_embedding(file_path)
        embedding_list = embedding.tolist() if embedding is not None else None

        return {
            "filename": os.path.basename(file_path),
            "tempo": round(float(tempo)),
            "duration_sec": round(float(duration), 2),
            "energy_score": energy_score,
            "energy_tag": energy_tag,
            "set_tag": set_tag,
            "set_tag_color": color,
            "genre": genre,
            "openl3_embedding": embedding_list,
            "status": "success"
        }

    except Exception as e:
        return {
            "filename": os.path.basename(file_path),
            "error": str(e),
            "status": "failed"
        }

# Load cache if it exists (only skip files with valid OpenL3 embeddings)
if os.path.exists(CACHE_PATH):
    df_cache = pd.read_csv(CACHE_PATH)
    if "openl3_embedding" not in df_cache.columns:
        df_cache["openl3_embedding"] = None
    processed_files = set(
        df_cache[(df_cache["status"] == "success") & df_cache["openl3_embedding"].notnull()]["filename"]
    )
    results = df_cache.to_dict("records")
    print(f"📁 Loaded cache: {len(processed_files)} files already processed with valid embeddings.")
else:
    results = []
    processed_files = set()
    print("📁 No existing cache found. Starting fresh.")

# Process all music files
for file in os.listdir(AUDIO_DIR):
    if file.lower().endswith((".mp3", ".wav", ".aiff", ".flac")):
        if file in processed_files:
            print(f"⏭️  Skipping {file} (already analyzed with embedding)")
            continue

        full_path = os.path.join(AUDIO_DIR, file)
        print(f"🔍 Analyzing {file}...")
        result = analyze_track(full_path)
        results.append(result)

        # Save after each file to preserve progress
        pd.DataFrame(results).to_csv(CACHE_PATH, index=False)

print("✅ All files processed. Results saved to track_analysis.csv")
