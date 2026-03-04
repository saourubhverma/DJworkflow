import librosa
import openl3

# Use the exact path of one of your audio files (MP3, WAV, FLAC, AIFF)
file_path = "/Users/saourubhverma/Music/Sonus Vici Backup/SEAN PAUL - GET BUSY (SENATVS Remix).wav"

try:
    # Load audio using librosa
    y, sr = librosa.load(file_path, sr=None)

    # Get OpenL3 embedding from raw waveform + sample rate
    emb, ts = openl3.get_audio_embedding(
        audio=y,
        sr=sr,
        input_repr="mel256",
        content_type="music",
        embedding_size=512
    )

    if emb is not None:
        print(f"✅ Success! Embedding shape: {emb.shape}")
    else:
        print("⚠️ No embedding returned.")

except Exception as e:
    print(f"❌ Failed: {e}")
