import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
import ast

INPUT_CSV = "track_analysis.csv"
OUTPUT_CSV = "track_analysis_with_vibes.csv"
NUM_CLUSTERS = 7

# Load track data
df = pd.read_csv(INPUT_CSV)

# Drop tracks without embeddings
df = df[df["openl3_embedding"].notnull()].copy()

# Parse embedding strings into actual lists (if needed)
def parse_embedding(val):
    if isinstance(val, str):
        try:
            return ast.literal_eval(val)
        except:
            return None
    return val

df["embedding_vector"] = df["openl3_embedding"].apply(parse_embedding)
df = df[df["embedding_vector"].notnull()]

# Stack into a 2D matrix for clustering
embedding_matrix = np.stack(df["embedding_vector"].values)

# Run KMeans clustering
kmeans = KMeans(n_clusters=NUM_CLUSTERS, random_state=42)
vibe_labels = kmeans.fit_predict(embedding_matrix)

# Assign cluster number as vibe label
df["vibe_cluster"] = [f"Vibe {i}" for i in vibe_labels]

# Save result
df.to_csv(OUTPUT_CSV, index=False)
print(f"✅ Assigned vibe clusters to {len(df)} tracks")
print(f"📁 Saved to: {OUTPUT_CSV}")

