import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import ast

INPUT_CSV = "track_analysis_with_vibes.csv"

# Load track data
df = pd.read_csv(INPUT_CSV)

# Convert embedding from string to list
def parse_embedding(val):
    if isinstance(val, str):
        try:
            return ast.literal_eval(val)
        except:
            return None
    return val

df["embedding_vector"] = df["openl3_embedding"].apply(parse_embedding)
df = df[df["embedding_vector"].notnull()].copy()

# Stack embeddings into matrix
embedding_matrix = np.stack(df["embedding_vector"].values)

# Reduce to 2D using t-SNE
tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)
X_2d = tsne.fit_transform(embedding_matrix)

# Add coordinates to DataFrame
df["x"] = X_2d[:, 0]
df["y"] = X_2d[:, 1]

# Plot
plt.figure(figsize=(12, 8))
for vibe in df["vibe_cluster"].unique():
    sub = df[df["vibe_cluster"] == vibe]
    plt.scatter(sub["x"], sub["y"], label=vibe, alpha=0.6)

plt.title("🎧 DJ Music Library — Vibe Map")
plt.xlabel("Dimension 1")
plt.ylabel("Dimension 2")
plt.legend()
plt.tight_layout()
plt.savefig("vibe_map.png", dpi=300)
plt.show()
