import pandas as pd
import numpy as np
import plotly.express as px
import ast
from sklearn.manifold import TSNE

# Load data
df = pd.read_csv("track_analysis_with_vibes.csv")

# Parse embedding vectors
def parse_embedding(val):
    if isinstance(val, str):
        try:
            return ast.literal_eval(val)
        except:
            return None
    return val

df["embedding_vector"] = df["openl3_embedding"].apply(parse_embedding)
df = df[df["embedding_vector"].notnull()].copy()

# Stack for t-SNE
embedding_matrix = np.stack(df["embedding_vector"].values)
tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)
X_2d = tsne.fit_transform(embedding_matrix)

# Add t-SNE coords
df["x"] = X_2d[:, 0]
df["y"] = X_2d[:, 1]

# Create hover labels
df["hover"] = df["filename"] + " | " + df["vibe_cluster"]

# Plot with Plotly
fig = px.scatter(
    df,
    x="x",
    y="y",
    color="vibe_cluster",
    hover_name="filename",
    hover_data={"vibe_cluster": True, "tempo": True, "energy_score": True, "x": False, "y": False},
    title="🎧 Interactive Vibe Map of Your DJ Library",
    width=1000,
    height=700
)

fig.update_layout(showlegend=True)
fig.write_html("vibe_map_interactive.html")
fig.show()
