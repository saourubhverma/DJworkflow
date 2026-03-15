import os
import glob
import pandas as pd
import streamlit as st

st.set_page_config(page_title="DJMusicAI MVP", layout="wide")
st.title("DJMusicAI - Streamlit MVP")

@st.cache_data(show_spinner=False)
def load_data():
    candidates = [
        "data/track_analysis_with_vibes.clean.csv",
        "data/track_analysis_with_vibes.csv",
    ]
    for path in candidates:
        if os.path.exists(path):
            df = pd.read_csv(path)
            return df, path
    return pd.DataFrame(), None


def coerce_float(series, default_min=None, default_max=None):
    s = pd.to_numeric(series, errors="coerce")
    if default_min is not None:
        s = s.fillna(default_min)
    if default_max is not None:
        s = s.fillna(default_max)
    return s


def find_preview_path(row):
    p = row.get("preview_path")
    if isinstance(p, str) and len(p) > 0 and os.path.exists(p):
        return p
    track_id = row.get("track_id")
    if isinstance(track_id, str) and len(track_id) > 0:
        matches = glob.glob(os.path.join("cache/previews", f"{track_id}.*"))
        if matches:
            return matches[0]
    return None


df, used_path = load_data()
if df.empty:
    st.warning("No data found. Place CSV at data/track_analysis_with_vibes.csv")
    st.stop()

st.sidebar.header("Filters")

# vibe_cluster filter
vibe_values = ["All"] + sorted([v for v in df.get("vibe_cluster", pd.Series(dtype=str)).astype(str).dropna().unique() if v and v != "nan"])
vc_sel = st.sidebar.selectbox("Vibe cluster", vibe_values, index=0)

# set_tag filter
set_values = ["All"] + sorted([v for v in df.get("set_tag", pd.Series(dtype=str)).astype(str).dropna().unique() if v and v != "nan"])
st_sel = st.sidebar.selectbox("Set tag", set_values, index=0)

# energy_tag filter
energy_tag_values = ["All"] + sorted([v for v in df.get("energy_tag", pd.Series(dtype=str)).astype(str).dropna().unique() if v and v != "nan"])
et_sel = st.sidebar.selectbox("Energy tag", energy_tag_values, index=0)

# BPM and energy sliders
bpm_series = coerce_float(df.get("bpm", pd.Series(dtype=float)))
energy_series = coerce_float(df.get("energy", pd.Series(dtype=float)))

bpm_min = int(max(0, pd.to_numeric(bpm_series, errors="coerce").min() if len(bpm_series) else 0))
bpm_max = int(pd.to_numeric(bpm_series, errors="coerce").max() if len(bpm_series) else 200)

energy_min = 0.0
energy_max = 1.0

bpm_range = st.sidebar.slider("BPM range", min_value=bpm_min, max_value=bpm_max, value=(bpm_min, bpm_max))
energy_range = st.sidebar.slider("Energy range", min_value=0.0, max_value=1.0, value=(0.0, 1.0))

# Apply filters
flt = df.copy()
if vc_sel != "All" and "vibe_cluster" in flt.columns:
    flt = flt[flt["vibe_cluster"].astype(str) == vc_sel]
if st_sel != "All" and "set_tag" in flt.columns:
    flt = flt[flt["set_tag"].astype(str) == st_sel]
if et_sel != "All" and "energy_tag" in flt.columns:
    flt = flt[flt["energy_tag"].astype(str) == et_sel]
if "bpm" in flt.columns:
    s = coerce_float(flt["bpm"])
    flt = flt[(s >= bpm_range[0]) & (s <= bpm_range[1])]
if "energy" in flt.columns:
    s = coerce_float(flt["energy"])
    flt = flt[(s >= energy_range[0]) & (s <= energy_range[1])]

st.caption(f"Source: {used_path}")
st.subheader(f"Filtered tracks: {len(flt)}")

cols_to_show = [c for c in ["track_id","artist","title","bpm","energy","set_tag","vibe_cluster","energy_tag"] if c in flt.columns]
st.dataframe(flt[cols_to_show].head(200), use_container_width=True)

st.subheader("Previews")
max_preview = st.slider("Max previews to show", 0, 50, 10)
shown = 0
for _, row in flt.head(200).iterrows():
    if shown >= max_preview:
        break
    p = find_preview_path(row)
    if not p:
        continue
    st.write(f"{row.get('artist','')} - {row.get('title','')}  (BPM: {row.get('bpm','?')}  Energy: {row.get('energy','?')})")
    try:
        with open(p, 'rb') as f:
            st.audio(f.read())
        shown += 1
    except Exception as e:
        st.caption(f"Cannot load preview: {p} ({e})")

st.success("Done.")