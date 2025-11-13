import os
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from annoy import AnnoyIndex
import gradio as gr

# ---------- CONFIG ----------

DATA_PATH = "data/fma_metadata_features_joined.csv"  
ID_COL = "track_id"
TITLE_COL = "track_title"     
ARTIST_COL = "artist_name"        
ALBUM_COL = "album_title"    

FEATURE_PREFIXES = [
    "mfcc_",
    "chroma_cqt_",
    "spectral_",
    "rmse_",
    "zcr_",
]

# ---------- LOAD DATA ----------

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Missing {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

feature_cols = [
    c for c in df.columns if any(c.startswith(p) for p in FEATURE_PREFIXES)
]

if not feature_cols:
    raise ValueError("No feature columns found!")

X = df[feature_cols].values
X = np.nan_to_num(X, nan=0.0)

# --------- SCALE FEATURES (shared for both methods) ----------

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# --------- BUILD kNN MODEL (scikit-learn) ----------

knn = NearestNeighbors(
    n_neighbors=20,
    metric="euclidean"    
)
knn.fit(X_scaled)

# --------- BUILD ANNOY INDEX (Spotify-style ANN) ----------

f = X_scaled.shape[1] 
ann = AnnoyIndex(f, metric="euclidean") 

for idx in range(len(X_scaled)):
    ann.add_item(idx, X_scaled[idx])

ann.build(50)   

labels = []
label_to_index = {}

for idx, row in df.iterrows():
    label = f"{row[TITLE_COL]} – {row[ARTIST_COL]}"
    labels.append(label)
    label_to_index[label] = idx


# ---------- SEARCH FUNCTIONS ----------

def get_knn(idx, k=10):
    distances, indices = knn.kneighbors([X_scaled[idx]], n_neighbors=k+1)
    idxs = indices[0]
    dists = distances[0]

    # drop self 
    mask = idxs != idx
    idxs = idxs[mask][:k]
    dists = dists[mask][:k]

    return build_output_df(idxs, dists)


def get_annoy(idx, k=10):
    idxs, dists = ann.get_nns_by_item(idx, k+1, include_distances=True)

    # drop itself
    clean_idxs = []
    clean_dists = []

    for i, d in zip(idxs, dists):
        if i != idx:
            clean_idxs.append(i)
            clean_dists.append(d)
        if len(clean_idxs) == k:
            break

    return build_output_df(clean_idxs, clean_dists)


def build_output_df(idxs, dists):
    out = df.loc[idxs, [TITLE_COL, ARTIST_COL, ALBUM_COL, ID_COL]].copy()
    out["distance"] = dists
    out = out.rename(columns={
        TITLE_COL: "Song Title",
        ARTIST_COL: "Artist",
        ALBUM_COL: "Album",
        ID_COL: "Track ID",
    })
    return out.reset_index(drop=True)


def recommend(selected_label, k, method):
    if selected_label not in label_to_index:
        return pd.DataFrame()

    idx = label_to_index[selected_label]

    if method == "kNN (Sklearn)":
        return get_knn(idx, k)

    elif method == "Annoy (Spotify-style)":
        return get_annoy(idx, k)

    else:
        return pd.DataFrame()


# ---------- GRADIO UI ----------

with gr.Blocks(title="kNN vs Annoy for Song Recommendation") as demo:
    gr.Markdown("""
    # 🎵 Song Similarity Demo  
    Compare **kNN (scikit-learn)** vs **Annoy (Spotify-style)** for CTP fall 2025 project  
    """
)
    with gr.Row():
        song_dropdown = gr.Dropdown(
            label="Select Song",
            choices=labels,
            value=labels[0],
            interactive=True
        )
        k_slider = gr.Slider(
            3, 20, value=10, step=1,
            label="Number of similar songs"
        )
        method_dropdown = gr.Radio(
            ["kNN (Sklearn)", "Annoy (Spotify-style)"],
            value="kNN (Sklearn)",
            label="Similarity Method"
        )

    results = gr.Dataframe(
        headers=["Song Title", "Artist", "Album", "Track ID", "Distance"],
        label="Similar Songs"
    )

    go_btn = gr.Button("Find Similar Songs")

    go_btn.click(
        fn=recommend,
        inputs=[song_dropdown, k_slider, method_dropdown],
        outputs=results,
    )

if __name__ == "__main__":
    demo.launch()