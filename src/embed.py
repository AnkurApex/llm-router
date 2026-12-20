"""Compute and cache all-MiniLM-L6-v2 prompt embeddings for RouterBench."""

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

df = pd.read_parquet("data/labeled.parquet")
model = SentenceTransformer("all-MiniLM-L6-v2")
emb = model.encode(
    df["prompt"].astype(str).tolist(),
    batch_size=64,
    show_progress_bar=True,
    normalize_embeddings=True,
)
np.save("data/emb_minilm.npy", emb)
print(emb.shape)

