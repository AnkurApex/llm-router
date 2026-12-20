"""Re-embed prompts exceeding MiniLM's 256-token limit using left truncation to keep the tail."""

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

df = pd.read_parquet("data/labeled.parquet")
m = SentenceTransformer("all-MiniLM-L6-v2")
tok = m.tokenizer
lens = np.array([
    len(x)
    for x in tok(df.prompt.astype(str).tolist(), truncation=False)["input_ids"]
])
long = np.where(lens > m.max_seq_length)[0]
print(len(long), "prompts exceed", m.max_seq_length, "tokens")

tok.truncation_side = "left"      # keep the end of the prompt
emb = np.load("data/emb_minilm.npy")
emb[long] = m.encode(
    df.prompt.iloc[long].astype(str).tolist(),
    batch_size=64,
    show_progress_bar=True,
    normalize_embeddings=True,
)
np.save("data/emb_minilm_tail.npy", emb)
print("Saved data/emb_minilm_tail.npy:", emb.shape)

