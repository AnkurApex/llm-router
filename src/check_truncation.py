"""Check prompt token lengths, truncation rates, and unique embeddings per task."""

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

df = pd.read_parquet("data/labeled.parquet")
emb = np.load("data/emb_minilm.npy")
m = SentenceTransformer("all-MiniLM-L6-v2")
print("max_seq_length:", m.max_seq_length)

lens = np.array([
    len(x)
    for x in m.tokenizer(df.prompt.astype(str).tolist(), truncation=False)["input_ids"]
])
df["tok"] = lens
df["trunc"] = lens > m.max_seq_length
df["emb_key"] = [hash(r.round(5).tobytes()) for r in emb]

g = df.groupby("eval_name").agg(
    n=("prompt", "size"),
    median_tok=("tok", "median"),
    pct_truncated=("trunc", "mean"),
    unique_prompts=("prompt", "nunique"),
    unique_embeddings=("emb_key", "nunique"),
)
print(g.sort_values("n", ascending=False).head(15).round(2))
print("\noverall truncated:", f"{df.trunc.mean():.1%}")

p = df[df.eval_name == "grade-school-math"].prompt.iloc[0]
print("\nGSM8K prompt, first 300 chars:\n", p[:300])
print("\nGSM8K prompt, last 300 chars:\n", p[-300:])

