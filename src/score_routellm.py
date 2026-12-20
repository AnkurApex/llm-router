"""Score val and test prompts with RouteLLM's pretrained bert router (raw and tail)."""

import os
import time

# RouteLLM's routers.py eagerly instantiates OpenAI() on import; bert does not call OpenAI.
os.environ.setdefault("OPENAI_API_KEY", "dummy-not-used")

import numpy as np
import pandas as pd
from routellm.controller import Controller

df = pd.read_parquet("data/labeled.parquet")
ctl = Controller(
    routers=["bert"],
    strong_model="gpt-4-1106-preview",
    weak_model="mistralai/mixtral-8x7b-instruct-v0.1",
)
bert = ctl.routers["bert"]

rows = np.where(df.split.isin(["val", "test"]))[0]
out, lat = [], []
for k, i in enumerate(rows):
    p = str(df.prompt.iloc[i])
    a = time.perf_counter()
    raw = bert.calculate_strong_win_rate(p)
    lat.append(time.perf_counter() - a)
    tail = bert.calculate_strong_win_rate(p[-1500:])
    out.append((i, df.split.iloc[i], raw, tail))
    if k % 500 == 0:
        print(k, "/", len(rows), flush=True)
        pd.DataFrame(out, columns=["row", "split", "raw", "tail"]).to_parquet(
            "data/routellm_bert_scores.parquet"
        )

res = pd.DataFrame(out, columns=["row", "split", "raw", "tail"])
res.to_parquet("data/routellm_bert_scores.parquet")
print(res.describe())
print(
    f"bert latency per query: median={np.median(lat)*1000:.1f} ms, "
    f"p95={np.percentile(lat, 95)*1000:.1f} ms (CPU)"
)

