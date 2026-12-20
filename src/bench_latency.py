"""Benchmark right-truncation, left-truncation, and short-prompt routing latency on CPU."""

import time

import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

df = pd.read_parquet("data/labeled.parquet")
prompts = df[df.split == "test"].prompt.astype(str).sample(200, random_state=1).tolist()
b = joblib.load("data/router_bundle.joblib")


def run(side):
    enc = SentenceTransformer("all-MiniLM-L6-v2")
    enc.tokenizer.truncation_side = side
    enc.encode(["warm up"])
    emb, rt = [], []
    for p in prompts:
        a = time.perf_counter()
        e = enc.encode([p], normalize_embeddings=True)
        m = time.perf_counter()
        b["gap"].predict(e)
        b["cost"].predict(e)
        z = time.perf_counter()
        emb.append(m - a)
        rt.append(z - m)
    ms = lambda x, q: np.percentile(x, q) * 1000
    print(f"{side:5s}-truncation: embed median={ms(emb, 50):.1f} ms p95={ms(emb, 95):.1f} ms | "
          f"two ridge models median={ms(rt, 50):.3f} ms")


run("right")
run("left")
short = ["What is 17 * 23?"] * 50
enc = SentenceTransformer("all-MiniLM-L6-v2")
enc.encode(["warm up"])
t = []
for p in short:
    a = time.perf_counter()
    enc.encode([p])
    t.append(time.perf_counter() - a)
print(f"short prompt embed median={np.median(t)*1000:.1f} ms")

