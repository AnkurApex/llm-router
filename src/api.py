"""FastAPI service for live routing (/route) and RouterBench test replay (/replay/{i}, /stats, /reset)."""

import time

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

STRONG, WEAK = "gpt-4-1106-preview", "mistralai/mixtral-8x7b-chat"
b = joblib.load("data/router_bundle.joblib")
gap, cst, THR = b["gap"], b["cost"], b["threshold"]
enc = SentenceTransformer("all-MiniLM-L6-v2")
enc.tokenizer.truncation_side = "left"
enc.encode(["warm up"], normalize_embeddings=True)

df = pd.read_parquet("data/labeled.parquet")
X = np.load("data/emb_minilm_tail.npy")
raw = pd.read_parquet("data/routerbench_0shot.parquet")
cols = ["sample_id", f"{STRONG}|model_response", f"{WEAK}|model_response"]
te_idx = np.where(df.split == "test")[0]
test = df.iloc[te_idx].merge(
    raw[cols].drop_duplicates("sample_id"),
    on="sample_id",
    how="left",
).reset_index(drop=True)

app = FastAPI(title="LLM router")
stats = dict(
    n=0, strong=0, est_saved=0.0,
    replay_n=0, cost_routed=0.0, cost_strong_only=0.0,
    quality_routed=0.0, quality_strong_only=0.0,
)


class Req(BaseModel):
    prompt: str


def decide(e):
    g = float(gap.predict(e)[0])
    extra = max(float(cst.predict(e)[0]), 1e-4)
    return g / extra, g, extra


@app.post("/route")
def route(r: Req):
    t0 = time.perf_counter()
    e = enc.encode([r.prompt], normalize_embeddings=True)
    score, g, extra = decide(e)
    use_strong = score >= THR
    stats["n"] += 1
    stats["strong"] += int(use_strong)
    if not use_strong:
        stats["est_saved"] += extra           # estimated dollars saved vs always using the strong model
    return {
        "model": STRONG if use_strong else WEAK,
        "score": score,
        "threshold": THR,
        "predicted_quality_gap": g,
        "predicted_extra_cost_usd": extra,
        "routing_ms": (time.perf_counter() - t0) * 1000,
        "note": "decision only; no model was called",
    }


@app.get("/replay/{i}")
def replay(i: int):
    if not 0 <= i < len(test):
        raise HTTPException(404, f"index must be 0..{len(test) - 1}")
    r = test.iloc[i]
    score, g, extra = decide(X[te_idx[i]][None, :])
    use_strong = score >= THR
    model = STRONG if use_strong else WEAK
    cost = r.strong_cost if use_strong else r.weak_cost
    q = r.strong_score if use_strong else r.weak_score
    s = stats
    s["replay_n"] += 1
    s["cost_routed"] += cost
    s["cost_strong_only"] += r.strong_cost
    s["quality_routed"] += q
    s["quality_strong_only"] += r.strong_score
    return {
        "index": i,
        "task": r.eval_name,
        "model": model,
        "score": score,
        "answer": r[f"{model}|model_response"],
        "cost_usd": cost,
        "quality": q,
        "strong_only_cost_usd": r.strong_cost,
        "strong_only_quality": r.strong_score,
        "running_cost_saved_usd": s["cost_strong_only"] - s["cost_routed"],
    }


@app.get("/stats")
def get_stats():
    s = dict(stats)
    if s["replay_n"]:
        s["replay_cost_share_of_strong_only"] = s["cost_routed"] / s["cost_strong_only"]
        s["replay_quality_share_of_strong_only"] = s["quality_routed"] / s["quality_strong_only"]
    return s


@app.post("/reset")
def reset():
    for k in stats:
        stats[k] = 0 if k in ("n", "strong", "replay_n") else 0.0
    return stats

