"""Score 300 test prompts with Gemini prompt-based router and cascade baselines."""

import json
import os
import re
import time

import pandas as pd
from google import genai

MODEL = "gemini-3.5-flash-lite"   # switched from gemini-3.1-flash-lite after 500 RPD cap (502 cached calls)
N = 300
CACHE = "data/llm_baselines_cache.json"
SLEEP = 4.5                  # seconds between calls; raise it if you hit rate limits


client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
df = pd.read_parquet("data/labeled.parquet")
raw = pd.read_parquet("data/routerbench_0shot.parquet")
resp_col = "mistralai/mixtral-8x7b-chat|model_response"
df = df.merge(
    raw[["sample_id", resp_col]].drop_duplicates("sample_id"),
    on="sample_id",
    how="left",
)

t = df[df.split == "test"].sample(N, random_state=0).reset_index()
cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}

ROUTER = (
    "You are a routing system. A small, cheap model and a large, expensive model are available.\n"
    "Rate from 0 to 10 how likely the SMALL model is to answer the question below correctly "
    "(0 = certainly wrong, 10 = certainly right). Reply with only the integer.\n\n"
    "QUESTION:\n{q}"
)
JUDGE = (
    "A model answered the question below. Rate from 0 to 10 how likely the answer is correct "
    "(0 = certainly wrong, 10 = certainly right). Reply with only the integer.\n\n"
    "QUESTION:\n{q}\n\nANSWER:\n{a}"
)


def ask(key, prompt):
    if key in cache:
        return cache[key]
    for attempt in range(4):
        try:
            a = time.perf_counter()
            r = client.models.generate_content(model=MODEL, contents=prompt)
            lat = time.perf_counter() - a
            m = re.search(r"\d+", r.text or "")
            val = min(int(m.group()), 10) if m else None
            cache[key] = {"score": val, "latency": lat}
            with open(CACHE, "w") as f:
                json.dump(cache, f)
            time.sleep(SLEEP)
            return cache[key]
        except Exception as e:
            print("retry", attempt, str(e)[:120])
            time.sleep(15 * (attempt + 1))
    return {"score": None, "latency": None}


rows = []
for k, r in t.iterrows():
    q = str(r.prompt)[-1500:]
    a = str(r[resp_col])[:1500]
    pr = ask(f"router|{r.sample_id}", ROUTER.format(q=q))
    cs = ask(f"judge|{r.sample_id}", JUDGE.format(q=q, a=a))
    rows.append({
        "row": r["index"],
        "sample_id": r.sample_id,
        "router_score": pr["score"],
        "router_lat": pr["latency"],
        "judge_score": cs["score"],
        "judge_lat": cs["latency"],
    })
    if k % 25 == 0:
        print(k, "/", N, flush=True)

out = pd.DataFrame(rows)
out.to_parquet("data/llm_baselines_scores.parquet")
print(out.describe())
print(
    "failed router calls:", out.router_score.isna().sum(),
    " failed judge calls:", out.judge_score.isna().sum(),
)
print(
    "prompt-router latency: median=%.0f ms, p95=%.0f ms"
    % (out.router_lat.median() * 1000, out.router_lat.quantile(.95) * 1000)
)
print("router score counts:\n", out.router_score.value_counts().sort_index())
print("judge score counts:\n", out.judge_score.value_counts().sort_index())

