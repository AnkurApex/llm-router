"""Streamlit dashboard for replaying RouterBench test routing and demoing live /route."""

import random

import pandas as pd
import requests
import streamlit as st

API = "http://localhost:8000"
N_TEST = 5474          # size of the test split
STRONG = "gpt-4-1106-preview"

st.set_page_config(page_title="LLM router", layout="wide")
st.title("Trained LLM router: GPT-4 or Mixtral, decided in milliseconds")
st.caption(
    "Replay uses RouterBench's stored answers and real per-question costs. No live model calls. "
    "Left-truncated CPU routing latency: 25.4 ms median / 40.6 ms p95 on RouterBench prompts (7.8 ms embed median on short prompts)."
)

tab1, tab2, tab3 = st.tabs(["Replay test questions", "Try your own text", "Results"])

with tab1:
    n = st.slider("Random test questions to replay", 20, 1000, 300, step=20)
    if st.button("Reset counters and replay"):
        requests.post(f"{API}/reset")
        rows, bar = [], st.progress(0)
        for k, i in enumerate(random.sample(range(N_TEST), n)):
            rows.append(requests.get(f"{API}/replay/{i}").json())
            bar.progress((k + 1) / n)
        d = pd.DataFrame(rows)
        d["cum_saved_usd"] = (d.strong_only_cost_usd - d.cost_usd).cumsum()
        d["cost share of GPT-4-only"] = d.cost_usd.cumsum() / d.strong_only_cost_usd.cumsum()
        d["quality share of GPT-4-only"] = d.quality.cumsum() / d.strong_only_quality.cumsum()

        a, b, c, e = st.columns(4)
        a.metric("Sent to GPT-4", f"{(d.model == STRONG).mean():.0%}")
        b.metric("Cost vs GPT-4-only", f"{d.cost_usd.sum() / d.strong_only_cost_usd.sum():.0%}")
        c.metric("Quality vs GPT-4-only", f"{d.quality.sum() / d.strong_only_quality.sum():.1%}")
        e.metric("Dollars saved", f"${d.cum_saved_usd.iloc[-1]:.3f}")
        st.line_chart(d[["cost share of GPT-4-only", "quality share of GPT-4-only"]])
        st.subheader("Routing by task")
        by = d.groupby("task").agg(
            n=("model", "size"),
            to_gpt4=("model", lambda s: (s == STRONG).mean()),
            mean_cost_usd=("cost_usd", "mean"),
        ).sort_values("n", ascending=False)
        st.dataframe(by.head(12).style.format({"to_gpt4": "{:.0%}", "mean_cost_usd": "${:.5f}"}))
        st.caption("Early points are noisy. The lines settle as more questions are replayed.")

with tab2:
    st.warning(
        "Demo only. The router was trained on RouterBench-style prompts. "
        "A bare question can be priced differently from the same question inside RouterBench."
    )
    text = st.text_area("Question", "Write code to detect a cycle in a graph and explain why it works")
    if st.button("Route it"):
        r = requests.post(f"{API}/route", json={"prompt": text}).json()
        x, y, z = st.columns(3)
        x.metric("Chosen model", "GPT-4" if r["model"] == STRONG else "Mixtral")
        y.metric("Routing time", f'{r["routing_ms"]:.0f} ms')
        z.metric("Predicted quality gap", f'{r["predicted_quality_gap"]:+.2f}')
        st.json(r)

with tab3:
    st.image("results/final_curve.png")
    st.dataframe(pd.read_csv("results/final_table.csv"))

