"""Matched-cost bootstrap evaluation of Gemini prompt-router and cascade baselines on 300 test prompts."""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

PRICE_IN, PRICE_OUT = 0.25, 1.50   # Gemini 3.1 Flash-Lite paid tier ($/1M tokens: $0.25 in, $1.50 out)

df = pd.read_parquet("data/labeled.parquet")
raw = pd.read_parquet("data/routerbench_0shot.parquet")
X = np.load("data/emb_minilm_tail.npy")
df["delta"] = df.strong_score - df.weak_score
tr = (df.split == "train").values
gap = Ridge(alpha=10).fit(X[tr], df.delta.values[tr])
cst = Ridge(alpha=10).fit(X[tr], (df.strong_cost - df.weak_cost).values[tr])

ll = pd.read_parquet("data/llm_baselines_scores.parquet").reset_index(drop=True)
assert (df.sample_id.values[ll["row"].values] == ll.sample_id.values).all()
d = df.iloc[ll["row"].values].reset_index(drop=True)
resp = raw.drop_duplicates("sample_id").set_index("sample_id")["mistralai/mixtral-8x7b-chat|model_response"]
ans_len = d.sample_id.map(resp).astype(str).str.len().clip(upper=1500).values
q_len = d.prompt.astype(str).str.len().clip(upper=1500).values

S, W = d.strong_score.values, d.weak_score.values
sc, wc = d.strong_cost.values, d.weak_cost.values
Xs = X[ll["row"].values]
extra = np.clip(cst.predict(Xs), 1e-4, None)
g = gap.predict(Xs)


# estimated cost of one Gemini call (about 4 characters per token, 300-character instruction)
def call_cost(chars_in, tokens_out=3):
    return ((chars_in + 300) / 4 * PRICE_IN + tokens_out * PRICE_OUT) / 1e6


router_call = call_cost(q_len)
judge_call = call_cost(q_len + ans_len)

rs = ll.router_score.values.astype(float)
n_fail = np.isnan(rs).sum()
rs = np.where(np.isnan(rs), 0, rs)       # failed router call -> treated as "send to GPT-4"
js = ll.judge_score.values.astype(float)
js = np.where(np.isnan(js), 0, js)
print(f"failed router calls treated as GPT-4: {n_fail}")
print(f"estimated Gemini cost per query: router=${router_call.mean():.6f}, judge=${judge_call.mean():.6f}")

# did two different Gemini models score this sample? compare the first 251 prompts with the last 49
for nm, a in [("router", ll.router_score), ("judge", ll.judge_score)]:
    first, last = a.iloc[:251].dropna(), a.iloc[251:].dropna()
    print(f"{nm}: first 251 mean={first.mean():.2f}, share>=8={np.mean(first >= 8):.0%} | "
          f"last 49 mean={last.mean():.2f}, share>=8={np.mean(last >= 8):.0%}")


def pre_gen(score_low_first, idx, call):
    o = np.argsort(score_low_first[idx])               # lowest score goes to GPT-4 first
    s, w, a, b, k = S[idx][o], W[idx][o], sc[idx][o], wc[idx][o], call[idx][o]
    q = (np.r_[0, np.cumsum(s)] + w.sum() - np.r_[0, np.cumsum(w)]) / len(idx)
    c = (np.r_[0, np.cumsum(a)] + b.sum() - np.r_[0, np.cumsum(b)] + k.sum()) / len(idx)
    return c, q


def cascade(score_low_first, idx, call):
    o = np.argsort(score_low_first[idx])
    s, w, a, b, k = S[idx][o], W[idx][o], sc[idx][o], wc[idx][o], call[idx][o]
    q = (np.r_[0, np.cumsum(s)] + w.sum() - np.r_[0, np.cumsum(w)]) / len(idx)
    c = (np.r_[0, np.cumsum(a)] + b.sum() + k.sum()) / len(idx)   # Mixtral is always paid for
    return c, q


zero = np.zeros(len(d))
rng = np.random.default_rng(0)


def run(name, idx):
    j = lambda x: x + rng.random(len(x)) * 0.99        # random order inside ties
    return {
        "Ours: gap per $": pre_gen(-(g / extra), idx, zero),
        "Price only": pre_gen(-(1 / extra), idx, zero),
        "Prompt router (Gemini), judge price excluded": pre_gen(j(rs), idx, zero),
        "Prompt router (Gemini), price included": pre_gen(j(rs), idx, router_call),
        "Cascade (Gemini judge), judge price excluded": cascade(j(js), idx, zero),
        "Cascade (Gemini judge), price included": cascade(j(js), idx, judge_call),
    }[name]


names = [
    "Ours: gap per $", "Price only",
    "Prompt router (Gemini), judge price excluded",
    "Prompt router (Gemini), price included",
    "Cascade (Gemini judge), judge price excluded",
    "Cascade (Gemini judge), price included",
]
budgets = [0.35, 0.45, 0.55, 0.65]
res = {n: [] for n in names}
for _ in range(300):
    idx = rng.choice(len(d), len(d))
    for n in names:
        c, q = run(n, idx)
        c, q = c / sc[idx].mean(), q / S[idx].mean()
        i = np.argsort(c)
        res[n].append([np.interp(b, c[i], q[i], left=np.nan, right=np.nan) for b in budgets])
res = {k: np.array(v) for k, v in res.items()}

print("\n== quality as % of GPT-4-only quality at equal cost (300 prompts, bootstrap) ==")
for n in names:
    cells = []
    for j, b in enumerate(budgets):
        x = res[n][:, j]
        cells.append(
            "n/a" if np.isnan(x).mean() > .5 else
            f"{np.nanmean(x):.1%} [{np.nanpercentile(x, 2.5):.1%},{np.nanpercentile(x, 97.5):.1%}]"
        )
    print(f"{n:48s} " + " | ".join(f"{int(b*100)}%: {c}" for b, c in zip(budgets, cells)))

print("\n== ours minus each LLM baseline ==")
for n in names[2:]:
    for j, b in enumerate(budgets):
        x = res[names[0]][:, j] - res[n][:, j]
        if np.isnan(x).mean() > .5:
            continue
        print(f"vs {n:46s} cost={int(b*100)}%  {np.nanmean(x):+.1%} "
              f"[{np.nanpercentile(x, 2.5):+.1%}, {np.nanpercentile(x, 97.5):+.1%}]")

print(
    "\nlatency (median / p95, ms): ours embed+ridge 17.6+0.3 / 38 | RouteLLM bert 178 / 352 | "
    f"prompt router {ll.router_lat.median()*1000:.0f} / {ll.router_lat.quantile(.95)*1000:.0f} | "
    f"cascade judge {ll.judge_lat.median()*1000:.0f} / {ll.judge_lat.quantile(.95)*1000:.0f} (plus Mixtral generation)"
)
