"""Test cost-only baselines, GSM8K-exclusion ablation, per-task routing, and RouteLLM bert sanity."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

df = pd.read_parquet("data/labeled.parquet")
X = np.load("data/emb_minilm_tail.npy")
df["delta"] = df.strong_score - df.weak_score
tr, va, te = [(df.split == s).values for s in ("train", "val", "test")]

gap = Ridge(alpha=10).fit(X[tr], df.delta.values[tr])
cst = Ridge(alpha=10).fit(X[tr], (df.strong_cost - df.weak_cost).values[tr])


def make(m):
    extra = np.clip(cst.predict(X[m]), 1e-4, None)
    g = gap.predict(X[m])
    plen = df.prompt[m].astype(str).str.len().values.astype(float)
    return {
        "yours: ridge gap/$": g / extra,
        "yours: ridge gap": g,
        "cost-only (predicted extra cost)": 1 / extra,
        "cost-only (shortest prompt first)": -plen,
    }


v, t = df[va].reset_index(drop=True), df[te].reset_index(drop=True)
sv, st = make(va), make(te)
gv = (v.eval_name == "grade-school-math").values
gt = (t.eval_name == "grade-school-math").values


def headline(name, sv_, st_, v_, t_):
    Sv, Wv = v_.strong_score.values, v_.weak_score.values
    o = np.argsort(-sv_)
    q = (np.r_[0, np.cumsum(Sv[o])] + Wv.sum() - np.r_[0, np.cumsum(Wv[o])]) / len(v_)
    r = np.argmax(q >= 0.95 * Sv.mean())
    thr = sv_[o][max(r - 1, 0)]
    strong = st_ >= thr
    S, W = t_.strong_score.values, t_.weak_score.values
    qt = np.where(strong, S, W).mean()
    ct = np.where(strong, t_.strong_cost.values, t_.weak_cost.values).mean()
    print(f"{name:36s} strong calls={strong.mean():4.0%}  quality={qt / S.mean():6.1%}  "
          f"cost={ct / t_.strong_cost.mean():4.0%} of strong-only")
    return strong


print("== ALL test rows (threshold chosen on validation) ==")
masks = {k: headline(k, sv[k], st[k], v, t) for k in st}
S, W = t.strong_score.values, t.weak_score.values
rule = ~gt
print(f"{'rule: GSM8K->Mixtral, rest->GPT-4':36s} strong calls={rule.mean():4.0%}  "
      f"quality={np.where(rule, S, W).mean() / S.mean():6.1%}  "
      f"cost={np.where(rule, t.strong_cost, t.weak_cost).mean() / t.strong_cost.mean():4.0%} of strong-only")

print("\n== WITHOUT GSM8K rows (threshold chosen on validation without GSM8K) ==")
v2, t2 = v[~gv].reset_index(drop=True), t[~gt].reset_index(drop=True)
for k in st:
    headline(k, sv[k][~gv], st[k][~gt], v2, t2)

print("\n== share sent to GPT-4 per task by 'yours: ridge gap/$' (test, n>=100) ==")
t["to_gpt4"] = masks["yours: ridge gap/$"]
tab = t.groupby("eval_name").agg(
    n=("prompt", "size"),
    to_gpt4=("to_gpt4", "mean"),
    strong_cost=("strong_cost", "mean"),
)
print(tab[tab.n >= 100].sort_values("n", ascending=False).round(4))

print("\n== RouteLLM bert sanity (test) ==")
rc = pd.read_parquet("data/routellm_bert_scores.parquet")
b = np.full(len(df), np.nan)
b[rc["row"].values] = rc["tail"].values
bt = b[te]
print("spearman(bert score, true gap), all rows:", round(spearmanr(bt, t.delta)[0], 3))
pt = pd.DataFrame({"task": t.eval_name, "bert": bt, "delta": t.delta})
m = pt.groupby("task").agg(n=("bert", "size"), bert=("bert", "mean"), delta=("delta", "mean"))
m = m[m.n >= 30]
print("across-task spearman(mean bert, mean gap):",
      round(spearmanr(m.bert, m.delta)[0], 3), "on", len(m), "tasks")
