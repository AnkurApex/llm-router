"""Evaluate Ridge routers (on tail embeddings) against RouteLLM bert baselines on test."""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

df = pd.read_parquet("data/labeled.parquet")
X = np.load("data/emb_minilm_tail.npy")
df["delta"] = df.strong_score - df.weak_score
tr, va, te = [(df.split == s).values for s in ("train", "val", "test")]

rc = pd.read_parquet("data/routellm_bert_scores.parquet")
rl_raw = np.full(len(df), np.nan)
rl_raw[rc["row"].values] = rc["raw"].values
rl_tail = np.full(len(df), np.nan)
rl_tail[rc["row"].values] = rc["tail"].values

gap = Ridge(alpha=10).fit(X[tr], df.delta.values[tr])
cst = Ridge(alpha=10).fit(X[tr], (df.strong_cost - df.weak_cost).values[tr])


def scores(m):
    extra = np.clip(cst.predict(X[m]), 1e-4, None)
    g = gap.predict(X[m])
    return {
        "yours: ridge gap/$": g / extra,
        "yours: ridge gap": g,
        "routellm bert (raw)": rl_raw[m],
        "routellm bert (tail)": rl_tail[m],
        "hybrid: bert tail/$": rl_tail[m] / extra,   # not RouteLLM's native method
    }


sv, st = scores(va), scores(te)
v, t = df[va].reset_index(drop=True), df[te].reset_index(drop=True)


def curves(score, d):
    S, W = d.strong_score.values, d.weak_score.values
    sc, wc = d.strong_cost.values, d.weak_cost.values
    o = np.argsort(-score)
    n = len(d)
    q = (np.r_[0, np.cumsum(S[o])] + W.sum() - np.r_[0, np.cumsum(W[o])]) / n
    c = (np.r_[0, np.cumsum(sc[o])] + wc.sum() - np.r_[0, np.cumsum(wc[o])]) / n
    return q, c


def metrics(score, d):
    q, c = curves(score, d)
    n = len(d)
    i = np.argsort(c)
    ok = np.where(q >= 0.95 * d.strong_score.mean())[0]
    share95 = c[ok].min() / d.strong_cost.mean() if len(ok) else np.nan
    return np.array([q[int(0.3 * n)], np.interp(0.001, c[i], q[i]), share95])


names = ["quality@30% calls", "quality@$0.001", "cost share for 95%"]
S_, W_ = t.strong_score.values, t.weak_score.values
rng = np.random.default_rng(0)
boot = {k: [] for k in st}
boot["random"] = []
for _ in range(200):
    i = rng.integers(0, len(t), len(t))
    ti = t.iloc[i]
    for k in st:
        boot[k].append(metrics(st[k][i], ti))
    boot["random"].append(np.array([
        W_[i].mean() + 0.3 * (S_[i].mean() - W_[i].mean()),
        np.nan,
        np.nan,
    ]))
boot = {k: np.array(x) for k, x in boot.items()}

print("== test set, bootstrap mean [2.5%, 97.5%] ==")
for k, x in boot.items():
    cells = []
    for j, nm in enumerate(names):
        if np.isnan(x[:, j]).all():
            continue
        lo, hi = np.nanpercentile(x[:, j], [2.5, 97.5])
        cells.append(f"{nm} {np.nanmean(x[:, j]):.4f} [{lo:.4f}, {hi:.4f}]")
    print(f"{k:22s} " + " | ".join(cells))

print("\n== difference: yours (gap/$) minus each baseline ==")
for k in st:
    if k == "yours: ridge gap/$":
        continue
    for j, nm in enumerate(names):
        d = boot["yours: ridge gap/$"][:, j] - boot[k][:, j]
        lo, hi = np.nanpercentile(d, [2.5, 97.5])
        print(f"vs {k:22s} {nm:20s} {np.nanmean(d):+.4f} [{lo:+.4f}, {hi:+.4f}]")

print("\n== honest headline: 95% threshold chosen on validation, applied once to test ==")
for k in st:
    Sv, Wv = v.strong_score.values, v.weak_score.values
    o = np.argsort(-sv[k])
    q = (np.r_[0, np.cumsum(Sv[o])] + Wv.sum() - np.r_[0, np.cumsum(Wv[o])]) / len(v)
    r = np.argmax(q >= 0.95 * Sv.mean())
    thr = sv[k][o][max(r - 1, 0)]
    strong = st[k] >= thr
    qt = np.where(strong, S_, W_).mean()
    ct = np.where(strong, t.strong_cost.values, t.weak_cost.values).mean()
    print(
        f"{k:22s} strong calls={strong.mean():.0%}  quality={qt / S_.mean():.1%} of strong-only"
        f"  cost={ct / t.strong_cost.mean():.0%} of strong-only"
    )

