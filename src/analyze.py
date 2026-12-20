"""Bootstrap CIs, within-task Spearman correlation, and group breakdown for router models."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

df = pd.read_parquet("data/labeled.parquet")
X = np.load("data/emb_minilm.npy")
df["delta"] = df.strong_score - df.weak_score
tr = (df.split == "train").values
te = (df.split == "test").values


def feats(d):
    p = d.prompt.astype(str)
    return np.log1p(np.c_[
        p.str.len(), p.str.split().str.len(), p.str.count(r"\d"),
        p.str.count(r"\?"), p.str.count("\n"),
        p.str.contains(r"def |class |import |```", regex=True).astype(int)])


XF = np.hstack([X, feats(df)])
y = df["delta"].values

ridge = Ridge(alpha=10).fit(X[tr], y[tr])
hgb = HistGradientBoostingRegressor(
    max_iter=300, learning_rate=0.05, max_depth=6,
    l2_regularization=1.0, random_state=0,
).fit(XF[tr], y[tr])
prior = df[tr].groupby("eval_name")["delta"].mean()

t = df[te].reset_index(drop=True)
S, W = t.strong_score.values, t.weak_score.values
scores = {
    "ridge": ridge.predict(X[te]),
    "hgb": hgb.predict(XF[te]),
    "task prior (diag)": t.eval_name.map(prior).fillna(y[tr].mean()).values,
}


def metrics(score, S, W):
    o = np.argsort(-score)
    cs = np.r_[0, np.cumsum(S[o])]
    cw = np.r_[0, np.cumsum(W[o])]
    n = len(S)
    q = (cs + (cw[-1] - cw)) / n
    return q[int(0.3 * n)], q.mean()


# 1) bootstrap confidence intervals
rng = np.random.default_rng(0)
B = 300
res = {k: [] for k in list(scores) + ["random"]}
for _ in range(B):
    i = rng.integers(0, len(t), len(t))
    s, w = S[i], W[i]
    for k, sc in scores.items():
        res[k].append(metrics(sc[i], s, w))
    res["random"].append((w.mean() + 0.3 * (s.mean() - w.mean()), (s.mean() + w.mean()) / 2))
res = {k: np.array(v) for k, v in res.items()}
print("== bootstrap (mean [2.5%, 97.5%]) ==")
for k, v in res.items():
    for j, nm in enumerate(["q@30%", "area"]):
        lo, hi = np.percentile(v[:, j], [2.5, 97.5])
        print(f"{k:18s} {nm:6s} {v[:, j].mean():.4f} [{lo:.4f}, {hi:.4f}]")
for a, b in [("hgb", "ridge"), ("hgb", "task prior (diag)"), ("ridge", "task prior (diag)")]:
    for j, nm in enumerate(["q@30%", "area"]):
        d = res[a][:, j] - res[b][:, j]
        lo, hi = np.percentile(d, [2.5, 97.5])
        print(f"diff {a} - {b:18s} {nm:6s} {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")

# 2) within-task ranking signal (Spearman of predicted vs true gap)
print("\n== within-task Spearman (hgb), tasks with >=150 test rows ==")
t["p_hgb"] = scores["hgb"]
for name, g in t.groupby("eval_name"):
    if len(g) >= 150:
        r = spearmanr(g.p_hgb, g.strong_score - g.weak_score)[0]
        print(f"{name:34s} n={len(g):5d}  rho={r:+.3f}")


# 3) group breakdown at 30% GPT-4 calls
def group(n):
    if "mbpp" in n or "code" in n:
        return "code"
    if any(k in n for k in ["math", "gsm", "arithmetic", "remainder"]):
        return "math"
    return "general"


t["group"] = t.eval_name.map(group)
print("\nmath tasks:", sorted(t[t.group == "math"].eval_name.unique())[:12])
print("code tasks:", sorted(t[t.group == "code"].eval_name.unique())[:12])
strong = t.p_hgb.values >= np.quantile(t.p_hgb.values, 0.70)
t["strong"] = strong
t["routed"] = np.where(strong, t.strong_score, t.weak_score)
print("\n== at 30% GPT-4 calls (hgb) ==")
print(t.groupby("group").agg(
    n=("prompt", "size"),
    strong_share=("strong", "mean"),
    routed=("routed", "mean"),
    strong_only=("strong_score", "mean"),
    weak_only=("weak_score", "mean"),
).round(3))

