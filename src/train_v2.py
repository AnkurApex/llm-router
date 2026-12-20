"""Compare Ridge, kNN, HistGradientBoosting, LogReg v1, and a task-prior diagnostic on quality-gap prediction."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor

df = pd.read_parquet("data/labeled.parquet")
X = np.load("data/emb_minilm.npy")
df["delta"] = df.strong_score - df.weak_score
tr, va, te = [(df.split == s).values for s in ("train", "val", "test")]


def feats(d):
    p = d.prompt.astype(str)
    return np.log1p(np.c_[
        p.str.len(), p.str.split().str.len(), p.str.count(r"\d"),
        p.str.count(r"\?"), p.str.count("\n"),
        p.str.contains(r"def |class |import |```", regex=True).astype(int)])


XF = np.hstack([X, feats(df)])
y = df["delta"].values


def curve(score, S, W):
    o = np.argsort(-score)                  # highest predicted gap -> strong first
    cs = np.r_[0, np.cumsum(S[o])]
    cw = np.r_[0, np.cumsum(W[o])]
    n = len(S)
    q = (cs + (cw[-1] - cw)) / n
    return np.arange(n + 1) / n, q


def summarize(score, mask):
    S = df.strong_score.values[mask]
    W = df.weak_score.values[mask]
    sh, q = curve(score, S, W)
    return dict(q30=q[int(0.3 * len(S))], area=q.mean(),
                share95=sh[np.argmax(q >= 0.95 * S.mean())]), (sh, q)


results = {}   # name -> (val metrics, test metrics, test curve)


def run(name, model, Xm):
    model.fit(Xm[tr], y[tr])
    v, _ = summarize(model.predict(Xm[va]), va)
    t, c = summarize(model.predict(Xm[te]), te)
    results[name] = (v, t, c)
    print(f"{name:22s} val area={v['area']:.4f} | test q30={t['q30']:.4f} "
          f"area={t['area']:.4f} share95={t['share95']:.0%}")
    return v["area"]


# choose each family's setting on VALIDATION area only
best = {}
for a in [1, 10, 100]:
    best[("ridge", a)] = run(f"ridge a={a}", Ridge(alpha=a), X)
for k in [10, 30, 100]:
    best[("knn", k)] = run(
        f"knn k={k}",
        KNeighborsRegressor(n_neighbors=k, metric="cosine", weights="distance",
                            algorithm="brute"),
        X,
    )
run(
    "hgb emb+features",
    HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_depth=6, l2_regularization=1.0,
        random_state=0),
    XF,
)

# v1 logistic for comparison (score = P(weak is enough), flipped)
lr = LogisticRegression(C=0.1, max_iter=2000).fit(X[tr], df.label_enough.values[tr])
v, _ = summarize(-lr.predict_proba(X[va])[:, 1], va)
t, c = summarize(-lr.predict_proba(X[te])[:, 1], te)
results["logreg v1"] = (v, t, c)
print(f"{'logreg v1':22s} val area={v['area']:.4f} | test q30={t['q30']:.4f} "
      f"area={t['area']:.4f} share95={t['share95']:.0%}")

# DIAGNOSTIC ONLY: task-name prior (task name is unknown at inference)
prior = df[tr].groupby("eval_name")["delta"].mean()
score = df.loc[te, "eval_name"].map(prior).fillna(y[tr].mean()).values
t, c = summarize(score, te)
results["task prior (diag)"] = (None, t, c)
print(f"{'task prior (diag)':22s} {'':20s}| test q30={t['q30']:.4f} "
      f"area={t['area']:.4f} share95={t['share95']:.0%}")

# plot
S = df.strong_score.values[te]
W = df.weak_score.values[te]
plt.figure(figsize=(8, 5.5))
for name, (_, _, (sh, q)) in results.items():
    if name.startswith(("ridge a=", "knn k=")):
        continue
    plt.plot(sh, q, label=name)
sh = np.linspace(0, 1, 101)
plt.plot(sh, W.mean() + sh * (S.mean() - W.mean()), "k--", label="random")
plt.axhline(S.mean(), color="gray", ls=":")
plt.xlabel("share of calls sent to GPT-4")
plt.ylabel("mean quality")
plt.legend(fontsize=8)
plt.grid(alpha=.3)
plt.savefig("results/curve_v2.png", dpi=150, bbox_inches="tight")

