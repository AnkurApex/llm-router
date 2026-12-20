"""Fair cost comparison with bootstrap CIs, validation-chosen threshold, and GSM8K Spearman check."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

df = pd.read_parquet("data/labeled.parquet")
X = np.load("data/emb_minilm.npy")
df["delta"] = df.strong_score - df.weak_score
tr, va, te = [(df.split == s).values for s in ("train", "val", "test")]

gap = Ridge(alpha=10).fit(X[tr], df.delta.values[tr])
cst = Ridge(alpha=10).fit(X[tr], (df.strong_cost - df.weak_cost).values[tr])
prior = df[tr].groupby("eval_name")["delta"].mean()
gmean = df.delta.values[tr].mean()


def make_scores(mask):
    d = df[mask]
    extra = np.clip(cst.predict(X[mask]), 1e-4, None)
    g = gap.predict(X[mask])
    p = d.eval_name.map(prior).fillna(gmean).values
    return {
        "ridge gap": g,
        "ridge gap/$": g / extra,
        "task prior": p,
        "task prior/$": p / extra,
    }


sv, st = make_scores(va), make_scores(te)
t, v = df[te].reset_index(drop=True), df[va].reset_index(drop=True)


def curve(score, S, W, sc, wc):
    o = np.argsort(-score)
    n = len(S)
    q = (np.r_[0, np.cumsum(S[o])] + W.sum() - np.r_[0, np.cumsum(W[o])]) / n
    c = (np.r_[0, np.cumsum(sc[o])] + wc.sum() - np.r_[0, np.cumsum(wc[o])]) / n
    return c, q


def stats(score, d, budget=0.001):
    S, W, sc, wc = (
        d.strong_score.values, d.weak_score.values,
        d.strong_cost.values, d.weak_cost.values,
    )
    c, q = curve(score, S, W, sc, wc)
    i = np.argsort(c)
    ok = np.where(q >= 0.95 * S.mean())[0]
    need = c[ok].min() / sc.mean() if len(ok) else np.nan
    return np.interp(budget, c[i], q[i]), need


# 1) bootstrap: quality at $0.001 and cost share for 95% quality
rng = np.random.default_rng(0)
res = {k: [] for k in st}
for _ in range(300):
    i = rng.integers(0, len(t), len(t))
    ti = t.iloc[i]
    for k in st:
        res[k].append(stats(st[k][i], ti))
res = {k: np.array(x) for k, x in res.items()}
print("== bootstrap, mean [2.5%, 97.5%] ==")
for k, x in res.items():
    for j, nm in enumerate(["quality@$0.001", "cost share for 95%"]):
        lo, hi = np.nanpercentile(x[:, j], [2.5, 97.5])
        print(f"{k:14s} {nm:20s} {np.nanmean(x[:, j]):.4f} [{lo:.4f}, {hi:.4f}]")
for a, b in [("ridge gap/$", "task prior/$"), ("ridge gap/$", "ridge gap"), ("task prior/$", "task prior")]:
    for j, nm in enumerate(["quality@$0.001", "cost share for 95%"]):
        d = res[a][:, j] - res[b][:, j]
        lo, hi = np.nanpercentile(d, [2.5, 97.5])
        print(f"diff {a} - {b:13s} {nm:20s} {np.nanmean(d):+.4f} [{lo:+.4f}, {hi:+.4f}]")

# 2) honest headline: threshold for 95% quality picked on VALIDATION, applied once to test
print("\n== threshold from validation, applied to test ==")
Sv, Wv, scv, wcv = (
    v.strong_score.values, v.weak_score.values,
    v.strong_cost.values, v.weak_cost.values,
)
St, Wt, sct, wct = (
    t.strong_score.values, t.weak_score.values,
    t.strong_cost.values, t.weak_cost.values,
)
for k in st:
    o = np.argsort(-sv[k])
    q = (np.r_[0, np.cumsum(Sv[o])] + Wv.sum() - np.r_[0, np.cumsum(Wv[o])]) / len(Sv)
    r = np.argmax(q >= 0.95 * Sv.mean())
    thr = sv[k][o][max(r - 1, 0)]
    strong = st[k] >= thr
    qt = np.where(strong, St, Wt).mean()
    ct = np.where(strong, sct, wct).mean()
    print(f"{k:14s} strong share={strong.mean():.0%}  quality={qt:.4f} "
          f"({qt / St.mean():.1%} of strong-only)  cost={ct / sct.mean():.0%} of strong-only")

# 3) why was GSM8K Spearman nan?
g = (t.eval_name == "grade-school-math").values
print("\nGSM8K test rows:", g.sum())
print("ridge gap prediction: std =", st["ridge gap"][g].std().round(4),
      " unique =", len(np.unique(st["ridge gap"][g].round(6))))
print("true gap std =", t.delta[g].std().round(4))
print("spearman ridge vs true gap:", spearmanr(st["ridge gap"][g], t.delta[g])[0])
print("spearman gap/$ vs true gap:", spearmanr(st["ridge gap/$"][g], t.delta[g])[0])

