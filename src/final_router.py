"""Freeze Ridge router, tune threshold on val, compare cost-aware routing, and measure latency."""

import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import Ridge

df = pd.read_parquet("data/labeled.parquet")
X = np.load("data/emb_minilm.npy")
df["delta"] = df.strong_score - df.weak_score
tr, va, te = [(df.split == s).values for s in ("train", "val", "test")]

# 0) data check on GSM8K
g = df[(df.eval_name == "grade-school-math") & te]
print("GSM8K test: gap values\n", g.delta.round(2).value_counts().head(6))
print("GSM8K mean score strong/weak:", round(g.strong_score.mean(), 3), round(g.weak_score.mean(), 3))
print("GSM8K mean cost strong/weak: ", round(g.strong_cost.mean(), 6), round(g.weak_cost.mean(), 6))

# 1) freeze the router
ridge = Ridge(alpha=10).fit(X[tr], df.delta.values[tr])
joblib.dump(ridge, "data/ridge_router.joblib")
pv, pt = ridge.predict(X[va]), ridge.predict(X[te])

t = df[te].reset_index(drop=True)
S, W = t.strong_score.values, t.weak_score.values
sc, wc = t.strong_cost.values, t.weak_cost.values
n = len(t)

# 2) threshold chosen on VALIDATION for 30% strong calls, applied once to test
thr = np.quantile(pv, 0.70)
strong = pt >= thr
print(f"\nthreshold={thr:.4f}  actual strong share on test={strong.mean():.1%}")
print(f"router: quality={np.where(strong, S, W).mean():.4f}  cost/query=${np.where(strong, sc, wc).mean():.6f}")
print(f"strong only: quality={S.mean():.4f}  cost/query=${sc.mean():.6f}")

# 3) cost-aware variant: predicted gain per extra dollar
cost_model = Ridge(alpha=10).fit(X[tr], (df.strong_cost - df.weak_cost).values[tr])
extra = np.clip(cost_model.predict(X[te]), 1e-4, None)
prior = df[tr].groupby("eval_name")["delta"].mean()
scores = {
    "ridge (gap)": pt,
    "ridge (gap per dollar)": pt / extra,
    "task prior (diag)": t.eval_name.map(prior).fillna(df.delta.values[tr].mean()).values,
}


def cost_curve(score):
    o = np.argsort(-score)
    q = np.r_[0, np.cumsum(S[o])] + (W.sum() - np.r_[0, np.cumsum(W[o])])
    c = np.r_[0, np.cumsum(sc[o])] + (wc.sum() - np.r_[0, np.cumsum(wc[o])])
    return c / n, q / n


budget = 0.001   # dollars per query, about 30% of strong-only cost
target = 0.95 * S.mean()
curves = {k: cost_curve(v) for k, v in scores.items()}
w = np.linspace(0, 1, 101)
curves["random"] = (
    wc.mean() + w * (sc.mean() - wc.mean()),
    W.mean() + w * (S.mean() - W.mean()),
)
print(f"\n== at ${budget}/query, and cost for 95% of strong-only quality ({target:.4f}) ==")
for k, (c, q) in curves.items():
    i = np.argsort(c)
    q_at = np.interp(budget, c[i], q[i])
    ok = np.where(q >= target)[0]
    need = c[ok].min() if len(ok) else float("nan")
    print(f"{k:24s} quality@budget={q_at:.4f}   cost for 95%=${need:.6f} ({need / sc.mean():.0%} of strong-only)")

plt.figure(figsize=(8, 5.5))
for k, (c, q) in curves.items():
    plt.plot(c, q, "--" if k == "random" else "-", label=k)
plt.axhline(S.mean(), color="gray", ls=":")
plt.xlabel("cost per query ($)")
plt.ylabel("mean quality")
plt.legend(fontsize=8)
plt.grid(alpha=.3)
plt.savefig("results/curve_cost.png", dpi=150, bbox_inches="tight")

# 4) routing latency per query (embedding + ridge), CPU
enc = SentenceTransformer("all-MiniLM-L6-v2")
enc.encode(["warm up"])
te_, tr_ = [], []
for p in t.prompt.astype(str).tolist()[:200]:
    a = time.perf_counter()
    e = enc.encode([p], normalize_embeddings=True)
    b = time.perf_counter()
    ridge.predict(e)
    c_ = time.perf_counter()
    te_.append(b - a)
    tr_.append(c_ - b)
print(
    f"\nlatency per query: embed median={np.median(te_)*1000:.1f} ms, "
    f"p95={np.percentile(te_, 95)*1000:.1f} ms | ridge median={np.median(tr_)*1000:.3f} ms"
)

