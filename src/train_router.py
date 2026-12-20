"""Train a LogisticRegression router on MiniLM embeddings and plot the quality-vs-cost curve."""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

df = pd.read_parquet("data/labeled.parquet")
X = np.load("data/emb_minilm.npy")
y = df["label_enough"].values        # 1 = weak model is enough
tr, va, te = [(df.split == s).values for s in ("train", "val", "test")]

# Tune C on validation only
best = None
for C in [0.1, 1, 10, 100]:
    m = LogisticRegression(C=C, max_iter=2000).fit(X[tr], y[tr])
    auc = roc_auc_score(y[va], m.predict_proba(X[va])[:, 1])
    print(f"C={C:<6} val AUC={auc:.4f}")
    if best is None or auc > best[0]:
        best = (auc, C, m)
_, C, model = best
print("chosen C:", C)

# Evaluate on test, once
t = df[te].reset_index(drop=True)
p = model.predict_proba(X[te])[:, 1]          # P(weak is enough)
S, W = t.strong_score.values, t.weak_score.values
sc, wc = t.strong_cost.values, t.weak_cost.values
order = np.argsort(p)                          # least likely weak-ok first


def sweep(order):
    shares, qs, cs = [], [], []
    for share in np.linspace(0, 1, 101):
        strong = np.zeros(len(t), bool)
        strong[order[: int(share * len(t))]] = True
        shares.append(share)
        qs.append(np.where(strong, S, W).mean())
        cs.append(np.where(strong, sc, wc).mean())
    return np.array(shares), np.array(qs), np.array(cs)


sh, q, c = sweep(order)
rand_q = W.mean() + sh * (S.mean() - W.mean())
use_weak = W >= S
oracle_q = np.where(use_weak, W, S).mean()
oracle_share = 1 - use_weak.mean()

i30 = np.argmin(abs(sh - 0.30))
print(f"\nquality @30% strong: router={q[i30]:.4f}  random={rand_q[i30]:.4f}")
target = 0.95 * S.mean()
ok = np.where(q >= target)[0]
print(f"strong share for 95% of strong-only ({target:.4f}): "
      f"{sh[ok[0]]:.0%}" if len(ok) else "never reached")
print(f"test AUC={roc_auc_score(y[te], p):.4f}")

os.makedirs("results", exist_ok=True)
plt.figure(figsize=(7, 5))
plt.plot(sh, q, label="LogReg router (MiniLM)")
plt.plot(sh, rand_q, "--", label="random")
plt.scatter([oracle_share], [oracle_q], c="g", marker="*", s=150, label="oracle (pair)")
plt.axhline(S.mean(), color="gray", ls=":", label="strong only")
plt.xlabel("share of calls sent to GPT-4")
plt.ylabel("mean quality")
plt.legend()
plt.grid(alpha=.3)
plt.savefig("results/curve_v1.png", dpi=150, bbox_inches="tight")

