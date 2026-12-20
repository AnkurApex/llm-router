"""Compute strong-only, weak-only, oracle, and random routing baselines on the test split."""

import pandas as pd

df = pd.read_parquet("data/labeled.parquet")
test = df[df.split == "test"]
S, W = test["strong_score"], test["weak_score"]
sc, wc = test["strong_cost"], test["weak_cost"]


def show(name, quality, cost, strong_share):
    print(f"{name:14s} quality={quality:.4f}  cost/query=${cost:.6f}  strong_calls={strong_share:.1%}")


show("strong only", S.mean(), sc.mean(), 1.0)
show("weak only", W.mean(), wc.mean(), 0.0)

# Oracle for this pair: use weak whenever it is at least as good
use_weak = W >= S
oq = W.where(use_weak, S).mean()
oc = wc.where(use_weak, sc).mean()
show("oracle (pair)", oq, oc, 1 - use_weak.mean())

# Random router at 30% strong calls (straight-line mix of the two ends)
f = 0.30
show("random @30%", f * S.mean() + (1 - f) * W.mean(),
     f * sc.mean() + (1 - f) * wc.mean(), f)

# Sanity check: quality gap between the two models
print("\nMean score by task, biggest strong-weak gaps:")
gap = test.groupby("eval_name").apply(lambda g: (g.strong_score - g.weak_score).mean())
print(gap.sort_values(ascending=False).head(8).round(3))
print(gap.sort_values().head(5).round(3))

