"""Routing confusion matrices (all rows & without GSM8K) and math/code/general breakdown."""

import joblib
import numpy as np
import pandas as pd

df = pd.read_parquet("data/labeled.parquet")
X = np.load("data/emb_minilm_tail.npy")
b = joblib.load("data/router_bundle.joblib")
te = (df.split == "test").values
t = df[te].reset_index(drop=True)

score = b["gap"].predict(X[te]) / np.clip(b["cost"].predict(X[te]), 1e-4, None)
t["to_strong"] = score >= b["threshold"]
S, W = t.strong_score.values, t.weak_score.values
t["truth"] = np.where(S > W, "GPT-4 better", "Mixtral enough")
t["tie"] = S == W
t["pred"] = np.where(t.to_strong, "sent to GPT-4", "sent to Mixtral")


def confusion(d, title):
    print(f"\n== {title} (n={len(d)}) ==")
    print(pd.crosstab(d.truth, d.pred))
    better = d.truth == "GPT-4 better"
    print(
        "routing accuracy:", f"{(better == d.to_strong).mean():.1%}",
        "| always-GPT-4 accuracy:", f"{better.mean():.1%}",
        "| always-Mixtral accuracy:", f"{(~better).mean():.1%}",
    )
    nt = d[~d.tie]
    print(
        f"accuracy where the two models differ (n={len(nt)}):",
        f"{((nt.truth == 'GPT-4 better') == nt.to_strong).mean():.1%}",
        "| share of ties:", f"{d.tie.mean():.1%}",
    )


confusion(t, "all test rows")
confusion(t[t.eval_name != "grade-school-math"], "without GSM8K")


def group(n):
    if "mbpp" in n or "code" in n:
        return "code"
    if any(k in n for k in ["math", "gsm", "arithmetic", "remainder"]):
        return "math"
    return "general"


t["group"] = t.eval_name.map(group)


def shares(d):
    ch = d.to_strong.values
    s, w = d.strong_score.values, d.weak_score.values
    sc, wc = d.strong_cost.values, d.weak_cost.values
    return np.where(ch, s, w).mean() / s.mean(), np.where(ch, sc, wc).mean() / sc.mean()


rng = np.random.default_rng(0)
print("\n== by group at the headline threshold (shares are vs GPT-4-only within the group) ==")
for g, d in t.groupby("group"):
    q, c = shares(d)
    boots = np.array([shares(d.iloc[rng.integers(0, len(d), len(d))]) for _ in range(300)])
    ql, qh = np.percentile(boots[:, 0], [2.5, 97.5])
    cl, ch_ = np.percentile(boots[:, 1], [2.5, 97.5])
    print(
        f"{g:8s} n={len(d):5d}  to GPT-4={d.to_strong.mean():4.0%}  "
        f"quality={q:6.1%} [{ql:.1%},{qh:.1%}]  cost={c:5.0%} [{cl:.0%},{ch_:.0%}]  "
        f"Mixtral-only quality={d.weak_score.mean() / d.strong_score.mean():.1%}"
    )
print("\nmath tasks:", sorted(t[t.group == "math"].eval_name.unique()))
print("code tasks:", sorted(t[t.group == "code"].eval_name.unique()))

