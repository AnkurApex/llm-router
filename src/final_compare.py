"""Matched-cost bootstrap comparison (with/without GSM8K, vs rule) and within-task gain test."""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

df = pd.read_parquet("data/labeled.parquet")
X = np.load("data/emb_minilm_tail.npy")
df["delta"] = df.strong_score - df.weak_score
tr, te = [(df.split == s).values for s in ("train", "test")]
gap = Ridge(alpha=10).fit(X[tr], df.delta.values[tr])
cst = Ridge(alpha=10).fit(X[tr], (df.strong_cost - df.weak_cost).values[tr])

t = df[te].reset_index(drop=True)
extra = np.clip(cst.predict(X[te]), 1e-4, None)
g = gap.predict(X[te])
scores = {"yours gap/$": g / extra, "cost-only": 1 / extra, "yours gap": g}
is_gsm = (t.eval_name == "grade-school-math").values
S_all, W_all = t.strong_score.values, t.weak_score.values
SC_all, WC_all = t.strong_cost.values, t.weak_cost.values


def q_at(score, idx, cshare):
    S, W, sc, wc = S_all[idx], W_all[idx], SC_all[idx], WC_all[idx]
    o = np.argsort(-score[idx])
    n = len(idx)
    q = (np.r_[0, np.cumsum(S[o])] + W.sum() - np.r_[0, np.cumsum(W[o])]) / n
    c = (np.r_[0, np.cumsum(sc[o])] + wc.sum() - np.r_[0, np.cumsum(wc[o])]) / n
    c, q = c / sc.mean(), q / S.mean()
    k = np.argsort(c)
    return np.interp(cshare, c[k], q[k])


def ci(x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return f"{np.mean(x):+.1%} [{lo:+.1%}, {hi:+.1%}]"


rng = np.random.default_rng(0)


def report(title, base_idx, budgets):
    print(f"\n== {title} (quality as % of strong-only, at equal cost) ==")
    boots = []
    for _ in range(300):
        idx = rng.choice(base_idx, len(base_idx))
        boots.append({k: [q_at(scores[k], idx, b) for b in budgets] for k in scores})
    for j, b in enumerate(budgets):
        for k in scores:
            x = np.array([r[k][j] for r in boots])
            print(f"cost={b:.0%}  {k:12s} {x.mean():.1%} [{np.percentile(x, 2.5):.1%}, {np.percentile(x, 97.5):.1%}]")
        d = np.array([r["yours gap/$"][j] - r["cost-only"][j] for r in boots])
        print(f"cost={b:.0%}  DIFF yours gap/$ - cost-only: {ci(d)}\n")


report("ALL rows", np.arange(len(t)), [0.35, 0.45, 0.55, 0.65])
report("WITHOUT GSM8K", np.where(~is_gsm)[0], [0.55, 0.65, 0.75, 0.85])

# router vs the one-line rule, compared at the rule's own cost
print("== yours gap/$ vs rule (GSM8K->Mixtral, rest->GPT-4), at the rule's cost ==")
diffs, rule_q, rule_c = [], [], []
for _ in range(300):
    idx = rng.choice(len(t), len(t))
    keep = ~is_gsm[idx]
    S, W, sc, wc = S_all[idx], W_all[idx], SC_all[idx], WC_all[idx]
    rq = np.where(keep, S, W).mean() / S.mean()
    rc = np.where(keep, sc, wc).mean() / sc.mean()
    rule_q.append(rq)
    rule_c.append(rc)
    diffs.append(q_at(scores["yours gap/$"], idx, rc) - rq)
print(f"rule: quality {np.mean(rule_q):.1%} at {np.mean(rule_c):.0%} cost")
print("router quality at same cost minus rule quality:", ci(diffs))

# within-task: does the router beat random inside one task? (50% GPT-4 calls)
print("\n== within-task gain over random at 50% GPT-4 calls (yours gap) ==")
for task in t.eval_name.value_counts()[lambda s: s >= 150].index:
    ix = np.where(t.eval_name == task)[0]
    gains = []
    for _ in range(300):
        i = rng.choice(ix, len(ix))
        strong = g[i] >= np.median(g[i])
        S, W = S_all[i], W_all[i]
        gains.append(np.where(strong, S, W).mean() - (W.mean() + 0.5 * (S.mean() - W.mean())))
    print(f"{task:26s} n={len(ix):5d}  gain over random (quality points): "
          f"{np.mean(gains):+.4f} [{np.percentile(gains, 2.5):+.4f}, {np.percentile(gains, 97.5):+.4f}]")

