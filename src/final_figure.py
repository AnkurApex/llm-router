"""Generate the final README figure (results/final_curve.png) and table (results/final_table.csv)."""

import matplotlib.pyplot as plt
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
S, W = t.strong_score.values, t.weak_score.values
sc, wc = t.strong_cost.values, t.weak_cost.values
extra = np.clip(cst.predict(X[te]), 1e-4, None)
g = gap.predict(X[te])

rc = pd.read_parquet("data/routellm_bert_scores.parquet")
b = np.full(len(df), np.nan)
b[rc["row"].values] = rc["tail"].values

scores = {
    "Ours: ridge gap per $": g / extra,
    "Price only (predicted extra cost)": 1 / extra,
    "RouteLLM bert (pretrained)": b[te],
}


def curve(score):
    o = np.argsort(-score)
    n = len(S)
    q = (np.r_[0, np.cumsum(S[o])] + W.sum() - np.r_[0, np.cumsum(W[o])]) / n
    c = (np.r_[0, np.cumsum(sc[o])] + wc.sum() - np.r_[0, np.cumsum(wc[o])]) / n
    return c / sc.mean(), q / S.mean()


curves = {k: curve(v) for k, v in scores.items()}
c0, q0 = wc.mean() / sc.mean(), W.mean() / S.mean()
rand = ([c0, 1], [q0, 1])

rule = (t.eval_name != "grade-school-math").values
rule_pt = (np.where(rule, sc, wc).mean() / sc.mean(), np.where(rule, S, W).mean() / S.mean())
uw = W >= S
oracle_pt = (np.where(uw, wc, sc).mean() / sc.mean(), np.where(uw, W, S).mean() / S.mean())

plt.figure(figsize=(8, 5.5))
for k, (c, q) in curves.items():
    plt.plot(c, q, label=k)
plt.plot(*rand, "k--", label="Random")
plt.scatter(*rule_pt, marker="D", c="orange", s=70, zorder=5, label="Rule: GSM8K to Mixtral, rest to GPT-4")
plt.scatter(*oracle_pt, marker="*", c="green", s=180, zorder=5, label="Oracle (this model pair)")
plt.scatter([c0], [q0], c="gray")
plt.annotate("Mixtral only", (c0, q0), textcoords="offset points", xytext=(6, -12))
plt.scatter([1], [1], c="gray")
plt.annotate("GPT-4 only", (1, 1), textcoords="offset points", xytext=(-70, -14))
plt.xlabel("cost, as share of GPT-4-only cost")
plt.ylabel("quality, as share of GPT-4-only quality")
plt.ylim(0.5, 1.02)
plt.legend(fontsize=8, loc="lower right")
plt.grid(alpha=.3)
plt.title("RouterBench test set (5,474 prompts)")
plt.savefig("results/final_curve.png", dpi=170, bbox_inches="tight")

rows = []
for share in (0.35, 0.45, 0.55, 0.65):
    r = {"cost share": f"{share:.0%}", "Random": np.interp(share, rand[0], rand[1])}
    for k, (c, q) in curves.items():
        i = np.argsort(c)
        r[k] = np.interp(share, c[i], q[i])
    rows.append(r)
tab = pd.DataFrame(rows).set_index("cost share")
print((tab * 100).round(1).astype(str) + "%")
tab.to_csv("results/final_table.csv")
print("\nrule:", [round(x, 3) for x in rule_pt], " oracle:", [round(x, 3) for x in oracle_pt])

