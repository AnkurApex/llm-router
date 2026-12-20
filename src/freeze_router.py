"""Freeze the Ridge gap/cost models and validation-chosen threshold into data/router_bundle.joblib."""

import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import Ridge

df = pd.read_parquet("data/labeled.parquet")
X = np.load("data/emb_minilm_tail.npy")
delta = (df.strong_score - df.weak_score).values
tr, va, te = [(df.split == s).values for s in ("train", "val", "test")]

gap = Ridge(alpha=10).fit(X[tr], delta[tr])
cst = Ridge(alpha=10).fit(X[tr], (df.strong_cost - df.weak_cost).values[tr])


def score(m):
    return gap.predict(X[m]) / np.clip(cst.predict(X[m]), 1e-4, None)


# threshold: first point on the VALIDATION curve that reaches 95% of strong-only quality
sv = score(va)
v = df[va]
Sv, Wv = v.strong_score.values, v.weak_score.values
o = np.argsort(-sv)
q = (np.r_[0, np.cumsum(Sv[o])] + Wv.sum() - np.r_[0, np.cumsum(Wv[o])]) / len(v)
r = np.argmax(q >= 0.95 * Sv.mean())
thr = float(sv[o][max(r - 1, 0)])
joblib.dump({"gap": gap, "cost": cst, "threshold": thr}, "data/router_bundle.joblib")
print("threshold:", thr)

# sanity: applied once to test, should reproduce the earlier headline (about 73% GPT-4 calls, 95.7%, 41%)
t = df[te]
st = score(te) >= thr
S, W = t.strong_score.values, t.weak_score.values
print(f"test: strong calls={st.mean():.0%}  quality={np.where(st, S, W).mean() / S.mean():.1%}  "
      f"cost={np.where(st, t.strong_cost, t.weak_cost).mean() / t.strong_cost.mean():.0%} of strong-only")

# sanity: serving-time embeddings must match the cached training embeddings
enc = SentenceTransformer("all-MiniLM-L6-v2")
enc.tokenizer.truncation_side = "left"
idx = np.where(te)[0][:40]
e = enc.encode(df.prompt.iloc[idx].astype(str).tolist(), normalize_embeddings=True)
cos = (e * X[idx]).sum(1)
print("serving vs cached embedding cosine: min=%.4f  mean=%.4f" % (cos.min(), cos.mean()))

