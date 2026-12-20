"""Label and split RouterBench into train/val/test sets grouped by unique prompt."""

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

S = "gpt-4-1106-preview"
W = "mistralai/mixtral-8x7b-chat"

df = pd.read_parquet("data/routerbench_0shot.parquet")
df = df.dropna(subset=[S, W]).reset_index(drop=True)

out = df[["sample_id", "prompt", "eval_name", S, W,
          f"{S}|total_cost", f"{W}|total_cost",
          "oracle_model_to_route_to"]].copy()
out = out.rename(columns={S: "strong_score", W: "weak_score",
                          f"{S}|total_cost": "strong_cost",
                          f"{W}|total_cost": "weak_cost"})

# Two label options. Decide which to train on after seeing the rates.
out["label_correct"] = (out["weak_score"] >= 0.5).astype(int)          # weak got it right
out["label_enough"] = (out["weak_score"] >= out["strong_score"]).astype(int)  # weak is as good as strong

# Split by unique prompt so no question appears in two splits
groups = out["prompt"]
gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
train_idx, rest_idx = next(gss.split(out, groups=groups))
rest = out.iloc[rest_idx]
gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
val_rel, test_rel = next(gss2.split(rest, groups=rest["prompt"]))

out["split"] = "train"
out.loc[rest.index[val_rel], "split"] = "val"
out.loc[rest.index[test_rel], "split"] = "test"

print(out["split"].value_counts())
print(out.groupby("split")[["label_correct", "label_enough"]].mean())
print(out.groupby("eval_name")[["label_correct", "label_enough"]].mean().round(2))

out.to_parquet("data/labeled.parquet")

