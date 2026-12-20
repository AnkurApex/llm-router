"""Inspect RouterBench scores, nulls, costs, tasks, duplicates, and oracle labels."""

import pandas as pd

df = pd.read_parquet("data/routerbench_0shot.parquet")
S = "gpt-4-1106-preview"            # strong
W = "mistralai/mixtral-8x7b-chat"   # weak

print("Score values, strong:", sorted(df[S].dropna().unique())[:15])
print("Score values, weak:  ", sorted(df[W].dropna().unique())[:15])
print("\nNulls:\n", df[[S, W]].isna().sum())
print("\nCosts:\n", df[[f"{S}|total_cost", f"{W}|total_cost"]].describe())
print("\nQuestions per task:\n", df["eval_name"].value_counts())
print("\nDuplicate prompts:", df["prompt"].duplicated().sum())
print("\nOracle column:\n", df["oracle_model_to_route_to"].value_counts().head(12))

