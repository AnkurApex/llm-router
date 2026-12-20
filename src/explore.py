"""Download and inspect the RouterBench 0-shot dataset."""

from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download


def main() -> None:
    """Download routerbench_0shot.pkl from withmartian/routerbench, inspect it, and save as Parquet."""
    pkl_path = hf_hub_download(
        repo_id="withmartian/routerbench",
        filename="routerbench_0shot.pkl",
        repo_type="dataset",
    )

    df = pd.read_pickle(pkl_path)

    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print("\nFirst 3 rows:")
    print(df.head(3))

    output_dir = Path("data")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "routerbench_0shot.parquet"
    df.to_parquet(output_path, index=False)
    print(f"\nSaved to {output_path}")


if __name__ == "__main__":
    main()

