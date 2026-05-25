"""Exploratory analysis: duplicate patterns, missingness, blocking coverage."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.blocking.blockers import blocking_recall, candidate_pairs_from_blocks, generate_blocks
from src.data.load import load_config, load_profiles
from src.preprocessing.normalize import enrich_profiles


def main() -> None:
    cfg = load_config()
    out = Path("artifacts/eda")
    out.mkdir(parents=True, exist_ok=True)

    frames = {}
    for split, key in [("train", "train_path"), ("validation", "validation_path"), ("test", "test_path")]:
        try:
            frames[split] = enrich_profiles(load_profiles(cfg["data"][key]))
        except FileNotFoundError:
            print(f"Skip {split}: data not found")
            continue

    if not frames:
        print("No data. Run: python -m src.data.synthetic --output-dir data")
        return

    summary_rows = []
    for split, df in frames.items():
        n_profiles = len(df)
        n_entities = df["entity_id"].nunique()
        multi = (df.groupby("entity_id").size() > 1).sum()
        summary_rows.append(
            {
                "split": split,
                "profiles": n_profiles,
                "entities": n_entities,
                "multi_profile_entities": int(multi),
                "duplicate_rate": multi / n_entities if n_entities else 0,
                "email_missing_pct": df["email"].isna().mean() * 100,
                "phone_missing_pct": df["phone"].isna().mean() * 100,
                "birthday_missing_pct": df["birthday"].isna().mean() * 100,
            }
        )

        blocks = generate_blocks(df, cfg["blocking"]["strategies"], cfg["blocking"]["max_block_size"])
        pairs = candidate_pairs_from_blocks(blocks)
        recall = blocking_recall(df, pairs)
        with open(out / f"blocking_{split}.json", "w") as f:
            json.dump(recall, f, indent=2)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / "dataset_summary.csv", index=False)
    print(summary.to_string(index=False))

    # Missingness heatmap (train)
    if "train" in frames:
        df = frames["train"]
        cols = ["first_name", "last_name", "email", "phone", "birthday", "sex"]
        miss = df[cols].isna().mean().to_frame("missing_rate")
        plt.figure(figsize=(6, 3))
        sns.heatmap(miss, annot=True, fmt=".2f", cmap="Blues")
        plt.title("Missing rate by field (train)")
        plt.tight_layout()
        plt.savefig(out / "missingness.png", dpi=120)
        plt.close()

        # Entity size distribution
        sizes = df.groupby("entity_id").size()
        plt.figure(figsize=(6, 4))
        sizes.value_counts().sort_index().plot(kind="bar")
        plt.xlabel("Profiles per entity")
        plt.ylabel("Count")
        plt.title("Entity size distribution")
        plt.tight_layout()
        plt.savefig(out / "entity_sizes.png", dpi=120)
        plt.close()

    print(f"EDA artifacts -> {out}")


if __name__ == "__main__":
    main()
