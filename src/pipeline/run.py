"""End-to-end Entity Resolution pipeline CLI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.blocking.blockers import (
    blocking_recall,
    block_stats,
    candidate_pairs_from_blocks,
    generate_blocks,
)
from src.clustering.components import cluster_from_scored_pairs, merge_recommendations
from src.data.load import load_config, load_profiles
from src.evaluation.metrics import evaluate_predictions, threshold_sweep
from src.features.pairwise import pairs_to_feature_matrix
from src.matching.model import DuplicateMatcher, build_labeled_pairs, train_matcher
from src.preprocessing.normalize import enrich_profiles


def run_split(
    split: str,
    profiles: pd.DataFrame,
    matcher: DuplicateMatcher | None,
    cfg: dict,
    *,
    train: bool = False,
) -> dict:
    profiles = enrich_profiles(profiles)
    blocks = generate_blocks(
        profiles,
        strategies=cfg["blocking"]["strategies"],
        max_block_size=cfg["blocking"]["max_block_size"],
    )
    stats = block_stats(blocks)
    pairs_set = candidate_pairs_from_blocks(blocks)
    recall_info = blocking_recall(profiles, pairs_set)

    if train:
        matcher, _, _ = train_matcher(
            profiles,
            pairs_set,
            negative_ratio=cfg["matching"]["negative_sample_ratio"],
            random_state=cfg["matching"]["random_state"],
        )
        matcher.save(cfg["matching"]["model_path"])

    assert matcher is not None
    pairs = sorted(pairs_set)
    X, kept = pairs_to_feature_matrix(profiles, pairs)
    if X.empty:
        return {"split": split, "blocking": {**stats.__dict__, **recall_info}, "metrics": {}}

    scores = matcher.predict_proba(X)
    entity = profiles.set_index("profile_id")["entity_id"].to_dict()
    y_true = np.array([int(entity[a] == entity[b]) for a, b in kept])

    thr = cfg["evaluation"]["pair_metrics_threshold"]
    metrics = evaluate_predictions(profiles, kept, scores, threshold=thr)

    sweep = threshold_sweep(y_true, scores)
    sweep_path = Path("artifacts") / f"threshold_sweep_{split}.csv"
    sweep_path.parent.mkdir(parents=True, exist_ok=True)
    sweep.to_csv(sweep_path, index=False)

    scored = [(a, b, float(s)) for (a, b), s in zip(kept, scores)]
    recs = merge_recommendations(
        scored,
        auto_merge=cfg["thresholds"]["auto_merge"],
        manual_review=cfg["thresholds"]["manual_review"],
    )
    clusters, _ = cluster_from_scored_pairs(
        profiles["profile_id"],
        scored,
        min_score_for_edge=cfg["clustering"]["min_score_for_edge"],
    )

    pred_path = Path("artifacts") / f"predictions_{split}.csv"
    pd.DataFrame(
        {
            "profile_id_a": [r.profile_id_a for r in recs],
            "profile_id_b": [r.profile_id_b for r in recs],
            "score": [r.score for r in recs],
            "action": [r.action for r in recs],
        }
    ).to_csv(pred_path, index=False)

    n_auto = sum(1 for r in recs if r.action == "auto_merge")
    n_review = sum(1 for r in recs if r.action == "manual_review")

    return {
        "split": split,
        "blocking": {**stats.__dict__, **recall_info},
        "metrics": metrics,
        "clusters": len(clusters),
        "n_pairs_scored": len(kept),
        "auto_merge_pairs": n_auto,
        "manual_review_pairs": n_review,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Flocktory Entity Resolution pipeline")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    artifacts = Path("artifacts")
    artifacts.mkdir(exist_ok=True)

    train_profiles = enrich_profiles(load_profiles(cfg["data"]["train_path"]))
    matcher = None
    if not args.skip_train:
        print("Training on train split...")
        train_result = run_split("train", train_profiles, None, cfg, train=True)
        matcher = DuplicateMatcher.load(cfg["matching"]["model_path"])
        print(json.dumps(train_result, indent=2, default=str))
    else:
        matcher = DuplicateMatcher.load(cfg["matching"]["model_path"])

    results = {}
    for split, key in [("validation", "validation_path"), ("test", "test_path")]:
        print(f"Evaluating {split}...")
        profiles = load_profiles(cfg["data"][key])
        results[split] = run_split(split, profiles, matcher, cfg, train=False)
        print(json.dumps(results[split], indent=2, default=str))

    out_path = artifacts / "evaluation_summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"Saved summary -> {out_path}")


if __name__ == "__main__":
    main()
