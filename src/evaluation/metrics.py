"""Precision / Recall / F1 for pairs and clusters."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from src.data import schema as S


def _pair_label(entity: dict[str, str], a: str, b: str) -> int:
    return int(entity[a] == entity[b])


def pair_level_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    y_hat = (y_pred >= threshold).astype(int)
    return {
        "precision": float(precision_score(y_true, y_hat, zero_division=0)),
        "recall": float(recall_score(y_true, y_hat, zero_division=0)),
        "f1": float(f1_score(y_true, y_hat, zero_division=0)),
        "threshold": threshold,
        "n_pairs": int(len(y_true)),
        "n_positive": int(y_true.sum()),
    }


def clusters_from_pairs(
    profile_ids: Iterable[str],
    edges: Iterable[tuple[str, str]],
) -> dict[str, set[str]]:
    parent: dict[str, str] = {str(p): str(p) for p in profile_ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for a, b in edges:
        if a in parent and b in parent:
            union(a, b)

    groups: dict[str, set[str]] = defaultdict(set)
    for pid in parent:
        groups[find(pid)].add(pid)
    return dict(groups)


def _partition_pairs(clusters: dict[str, set[str]]) -> set[frozenset[str]]:
    pairs: set[frozenset[str]] = set()
    for members in clusters.values():
        if len(members) < 2:
            continue
        for a, b in combinations(members, 2):
            pairs.add(frozenset({a, b}))
    return pairs


def cluster_level_metrics(
    true_clusters: dict[str, set[str]],
    pred_clusters: dict[str, set[str]],
) -> dict[str, float]:
    """Pairwise precision/recall over within-cluster pairs (B-cubed style aggregate)."""
    true_pairs = _partition_pairs(true_clusters)
    pred_pairs = _partition_pairs(pred_clusters)
    if not pred_pairs and not true_pairs:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    tp = len(true_pairs & pred_pairs)
    precision = tp / len(pred_pairs) if pred_pairs else 0.0
    recall = tp / len(true_pairs) if true_pairs else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def build_true_clusters(profiles: pd.DataFrame) -> dict[str, set[str]]:
    groups: dict[str, set[str]] = defaultdict(set)
    for _, row in profiles.iterrows():
        groups[str(row[S.ENTITY_ID])].add(str(row[S.PROFILE_ID]))
    return dict(groups)


def evaluate_predictions(
    profiles: pd.DataFrame,
    pairs: list[tuple[str, str]],
    scores: np.ndarray,
    threshold: float,
) -> dict[str, dict[str, float]]:
    entity = profiles.set_index(S.PROFILE_ID)[S.ENTITY_ID].to_dict()
    y_true = np.array([_pair_label(entity, a, b) for a, b in pairs])
    pair_metrics = pair_level_metrics(y_true, scores, threshold=threshold)

    pred_edges = [(a, b) for (a, b), s in zip(pairs, scores) if s >= threshold]
    true_c = build_true_clusters(profiles)
    pred_c = clusters_from_pairs(profiles[S.PROFILE_ID], pred_edges)
    cluster_metrics = cluster_level_metrics(true_c, pred_c)

    return {"pair": pair_metrics, "cluster": cluster_metrics}


def threshold_sweep(
    y_true: np.ndarray,
    scores: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    if thresholds is None:
        thresholds = np.linspace(0.3, 0.95, 14)
    rows = []
    for t in thresholds:
        m = pair_level_metrics(y_true, scores, threshold=float(t))
        rows.append(m)
    return pd.DataFrame(rows)
