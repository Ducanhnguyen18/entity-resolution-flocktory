"""Union-Find clustering of matched pairs into duplicate groups."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable


@dataclass
class MergeDecision:
    profile_id_a: str
    profile_id_b: str
    score: float
    action: str  # auto_merge | manual_review | no_merge


class UnionFind:
    def __init__(self):
        self.parent: dict[str, str] = {}
        self.rank: dict[str, int] = {}

    def add(self, x: str) -> None:
        if x not in self.parent:
            self.parent[x] = x
            self.rank[x] = 0

    def find(self, x: str) -> str:
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1

    def clusters(self) -> dict[str, list[str]]:
        groups: dict[str, list[str]] = defaultdict(list)
        for node in self.parent:
            groups[self.find(node)].append(node)
        return dict(groups)


def classify_score(
    score: float,
    auto_merge: float,
    manual_review: float,
) -> str:
    if score >= auto_merge:
        return "auto_merge"
    if score >= manual_review:
        return "manual_review"
    return "no_merge"


def cluster_from_scored_pairs(
    profile_ids: Iterable[str],
    scored_pairs: list[tuple[str, str, float]],
    min_score_for_edge: float,
) -> tuple[dict[str, list[str]], list[MergeDecision]]:
    uf = UnionFind()
    for pid in profile_ids:
        uf.add(str(pid))

    decisions: list[MergeDecision] = []
    for a, b, score in scored_pairs:
        action = "no_merge"
        if score >= min_score_for_edge:
            uf.union(a, b)
            action = "cluster_edge"
        decisions.append(MergeDecision(a, b, score, action))

    return uf.clusters(), decisions


def merge_recommendations(
    scored_pairs: list[tuple[str, str, float]],
    auto_merge: float,
    manual_review: float,
) -> list[MergeDecision]:
    out: list[MergeDecision] = []
    for a, b, score in scored_pairs:
        out.append(
            MergeDecision(
                profile_id_a=a,
                profile_id_b=b,
                score=score,
                action=classify_score(score, auto_merge, manual_review),
            )
        )
    return out
