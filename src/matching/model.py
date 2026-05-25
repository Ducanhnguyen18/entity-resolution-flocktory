"""Train and apply pairwise duplicate classifier."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split

from src.data import schema as S
from src.features.pairwise import FEATURE_NAMES, pairs_to_feature_matrix


class DuplicateMatcher:
    def __init__(self, random_state: int = 42):
        base = LGBMClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            class_weight="balanced",
            random_state=random_state,
            verbose=-1,
        )
        self.model = CalibratedClassifierCV(base, cv=3, method="isotonic")
        self.feature_names = FEATURE_NAMES
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "DuplicateMatcher":
        self.model.fit(X[self.feature_names], y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X[self.feature_names])[:, 1]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "feature_names": self.feature_names}, path)

    @classmethod
    def load(cls, path: str | Path) -> "DuplicateMatcher":
        payload = joblib.load(path)
        inst = cls()
        inst.model = payload["model"]
        inst.feature_names = payload["feature_names"]
        return inst


def build_labeled_pairs(
    profiles: pd.DataFrame,
    candidate_pairs: Iterable[tuple[str, str]],
) -> tuple[pd.DataFrame, np.ndarray]:
    pairs = list(candidate_pairs)
    X, kept = pairs_to_feature_matrix(profiles, pairs)
    if X.empty:
        return X, np.array([])

    entity = profiles.set_index(S.PROFILE_ID)[S.ENTITY_ID].to_dict()
    y = np.array([int(entity[a] == entity[b]) for a, b in kept], dtype=np.int8)
    return X, y


def sample_negative_pairs(
    profiles: pd.DataFrame,
    positive_pairs: list[tuple[str, str]],
    ratio: int = 5,
    random_state: int = 42,
) -> list[tuple[str, str]]:
    rng = np.random.default_rng(random_state)
    pids = profiles[S.PROFILE_ID].astype(str).tolist()
    entity = profiles.set_index(S.PROFILE_ID)[S.ENTITY_ID].to_dict()
    pos_set = {tuple(sorted(p)) for p in positive_pairs}
    n_neg = min(len(positive_pairs) * ratio, len(pids) * (len(pids) - 1) // 2)
    negatives: list[tuple[str, str]] = []
    attempts = 0
    while len(negatives) < n_neg and attempts < n_neg * 20:
        attempts += 1
        a, b = rng.choice(pids, size=2, replace=False)
        if a > b:
            a, b = b, a
        if entity[a] == entity[b]:
            continue
        if (a, b) in pos_set:
            continue
        negatives.append((a, b))
    return negatives


def train_matcher(
    profiles: pd.DataFrame,
    candidate_pairs: set[tuple[str, str]],
    negative_ratio: int = 5,
    random_state: int = 42,
) -> tuple[DuplicateMatcher, pd.DataFrame, np.ndarray]:
    pos_pairs = [
        (a, b)
        for a, b in candidate_pairs
        if profiles.set_index(S.PROFILE_ID).loc[a, S.ENTITY_ID]
        == profiles.set_index(S.PROFILE_ID).loc[b, S.ENTITY_ID]
    ]
    neg_pairs = sample_negative_pairs(profiles, pos_pairs, ratio=negative_ratio, random_state=random_state)
    all_pairs = list({tuple(sorted(p)) for p in pos_pairs + neg_pairs})
    X, y = build_labeled_pairs(profiles, all_pairs)
    if len(np.unique(y)) < 2:
        raise ValueError("Need both positive and negative pairs for training.")

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )
    matcher = DuplicateMatcher(random_state=random_state)
    matcher.fit(X_train, y_train)
    return matcher, X_val, y_val
