"""Export entity-aware train/validation/test CSV from the practicum parquet file.

The official train split (e.g. split_label_train_V3.snappy.parquet) contains events
with ground-truth entity_id. Validation/test parquet files may be provided separately;
until then, this script holds out 20% + 20% of entities from the train file for local
evaluation (all profiles of one entity stay in one fold).
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd

from src.data import schema as S
from src.data.load import load_events


def _entity_type_map(events: pd.DataFrame) -> dict[str, str]:
    sizes = events.groupby(S.ENTITY_ID)[S.PROFILE_ID].nunique()
    return {eid: ("multi_profile" if n > 1 else "single_profile") for eid, n in sizes.items()}


def split_entities(
    entity_ids: list[str],
    entity_types: dict[str, str],
    *,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[set[str], set[str], set[str]]:
    """Stratified split: multi_profile and single_profile entities are shuffled separately."""
    rng = random.Random(seed)
    multi = [e for e in entity_ids if entity_types.get(e) == "multi_profile"]
    single = [e for e in entity_ids if entity_types.get(e) != "multi_profile"]
    rng.shuffle(multi)
    rng.shuffle(single)

    def partition(ids: list[str]) -> tuple[set[str], set[str], set[str]]:
        n = len(ids)
        n_train = int(train_ratio * n)
        n_val = int(val_ratio * n)
        train = set(ids[:n_train])
        val = set(ids[n_train : n_train + n_val])
        test = set(ids[n_train + n_val :])
        return train, val, test

    tr_m, va_m, te_m = partition(multi)
    tr_s, va_s, te_s = partition(single)
    return tr_m | tr_s, va_m | va_s, te_m | te_s


def export_splits(
    events: pd.DataFrame,
    output_dir: Path,
    *,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> None:
    entity_types = _entity_type_map(events)
    entities = events[S.ENTITY_ID].unique().tolist()
    train_e, val_e, test_e = split_entities(
        entities, entity_types, train_ratio=train_ratio, val_ratio=val_ratio, seed=seed
    )

    etype = events[S.ENTITY_ID].map(entity_types)
    events = events.copy()
    events[S.ENTITY_TYPE] = etype

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, eset in [("train", train_e), ("validation", val_e), ("test", test_e)]:
        part = events[events[S.ENTITY_ID].isin(eset)]
        path = output_dir / f"{name}.csv"
        part.to_csv(path, index=False)
        print(
            f"{name}: {len(part)} events, {part[S.PROFILE_ID].nunique()} profiles, "
            f"{part[S.ENTITY_ID].nunique()} entities -> {path}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare CSV splits from parquet train file")
    parser.add_argument(
        "--parquet",
        type=Path,
        default=Path("split_label_train_V3.snappy.parquet"),
        help="Path to train parquet from practicum",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--train-ratio", type=float, default=0.6)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    events = load_events(args.parquet)
    export_splits(
        events,
        args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
