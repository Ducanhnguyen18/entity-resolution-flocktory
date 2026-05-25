"""Multi-key blocking to reduce candidate pairs."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from typing import Callable, Iterator

import pandas as pd

from src.data import schema as S


BlockKeyFn = Callable[[pd.Series], str]


@dataclass
class BlockStats:
    total_blocks: int
    total_pairs_in_blocks: int
    max_block_size: int
    candidate_pairs: int


def _key_email_domain_phone(row: pd.Series) -> str:
    dom = row.get("email_domain") or "_"
    op = row.get("phone_operator") or "_"
    return f"edp:{dom}|{op}"


def _key_phone_birthday(row: pd.Series) -> str:
    op = row.get("phone_operator") or "_"
    by = row.get("birth_year") or "_"
    bm = row.get("birth_month") or "_"
    return f"pb:{op}|{by}|{bm}"


def _key_soundex_birthday(row: pd.Series) -> str:
    sx = row.get("last_name_soundex") or "_"
    by = row.get("birth_year") or "_"
    return f"sb:{sx}|{by}"


def _key_email_local_prefix(row: pd.Series) -> str:
    lp = row.get("email_local_prefix") or "_"
    dom = row.get("email_domain") or "_"
    return f"elp:{dom}|{lp}"


def _key_city_last_initial(row: pd.Series) -> str:
    city = row.get("city") or "_"
    ln = (row.get("last_name_norm") or "")[:1] or "_"
    return f"cl:{city}|{ln}"


DEFAULT_BLOCKERS: dict[str, BlockKeyFn] = {
    "email_domain_phone_prefix": _key_email_domain_phone,
    "phone_prefix_birthday": _key_phone_birthday,
    "last_name_soundex_birthday": _key_soundex_birthday,
    "email_local_prefix": _key_email_local_prefix,
    "city_last_initial": _key_city_last_initial,
}


def generate_blocks(
    profiles: pd.DataFrame,
    strategies: list[str] | None = None,
    max_block_size: int = 500,
) -> dict[str, list[str]]:
    """Return block_id -> list of profile_ids."""
    strategies = strategies or list(DEFAULT_BLOCKERS.keys())
    blocks: dict[str, list[str]] = defaultdict(list)
    indexed = profiles.set_index(S.PROFILE_ID)

    for name in strategies:
        fn = DEFAULT_BLOCKERS.get(name)
        if fn is None:
            continue
        for pid, row in indexed.iterrows():
            key = fn(row)
            if key.endswith(":_") or key.count("_") == key.count("|") + 1:
                continue
            block_id = f"{name}::{key}"
            blocks[block_id].append(str(pid))

    pruned: dict[str, list[str]] = {}
    for bid, members in blocks.items():
        if len(members) < 2:
            continue
        if len(members) > max_block_size:
            continue
        pruned[bid] = sorted(set(members))
    return pruned


def candidate_pairs_from_blocks(blocks: dict[str, list[str]]) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    for members in blocks.values():
        for a, b in combinations(members, 2):
            if a > b:
                a, b = b, a
            pairs.add((a, b))
    return pairs


def blocking_recall(
    profiles: pd.DataFrame,
    candidate_pairs: set[tuple[str, str]],
) -> dict[str, float]:
    """Fraction of true duplicate pairs (same entity_id) captured by blocking."""
    entity_map = profiles.set_index(S.PROFILE_ID)[S.ENTITY_ID].to_dict()
    true_pairs: set[tuple[str, str]] = set()
    by_entity: dict[str, list[str]] = defaultdict(list)
    for pid, eid in entity_map.items():
        by_entity[str(eid)].append(str(pid))
    for pids in by_entity.values():
        if len(pids) < 2:
            continue
        for a, b in combinations(sorted(pids), 2):
            true_pairs.add((a, b))

    if not true_pairs:
        return {"blocking_recall": 1.0, "true_duplicate_pairs": 0, "recalled_pairs": 0}

    recalled = len(true_pairs & candidate_pairs)
    return {
        "blocking_recall": recalled / len(true_pairs),
        "true_duplicate_pairs": len(true_pairs),
        "recalled_pairs": recalled,
        "candidate_pairs": len(candidate_pairs),
    }


def block_stats(blocks: dict[str, list[str]]) -> BlockStats:
    sizes = [len(m) for m in blocks.values()]
    pairs = sum(len(m) * (len(m) - 1) // 2 for m in blocks.values())
    return BlockStats(
        total_blocks=len(blocks),
        total_pairs_in_blocks=pairs,
        max_block_size=max(sizes) if sizes else 0,
        candidate_pairs=len(candidate_pairs_from_blocks(blocks)),
    )
