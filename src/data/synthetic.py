"""Generate a small synthetic dataset for local pipeline testing (no NDA data)."""

from __future__ import annotations

import argparse
import json
import random
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import schema as S

DOMAINS = ["gmail.com", "yandex.ru", "mail.ru", "icloud.com"]
CITIES = ["Москва", "Санкт-Петербург", "Казань", "Новосибирск"]
FIRST = ["Иван", "Мария", "Алексей", "Елена", "Дмитрий", "Анна"]
LAST = ["Иванов", "Петрова", "Сидоров", "Козлова", "Смирнов", "Волкова"]


def _phone(seed: int) -> str:
    rng = random.Random(seed)
    return f"+7{rng.randint(900, 999)}{rng.randint(1000000, 9999999)}"


def _email(local: str, domain: str) -> str:
    return f"{local}@{domain}"


def _entity_profiles(entity_id: str, n_profiles: int, rng: random.Random) -> list[dict]:
    base_fn = rng.choice(FIRST)
    base_ln = rng.choice(LAST)
    domain = rng.choice(DOMAINS)
    phone = _phone(hash(entity_id) % 10_000_000)
    bday = date(1980 + rng.randint(0, 25), rng.randint(1, 12), rng.choice([1, 15, 28]))
    city = rng.choice(CITIES)
    rows = []
    for i in range(n_profiles):
        pid = f"p_{entity_id}_{i}"
        fn = base_fn if rng.random() > 0.3 else rng.choice(FIRST)
        ln = base_ln if rng.random() > 0.25 else rng.choice(LAST)
        em_local = f"user{hash(pid) % 10000}"
        if rng.random() > 0.5:
            em_local = em_local + str(rng.randint(1, 99))
        ph = phone if rng.random() > 0.4 else _phone(hash(pid) % 10_000_000)
        bd = bday if rng.random() > 0.2 else bday.replace(day=1)
        fs = [
            "is_gmail" if domain == "gmail.com" else "is_yandex",
            f"visited_365:{rng.randint(1000, 9999)}",
            f"has_account:{rng.randint(1000, 9999)}",
        ]
        rt = json.dumps({"city": city, "country": "RU", "visits": rng.randint(1, 50)}, ensure_ascii=False)
        rows.append(
            {
                S.PROFILE_ID: pid,
                S.ENTITY_ID: entity_id,
                S.ENTITY_TYPE: "multi_profile" if n_profiles > 1 else "single_profile",
                S.CREATED_AT: datetime(2024, 1, 1) + timedelta(days=rng.randint(0, 300)),
                S.FIRST_NAME: fn,
                S.LAST_NAME: ln,
                S.EMAIL: _email(em_local, domain),
                S.PHONE: ph,
                S.BIRTHDAY: bd.isoformat(),
                S.SEX: rng.choice(["M", "F", ""]),
                S.NON_PROCESSING: [],
                S.REALTIME: rt,
                S.FS_FEATURES: fs,
            }
        )
    return rows


def generate(n_entities: int = 800, multi_rate: float = 0.08, seed: int = 42) -> pd.DataFrame:
    rng = random.Random(seed)
    rows: list[dict] = []
    for i in range(n_entities):
        eid = f"e_{i}"
        n_prof = 2 if rng.random() < multi_rate else 1
        if rng.random() < multi_rate / 2:
            n_prof = 3
        rows.extend(_entity_profiles(eid, n_prof, rng))
    return pd.DataFrame(rows)


def split_and_save(df: pd.DataFrame, output_dir: Path) -> None:
    """Split by entity_id so all profiles of one person stay in one fold."""
    output_dir.mkdir(parents=True, exist_ok=True)
    entities = df[S.ENTITY_ID].unique().tolist()
    rng = random.Random(42)
    rng.shuffle(entities)
    n = len(entities)
    train_e = set(entities[: int(0.6 * n)])
    val_e = set(entities[int(0.6 * n) : int(0.8 * n)])
    test_e = set(entities[int(0.8 * n) :])

    for name, eset in [("train", train_e), ("validation", val_e), ("test", test_e)]:
        part = df[df[S.ENTITY_ID].isin(eset)]
        part.to_csv(output_dir / f"{name}.csv", index=False)
    print(f"Wrote {len(df)} events, {df[S.PROFILE_ID].nunique()} profiles -> {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic ER dataset")
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--n-entities", type=int, default=800)
    args = parser.parse_args()
    df = generate(n_entities=args.n_entities)
    split_and_save(df, args.output_dir)


if __name__ == "__main__":
    main()
