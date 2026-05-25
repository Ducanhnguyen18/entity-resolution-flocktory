"""Load event-level data and aggregate to one row per profile."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pandas as pd

from src.data import schema as S


def _parse_array_cell(value) -> list[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    if isinstance(value, list):
        return [str(x) for x in value]
    text = str(value).strip()
    if not text or text == "[]":
        return []
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, list):
            return [str(x) for x in parsed]
    except (ValueError, SyntaxError):
        pass
    return [text]


def _read_raw_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path, low_memory=False)
    raise ValueError(f"Unsupported dataset format: {path} (use .csv or .parquet)")


def load_events(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Place train/validation/test CSV or parquet under data/ "
            "or run: python scripts/prepare_parquet_splits.py"
        )
    df = _read_raw_table(path)
    if S.CREATED_AT in df.columns:
        df[S.CREATED_AT] = pd.to_datetime(df[S.CREATED_AT], errors="coerce")
    for col in (S.NON_PROCESSING, S.FS_FEATURES):
        if col in df.columns:
            df[col] = df[col].apply(_parse_array_cell)
    return df


def aggregate_profiles(events: pd.DataFrame) -> pd.DataFrame:
    """Keep the latest event per profile_id as the profile snapshot."""
    if events.empty:
        return events.copy()

    sort_cols = [S.PROFILE_ID]
    if S.CREATED_AT in events.columns:
        sort_cols.append(S.CREATED_AT)
    ordered = events.sort_values(sort_cols)
    profiles = ordered.groupby(S.PROFILE_ID, as_index=False).last()

    # entity labels are constant per profile
    for col in (S.ENTITY_ID, S.ENTITY_TYPE):
        if col in events.columns:
            first = events.groupby(S.PROFILE_ID)[col].first()
            profiles[col] = profiles[S.PROFILE_ID].map(first)

    return profiles.reset_index(drop=True)


def load_profiles(path: str | Path) -> pd.DataFrame:
    return aggregate_profiles(load_events(path))


def load_config(path: str | Path = "config.yaml") -> dict:
    import yaml

    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
