"""Pairwise similarity features between two profile rows."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler

from src.data.schema import SITE_ID_PREFIXES


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _site_union_jaccard(sites_a: dict, sites_b: dict) -> float:
    all_a: set[str] = set()
    all_b: set[str] = set()
    for prefix in SITE_ID_PREFIXES:
        all_a |= sites_a.get(prefix, set())
        all_b |= sites_b.get(prefix, set())
    return _jaccard(all_a, all_b)


def _flag_jaccard(flags_a: set, flags_b: set) -> float:
    return _jaccard(flags_a, flags_b)


def _scalar(value: Any, default: Any = "") -> Any:
    """Coerce a single cell value; .loc on duplicate index returns a Series."""
    if isinstance(value, pd.Series):
        if value.empty:
            return default
        value = value.iloc[0]
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return default
    return value


def _text(value: Any) -> str:
    s = str(_scalar(value, "")).strip()
    return s


def _suffix_similarity(suf_a: str, suf_b: str) -> float:
    if not suf_a or not suf_b:
        return 0.0
    if suf_a == suf_b:
        return 1.0
    return JaroWinkler.normalized_similarity(suf_a, suf_b)


def compute_pair_features(row_a: pd.Series, row_b: pd.Series) -> dict[str, float]:
    fn_a, fn_b = _text(row_a.get("first_name_norm")), _text(row_b.get("first_name_norm"))
    ln_a, ln_b = _text(row_a.get("last_name_norm")), _text(row_b.get("last_name_norm"))

    el_a, el_b = _text(row_a.get("email_local")), _text(row_b.get("email_local"))
    ed_a, ed_b = _text(row_a.get("email_domain")), _text(row_b.get("email_domain"))

    ph_a, ph_b = _text(row_a.get("phone_digits")), _text(row_b.get("phone_digits"))
    email_a, email_b = _text(row_a.get("email_norm")), _text(row_b.get("email_norm"))
    op_a, op_b = _text(row_a.get("phone_operator")), _text(row_b.get("phone_operator"))
    bday_a, bday_b = _text(row_a.get("birthday_norm")), _text(row_b.get("birthday_norm"))
    by_a, by_b = _scalar(row_a.get("birth_year")), _scalar(row_b.get("birth_year"))
    bm_a, bm_b = _scalar(row_a.get("birth_month")), _scalar(row_b.get("birth_month"))
    sex_a, sex_b = _text(row_a.get("sex_norm")), _text(row_b.get("sex_norm"))
    city_a, city_b = _text(row_a.get("city")), _text(row_b.get("city"))
    snd_a, snd_b = _text(row_a.get("last_name_soundex")), _text(row_b.get("last_name_soundex"))
    flags_a = _scalar(row_a.get("fs_flags"), set())
    flags_b = _scalar(row_b.get("fs_flags"), set())
    sites_a = _scalar(row_a.get("fs_sites"), {})
    sites_b = _scalar(row_b.get("fs_sites"), {})

    features: dict[str, float] = {
        "first_name_jw": JaroWinkler.normalized_similarity(fn_a, fn_b) if fn_a and fn_b else 0.0,
        "last_name_jw": JaroWinkler.normalized_similarity(ln_a, ln_b) if ln_a and ln_b else 0.0,
        "full_name_ratio": fuzz.token_sort_ratio(f"{fn_a} {ln_a}", f"{fn_b} {ln_b}") / 100.0,
        "email_local_jw": JaroWinkler.normalized_similarity(el_a, el_b) if el_a and el_b else 0.0,
        "email_domain_match": float(ed_a == ed_b and bool(ed_a)),
        "email_exact_match": float(email_a == email_b and bool(el_a)),
        "phone_exact_match": float(ph_a == ph_b and bool(ph_a)),
        "phone_operator_match": float(op_a == op_b and bool(op_a)),
        "phone_suffix_sim": _suffix_similarity(
            _text(row_a.get("phone_suffix")), _text(row_b.get("phone_suffix"))
        ),
        "birthday_exact_match": float(bday_a == bday_b and bool(bday_a)),
        "birth_year_match": float(by_a == by_b and by_a not in ("", None)),
        "birth_month_match": float(bm_a == bm_b and bm_a not in ("", None)),
        "sex_match": float(sex_a == sex_b and bool(sex_a)),
        "city_match": float(city_a == city_b and bool(city_a)),
        "fs_flags_jaccard": _flag_jaccard(flags_a, flags_b),
        "fs_sites_jaccard": _site_union_jaccard(sites_a, sites_b),
        "last_name_soundex_match": float(snd_a == snd_b and bool(ln_a)),
    }
    return features


FEATURE_NAMES = list(compute_pair_features(pd.Series({"first_name_norm": "a"}), pd.Series({"first_name_norm": "b"})).keys())


def pairs_to_feature_matrix(
    profiles: pd.DataFrame,
    pairs: list[tuple[str, str]],
    profile_id_col: str = "profile_id",
) -> tuple[pd.DataFrame, list[tuple[str, str]]]:
    unique = profiles.drop_duplicates(subset=[profile_id_col], keep="last")
    indexed = unique.set_index(profile_id_col)
    rows: list[dict[str, Any]] = []
    kept: list[tuple[str, str]] = []
    for a, b in pairs:
        if a not in indexed.index or b not in indexed.index:
            continue
        row_a = indexed.loc[a]
        row_b = indexed.loc[b]
        if isinstance(row_a, pd.DataFrame):
            row_a = row_a.iloc[-1]
        if isinstance(row_b, pd.DataFrame):
            row_b = row_b.iloc[-1]
        feats = compute_pair_features(row_a, row_b)
        feats["profile_id_a"] = a
        feats["profile_id_b"] = b
        rows.append(feats)
        kept.append((a, b))
    if not rows:
        return pd.DataFrame(columns=FEATURE_NAMES), []
    return pd.DataFrame(rows), kept
