"""Normalize PII fields and parse nested feature columns."""

from __future__ import annotations

import json
import re
from typing import Any

import pandas as pd

from src.data import schema as S
from src.data.schema import SITE_ID_PREFIXES

_DIGITS = re.compile(r"\D+")
_EMAIL = re.compile(r"^([^@]+)@(.+)$")


def normalize_phone(phone: Any) -> str:
    if phone is None or (isinstance(phone, float) and pd.isna(phone)):
        return ""
    digits = _DIGITS.sub("", str(phone))
    if digits.startswith("8") and len(digits) == 11:
        digits = "7" + digits[1:]
    if len(digits) == 10:
        digits = "7" + digits
    return digits


def phone_country_operator(digits: str) -> tuple[str, str]:
    if len(digits) < 4:
        return "", ""
    if digits.startswith("7") and len(digits) >= 11:
        return digits[:1], digits[1:4]
    return digits[:3], digits[3:6] if len(digits) >= 6 else ""


def normalize_email(email: Any) -> tuple[str, str, str]:
    if email is None or (isinstance(email, float) and pd.isna(email)):
        return "", "", ""
    text = str(email).strip().lower()
    m = _EMAIL.match(text)
    if not m:
        return text, "", ""
    local, domain = m.group(1), m.group(2)
    return text, local, domain


def normalize_name(name: Any) -> str:
    if name is None or (isinstance(name, float) and pd.isna(name)):
        return ""
    return re.sub(r"\s+", " ", str(name).strip().lower())


def normalize_birthday(bday: Any) -> tuple[str, str, str]:
    if bday is None or (isinstance(bday, float) and pd.isna(bday)):
        return "", "", ""
    ts = pd.to_datetime(bday, errors="coerce")
    if pd.isna(ts):
        return "", "", ""
    return ts.strftime("%Y-%m-%d"), str(ts.month), str(ts.year)


def parse_fs_features(items: list[str]) -> dict[str, Any]:
    flags: set[str] = set()
    site_sets: dict[str, set[str]] = {p: set() for p in SITE_ID_PREFIXES}
    categories: dict[str, str] = {}

    for raw in items or []:
        if ":" in raw:
            key, val = raw.split(":", 1)
            key = key.strip()
            val = val.strip()
            matched = False
            for prefix in SITE_ID_PREFIXES:
                if key == prefix or key.startswith(prefix):
                    site_sets[prefix].add(val)
                    matched = True
                    break
            if not matched:
                categories[key] = val
        else:
            flags.add(raw.strip())

    return {"flags": flags, "sites": site_sets, "categories": categories}


def parse_realtime_features(raw: Any) -> dict[str, Any]:
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return {}
    if isinstance(raw, dict):
        return raw
    try:
        return json.loads(str(raw))
    except json.JSONDecodeError:
        return {}


def _soundex_ru_approx(name: str) -> str:
    """Lightweight phonetic key for blocking (Latin translit heuristic)."""
    if not name:
        return ""
    tr = str.maketrans(
        "абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
        "abvgdeejzijklmnoprstufhzcss_y_eua",
    )
    s = name.lower().translate(tr)
    s = re.sub(r"[^a-z]", "", s)
    if not s:
        return ""
    code = s[0].upper()
    mapping = "BPFTVKDTDTDTDTDTDTDT"
    prev = ""
    for ch in s[1:]:
        digit = ""
        if ch in "bfpv":
            digit = "1"
        elif ch in "cgjkqsxz":
            digit = "2"
        elif ch in "dt":
            digit = "3"
        elif ch in "l":
            digit = "4"
        elif ch in "mn":
            digit = "5"
        elif ch in "r":
            digit = "6"
        if digit and digit != prev:
            code += digit
        prev = digit
    return (code + "000")[:4]


def enrich_profiles(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    phones = out[S.PHONE].map(normalize_phone)
    out["phone_digits"] = phones
    out["phone_country"] = phones.map(lambda p: phone_country_operator(p)[0])
    out["phone_operator"] = phones.map(lambda p: phone_country_operator(p)[1])
    out["phone_suffix"] = phones.map(lambda p: p[4:] if len(p) > 4 else p)

    emails = out[S.EMAIL].map(normalize_email)
    out["email_norm"] = emails.map(lambda x: x[0])
    out["email_local"] = emails.map(lambda x: x[1])
    out["email_domain"] = emails.map(lambda x: x[2])

    out["first_name_norm"] = out[S.FIRST_NAME].map(normalize_name)
    out["last_name_norm"] = out[S.LAST_NAME].map(normalize_name)
    out["last_name_soundex"] = out["last_name_norm"].map(_soundex_ru_approx)

    bdays = out[S.BIRTHDAY].map(normalize_birthday)
    out["birthday_norm"] = bdays.map(lambda x: x[0])
    out["birth_month"] = bdays.map(lambda x: x[1])
    out["birth_year"] = bdays.map(lambda x: x[2])

    out["sex_norm"] = out[S.SEX].fillna("").astype(str).str.strip().str.upper()

    if S.FS_FEATURES in out.columns:
        parsed = out[S.FS_FEATURES].map(parse_fs_features)
        out["fs_parsed"] = parsed
        out["fs_flags"] = parsed.map(lambda d: d["flags"])
        out["fs_sites"] = parsed.map(lambda d: d["sites"])
    else:
        out["fs_parsed"] = [{} for _ in range(len(out))]
        out["fs_flags"] = [set() for _ in range(len(out))]
        out["fs_sites"] = [{} for _ in range(len(out))]

    if S.REALTIME in out.columns:
        out["rt_parsed"] = out[S.REALTIME].map(parse_realtime_features)
        out["city"] = out["rt_parsed"].map(lambda d: str(d.get("city", "")).strip().lower())
    else:
        out["rt_parsed"] = [{} for _ in range(len(out))]
        out["city"] = ""

    out["email_local_prefix"] = out["email_local"].map(lambda s: s[:3] if s else "")
    return out
