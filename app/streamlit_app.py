"""Streamlit demo: upload profiles batch, show duplicate candidates and merge recommendations."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import streamlit as st

from src.blocking.blockers import candidate_pairs_from_blocks, generate_blocks
from src.clustering.components import merge_recommendations
from src.data.load import aggregate_profiles, load_config
from src.features.pairwise import pairs_to_feature_matrix
from src.matching.model import DuplicateMatcher
from src.preprocessing.normalize import enrich_profiles

st.set_page_config(page_title="Flocktory ER Demo", layout="wide")
st.title("Матчинг и дедупликация профилей")
st.caption("Entity Resolution MVP — Flocktory practicum")

cfg = load_config()
model_path = Path(cfg["matching"]["model_path"])


@st.cache_resource
def load_matcher():
    if not model_path.exists():
        return None
    return DuplicateMatcher.load(model_path)


matcher = load_matcher()
if matcher is None:
    st.warning(
        "Модель не обучена. Выполните: `python -m src.pipeline.run` "
        "(предварительно положите данные в `data/` или сгенерируйте синтетику)."
    )

uploaded = st.file_uploader("Загрузите CSV с профилями (батч)", type=["csv"])
use_sample = st.checkbox("Использовать пример из test.csv", value=uploaded is None)

profiles = None
if uploaded:
    profiles = pd.read_csv(uploaded)
elif use_sample:
    test_path = Path(cfg["data"]["test_path"])
    if test_path.exists():
        profiles = pd.read_csv(test_path)
    else:
        st.info("Файл test.csv не найден. Сгенерируйте данные: `python -m src.data.synthetic`")

if profiles is not None and not profiles.empty:
    if "profile_id" not in profiles.columns:
        profiles = profiles.reset_index().rename(columns={"index": "profile_id"})

    # test.csv — события; как в пайплайне, одна строка на profile_id
    profiles = enrich_profiles(aggregate_profiles(profiles))
    blocks = generate_blocks(profiles, cfg["blocking"]["strategies"], cfg["blocking"]["max_block_size"])
    pairs = sorted(candidate_pairs_from_blocks(blocks))
    st.metric("Профилей в батче", len(profiles))
    st.metric("Кандидатных пар (после blocking)", len(pairs))

    if matcher and pairs:
        X, kept = pairs_to_feature_matrix(profiles, pairs)
        scores = matcher.predict_proba(X)
        scored = [(a, b, float(s)) for (a, b), s in zip(kept, scores)]
        recs = merge_recommendations(
            scored,
            auto_merge=cfg["thresholds"]["auto_merge"],
            manual_review=cfg["thresholds"]["manual_review"],
        )
        result = pd.DataFrame(
            [
                {
                    "profile_id_a": r.profile_id_a,
                    "profile_id_b": r.profile_id_b,
                    "match_probability": round(r.score, 4),
                    "recommendation": r.action,
                }
                for r in recs
                if r.action != "no_merge"
            ]
        ).sort_values("match_probability", ascending=False)

        st.subheader("Найденные дубликаты")
        st.dataframe(result, use_container_width=True)

        action_filter = st.multiselect(
            "Фильтр рекомендаций",
            ["auto_merge", "manual_review"],
            default=["auto_merge", "manual_review"],
        )
        filtered = result[result["recommendation"].isin(action_filter)]
        st.download_button(
            "Скачать CSV",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="duplicate_candidates.csv",
            mime="text/csv",
        )

        if st.checkbox("Показать детали пары"):
            idx = st.number_input("Строка", min_value=0, max_value=max(0, len(filtered) - 1), value=0)
            if len(filtered):
                row = filtered.iloc[int(idx)]
                a, b = row["profile_id_a"], row["profile_id_b"]
                st.write("Профиль A", profiles[profiles["profile_id"] == a].iloc[0].to_dict())
                st.write("Профиль B", profiles[profiles["profile_id"] == b].iloc[0].to_dict())
    elif not matcher:
        st.stop()
    else:
        st.success("Кандидатных пар не найдено (или blocking отфильтровал все).")

st.sidebar.markdown(
    """
### Пороги
- **auto_merge** ≥ {:.2f}
- **manual_review** ≥ {:.2f}
""".format(cfg["thresholds"]["auto_merge"], cfg["thresholds"]["manual_review"])
)
