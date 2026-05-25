# entity-resolution-flocktory

Entity Resolution: матчинг и дедупликация профилей (Flocktory practicum).

Воспроизводимый пайплайн для поиска дубликатов клиентских профилей на маркетплейсе скидок: предобработка → blocking → feature engineering → модель матчинга → кластеризация → пороги auto/review.

Подробное описание полей датасета — в [dataset_description.md](dataset_description.md).

## Быстрый старт

```bash
cd /path/to/Flocktory
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# Синтетические данные (если NDA-датасет ещё не положен в data/)
python -m src.data.synthetic --output-dir data

# EDA
python scripts/run_eda.py

# Обучение + метрики на validation/test
python -m src.pipeline.run

# Демо-интерфейс
streamlit run app/streamlit_app.py
```

## Данные

Основной train-набор практикума — `split_label_train_V3.snappy.parquet` (события с разметкой `entity_id`).

```bash
# CSV для validation/test (hold-out по entity_id из train-файла)
python scripts/prepare_parquet_splits.py
```

Скрипт пишет `data/train.csv`, `data/validation.csv`, `data/test.csv` (разбиение по `entity_id`, без утечки между фолдами). Когда появятся отдельные parquet для val/test — укажите их в `config.yaml`.

Формат: события профилей (несколько строк на один `profile_id` допустимы). Пайплайн агрегирует **последнее событие** на профиль.

## Структура репозитория

```
src/
  data/           загрузка, синтетика
  preprocessing/  нормализация PII, парсинг fs/realtime
  blocking/       multi-key blocking, blocking recall
  features/       признаки пар
  matching/       LightGBM + калибровка
  clustering/     Union-Find, рекомендации merge
  evaluation/     P/R/F1 pairs & clusters
  pipeline/       CLI end-to-end
app/              Streamlit MVP
scripts/          EDA
reports/          технический отчёт, план презентации
config.yaml       пороги и пути
artifacts/        модель, метрики, графики EDA (генерируются)
```

## Пайплайн

| Этап | Содержание |
|------|------------|
| Предобработка | телефон → digits + operator prefix; email → local/domain; soundex фамилии; парсинг `fs_features`, `realtime_features` |
| Blocking | 5 ключей; пары только внутри блока; recall документируется |
| Признаки | string similarity, exact flags, Jaccard по site-id и флагам |
| Модель | LightGBM, баланс классов, isotonic calibration |
| Кластеры | Union-Find по рёбрам с score ≥ порога |
| Решение | auto_merge ≥ 0.92; manual_review ≥ 0.65 |

Настройки — в `config.yaml`.

## Метрики

После `python -m src.pipeline.run`:

- `artifacts/evaluation_summary.json` — pair/cluster метрики, blocking recall
- `artifacts/threshold_sweep_{split}.csv` — подбор порога
- `artifacts/predictions_{split}.csv` — пары с score и action

## Критерии кейса (чеклист)

- [x] EDA-скрипт с паттернами дубликатов и пропусков
- [x] Нормализация телефонов, email, имён
- [x] Blocking с измерением recall
- [x] Разнообразные признаки сходства
- [x] ML-модель + метрики на val/test
- [x] Кластеризация + пороги auto/review
- [x] README, requirements, воспроизводимый CLI
- [x] Streamlit demo
- [x] Техотчёт и план презентации

После получения реального датасета: перезапустите пайплайн и внесите метрики в `reports/technical_report.md`.

## Ограничения

- Не используются платные SaaS API entity resolution.
- Синтетика в репозитории — только для отладки; не публикуйте фрагменты NDA-данных.

## Лицензия / использование

Код и методология — для портфолио. Данные практикума — только в рамках NDA.
# entity-resolution-flocktory
# entity-resolution-flocktory
# entity-resolution-flocktory
