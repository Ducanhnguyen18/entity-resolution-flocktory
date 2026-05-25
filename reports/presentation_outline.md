# Презентация (10–15 слайдов) — план

1. **Титул** — команда, кейс Flocktory ER  
2. **Проблема** — дубликаты, влияние на LTV/персонализацию/фрод  
3. **Данные** — 187k профилей, поля, разбиение train/val/test  
4. **EDA** — доля multi_profile, пропуски, паттерны дубликатов  
5. **Подход** — схема пайплайна (blocking → features → ML → clusters)  
6. **Предобработка** — телефоны, email, fs_features  
7. **Blocking** — стратегии, recall blocking, trade-off размер блока  
8. **Feature engineering** — таблица признаков  
9. **Модель** — LightGBM + калибровка, почему не только rules  
10. **Метрики** — P/R/F1 pairs и clusters на test  
11. **Пороги** — auto vs manual review, примеры ошибок FP/FN  
12. **Демо** — Streamlit, сценарий support  
13. **Внедрение** — batch → near-line, мониторинг  
14. **Roadmap** — Spark, human-in-the-loop, активное обучение  
15. **Q&A**
