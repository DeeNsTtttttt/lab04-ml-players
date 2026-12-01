# Метрики ЛР 4 (пересчитано `python src/lab04/run_analysis.py`)

- событий: 11993, игроков: 1200, дней: 0–29
- кластеризация: k = 3, silhouette = 0.298, ARI против архетипа = 0.973
- churn (окно наблюдения 0–19, метка 20–29, доля ушедших 26.9%):
  - Логистическая регрессия (baseline): ROC-AUC 0.915, Precision@top-20 % 0.833, Recall в топ-20 % 61.9%
  - RandomForest (300 деревьев): ROC-AUC 0.906, Precision@top-20 % 0.817, Recall в топ-20 % 60.7%
- без признаков давности (last_day_obs, days_since_last): ROC-AUC 0.887; только они: 0.865
- утечка: честно: окно наблюдения 0-19 → 0.915; утечка: признаки по всем 30 дням → 1.000; утечка: столбец-ответ в признаках → 1.000
- топ-3 важных признака: last_day_obs (0.158), days_since_last (0.134), activity_trend (0.092)

Файлы: silhouette.png, clusters_pca.png, clusters_profile.png, churn_roc.png, churn_leak.png, churn_leak.csv, churn_models.csv, feature_importance.png/.csv, cluster_means.csv, cluster_zscores.csv, activity_by_churn.png, churn_dataset.csv
