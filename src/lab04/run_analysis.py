"""Воспроизводимый прогон всей ЛР 4: признаки → кластеры → churn → графики и метрики.

Запуск: `python src/lab04/run_analysis.py` (или `make analyze`). Все числа, попавшие в
отчёт, пересчитываются отсюда; ноутбук вызывает те же функции и показывает те же артефакты.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # импорты из src/ без установки пакета

import pandas as pd

from lab04 import plots
from lab04.features import (
    DEFAULT_OBS_END,
    HORIZON,
    RECENCY_COLUMNS,
    build_dataset,
    player_features,
    player_features_leaky,
    style_features,
)
from lab04.make_dataset import make
from lab04.models import ari_vs_archetype, churn_baselines, churn_model, cluster, cluster_profile, pca_2d

DATA = Path(__file__).resolve().parents[2] / "data" / "events.csv"
RESULTS = Path(__file__).resolve().parents[2] / "results"
IMG = Path(__file__).resolve().parents[2] / "docs" / "img"


def load_events() -> pd.DataFrame:
    """Берёт events.csv, а если его нет — генерирует синтетику тем же сидом."""
    if DATA.exists():
        return pd.read_csv(DATA)
    df = make()
    DATA.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA, index=False)
    return df


def clustering_stage(df: pd.DataFrame) -> dict:
    """Шаг 3: стили игры. Кластеризация по всей карьере, k по silhouette, профиль и ARI."""
    X = style_features(df)
    k, scores, labels = cluster(X)
    means, z = cluster_profile(X, labels)
    coords, explained = pca_2d(X)
    plots.silhouette_curve(scores, "silhouette.png", RESULTS)
    plots.clusters_2d(coords, labels, explained, "clusters_pca.png", RESULTS)
    plots.cluster_heatmap(z, name="clusters_profile.png", results=RESULTS)
    means.round(3).to_csv(RESULTS / "cluster_means.csv", encoding="utf-8")
    z.to_csv(RESULTS / "cluster_zscores.csv", encoding="utf-8")
    return {"k": k, "silhouette": scores, "labels": labels, "means": means, "z": z,
            "ari": ari_vs_archetype(labels, df.groupby("player_id").archetype.first().reindex(X.index)),
            "features": list(X.columns)}


def churn_stage(df: pd.DataFrame, obs_end: int = DEFAULT_OBS_END) -> dict:
    """Шаги 4-5: честный churn, абляция признаков давности, сравнение с утечкой, важности."""
    X, y, meta = build_dataset(df, obs_end=obs_end, horizon=HORIZON)
    table, probs = churn_baselines(X, y)
    plots.roc_curves(probs, y, "churn_roc.png", RESULTS)
    table.to_csv(RESULTS / "churn_models.csv", index=False, encoding="utf-8")

    # Абляция: насколько держится метрика без «давности» (признаков у границы окна).
    from lab04.models import churn_model as _rf
    _, auc_no_recency = _rf(X.drop(columns=list(RECENCY_COLUMNS)), y)
    _, auc_recency_only = _rf(X[list(RECENCY_COLUMNS)], y)

    # Утечка: те же модели на признаках, которые видят окно метки.
    X_window_leak = player_features(df).loc[y.index]
    X_answer_leak = player_features_leaky(df).loc[y.index]
    leak_rows = []
    for name, Xleak in [("честно: окно наблюдения 0-19", X),
                        ("утечка: признаки по всем 30 дням", X_window_leak),
                        ("утечка: столбец-ответ в признаках", X_answer_leak)]:
        t, _ = churn_baselines(Xleak, y)
        leak_rows.append({"вариант признаков": name, "ROC-AUC": float(t["ROC-AUC"].max())})
    leak = pd.DataFrame(leak_rows)
    plots.leak_bars(leak, "churn_leak.png", RESULTS)
    leak.to_csv(RESULTS / "churn_leak.csv", index=False, encoding="utf-8")

    model, _ = churn_model(X, y)
    imp = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    plots.feature_importances(imp, name="feature_importance.png", results=RESULTS)
    imp.round(4).to_csv(RESULTS / "feature_importance.csv", encoding="utf-8")
    plots.activity_by_churn(df, obs_end, "activity_by_churn.png", RESULTS)
    X.join(y).to_csv(RESULTS / "churn_dataset.csv", encoding="utf-8")
    return {"X": X, "y": y, "meta": meta, "table": table, "probs": probs, "leak": leak,
            "auc_no_recency": auc_no_recency, "auc_recency_only": auc_recency_only, "importance": imp}


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    df = load_events()
    cl = clustering_stage(df)
    ch = churn_stage(df)
    lines = [
        "# Метрики ЛР 4 (пересчитано `python src/lab04/run_analysis.py`)",
        "",
        f"- событий: {len(df)}, игроков: {df.player_id.nunique()}, дней: {df.day.min()}–{df.day.max()}",
        f"- кластеризация: k = {cl['k']}, silhouette = {max(cl['silhouette'].values()):.3f}, "
        f"ARI против архетипа = {cl['ari']:.3f}",
        f"- churn (окно наблюдения 0–{DEFAULT_OBS_END - 1}, метка {DEFAULT_OBS_END}–{HORIZON - 1}, "
        f"доля ушедших {ch['y'].mean():.1%}):",
    ]
    lines += [f"  - {r['Модель']}: ROC-AUC {r['ROC-AUC']:.3f}, "
              f"Precision@top-20 % {r['Precision@top-20 %']:.3f}, "
              f"Recall в топ-20 % {r['Recall в топ-20 %']:.1%}"
              for _, r in ch["table"].iterrows()]
    lines += [
        f"- без признаков давности (last_day_obs, days_since_last): ROC-AUC {ch['auc_no_recency']:.3f}; "
        f"только они: {ch['auc_recency_only']:.3f}",
        "- утечка: " + "; ".join(f"{r['вариант признаков']} → {r['ROC-AUC']:.3f}" for _, r in ch["leak"].iterrows()),
        "- топ-3 важных признака: " + ", ".join(f"{k2} ({v:.3f})" for k2, v in ch["importance"].head(3).items()),
        "",
        "Файлы: silhouette.png, clusters_pca.png, clusters_profile.png, churn_roc.png, "
        "churn_leak.png, churn_leak.csv, churn_models.csv, feature_importance.png/.csv, "
        "cluster_means.csv, cluster_zscores.csv, activity_by_churn.png, churn_dataset.csv",
    ]
    text = "\n".join(lines) + "\n"
    (RESULTS / "metrics.md").write_text(text, encoding="utf-8")
    for name in ("silhouette.png", "clusters_pca.png", "clusters_profile.png", "churn_roc.png",
                 "churn_leak.png", "activity_by_churn.png", "feature_importance.png"):
        (IMG / name).write_bytes((RESULTS / name).read_bytes())  # копии для отчёта (docs/report.md)
    print(text)


if __name__ == "__main__":
    main()
