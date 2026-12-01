"""Кластеризация стилей, churn-модели и метрики качества.

Разделение честное: кластеризация учится на всех днях (стиль — про всю карьеру), churn —
только на признаках из окна наблюдения (см. `features`). Для churn вероятности снимаются
out-of-fold при стратифицированной 5-fold валидации: одна случайная 75/25 выборка на 1200
игроках гуляет на ±0.02 AUC, а кривая и метрики ниже строятся по всем игрокам сразу.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, roc_auc_score, roc_curve, silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def cluster(X, k_range=range(2, 8), seed=42):
    """KMeans по z-признакам: k по silhouette. Возвращает (k, {k: silhouette}, метки)."""
    Xs = StandardScaler().fit_transform(X)
    scores = {k: silhouette_score(Xs, KMeans(k, n_init=10, random_state=seed).fit_predict(Xs)) for k in k_range}
    best = max(scores, key=scores.get)
    labels = KMeans(best, n_init=10, random_state=seed).fit_predict(Xs)
    return best, scores, labels


def churn_model(X, y, seed=42):
    """Одна модель RandomForest на случайном сплите (функция из стартера, оставлена как есть)."""
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
    m = RandomForestClassifier(300, random_state=seed).fit(Xtr, ytr)
    auc = roc_auc_score(yte, m.predict_proba(Xte)[:, 1])
    return m, auc


def churn_baselines(X, y, seed: int = 42, cv: int = 5) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Сравнение baseline (логистическая регрессия) и RandomForest на out-of-fold вероятностях.

    Возвращает таблицу метрик (ROC-AUC, Precision@top-20 %,recall, баланс) и словарь
    out-of-fold вероятностей по моделям — по ним строится ROC на общем графике.
    """
    models = {
        "Логистическая регрессия (baseline)": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
        "RandomForest (300 деревьев)": RandomForestClassifier(300, n_jobs=-1, random_state=seed),
    }
    splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed)
    rows, probs = [], {}
    for name, m in models.items():
        p = cross_val_predict(m, X, y, cv=splitter, method="predict_proba")[:, 1]
        rows.append({
            "Модель": name,
            "ROC-AUC": roc_auc_score(y, p),
            "Precision@top-20 %": precision_at_top(p, y, share=0.2),
            "Recall в топ-20 %": recall_at_top(p, y, share=0.2),
            "Порог (top-20 %)": float(np.quantile(p, 1 - 0.2)),
        })
        probs[name] = p
    return pd.DataFrame(rows).sort_values("ROC-AUC", ascending=False).reset_index(drop=True), probs


def precision_at_top(probs, y_true, share: float = 0.2) -> float:
    """Доля ушедших среди тех, кого модель поставила в начало списка риска (размер — share)."""
    probs, y = np.asarray(probs, dtype=float), np.asarray(y_true, dtype=int)
    n = max(1, int(round(len(y) * share)))
    top = np.argsort(-probs, kind="stable")[:n]
    return float(y[top].mean())


def recall_at_top(probs, y_true, share: float = 0.2) -> float:
    """Какая доля всех ушедших попала в начало списка риска (подсказка для кампании удержания)."""
    probs, y = np.asarray(probs, dtype=float), np.asarray(y_true, dtype=int)
    n = max(1, int(round(len(y) * share)))
    top = np.argsort(-probs, kind="stable")[:n]
    denom = int(y.sum())
    return float(y[top].sum() / denom) if denom else 0.0


def roc_points(y_true, probs):
    """Точки ROC-кривой для одной модели (fpr, tpr, auc)."""
    fpr, tpr, _ = roc_curve(y_true, probs)
    return fpr, tpr, float(roc_auc_score(y_true, probs))


def pca_2d(X, seed: int = 42):
    """Двумерная проекция z-признаков + доля объяснённой дисперсии по 2 компонентам."""
    Xs = StandardScaler().fit_transform(X)
    pca = PCA(n_components=2, random_state=seed).fit(Xs)
    return pca.transform(Xs), pca.explained_variance_ratio_


def cluster_profile(X: pd.DataFrame, labels) -> pd.DataFrame:
    """Средние значения по кластерам и их отклонение от общего среднего (в сигмах)."""
    lab = pd.Series(np.asarray(labels), index=X.index, name="cluster")
    means = X.groupby(lab).mean()
    z = (means - X.mean()) / X.std(ddof=0).replace(0, np.nan)
    out = means.copy()
    out.insert(0, "доля", (lab.value_counts(normalize=True).reindex(means.index)).round(3))
    out.insert(1, "игроков", lab.value_counts().reindex(means.index))
    return out, z.round(2)


def ari_vs_archetype(labels, archetype) -> float:
    """Согласование кластеров с архетипом генератора (признаки по нему не строились)."""
    a = pd.Series(np.asarray(archetype)).astype("category").cat.codes
    return float(adjusted_rand_score(a, np.asarray(labels)))
