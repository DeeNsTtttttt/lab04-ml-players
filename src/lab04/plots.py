"""Графики результатов в results/ (все подписи по-русски, шрифт DejaVu Sans кириллицу держит)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # без дисплея: графики пишутся в файл и из скрипта, и из ноутбука

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parents[2] / "results"


def _save(fig, name: str, results: Path = RESULTS) -> Path:
    results.mkdir(parents=True, exist_ok=True)
    path = results / name
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def silhouette_curve(scores: dict[int, float], name="silhouette.png", results: Path = RESULTS) -> Path:
    """Выбор k: silhouette по числу кластеров."""
    ks = list(scores)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(ks, [scores[k] for k in ks], marker="o")
    best = max(scores, key=scores.get)
    ax.axvline(best, color="tab:red", ls="--", lw=1)
    ax.annotate(f"лучшее k = {best}", (best, scores[best]), textcoords="offset points", xytext=(6, 8))
    ax.set(xlabel="число кластеров k", ylabel="silhouette", title="Сколько стилей выделяет KMeans")
    ax.set_xticks(ks)
    return _save(fig, name, results)


def clusters_2d(coords, labels, explained, name="clusters_pca.png", results: Path = RESULTS) -> Path:
    """Кластеры в 2D (PCA) — обязательная визуализация сегментов."""
    lab = np.asarray(labels)
    k = int(lab.max()) + 1
    colors = [plt.cm.tab10(i / max(k - 1, 1)) for i in range(k)]
    counts = pd.Series(lab).value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 5))
    for c in range(k):
        m = lab == c
        ax.scatter(coords[m, 0], coords[m, 1], s=14, alpha=0.75, color=colors[c],
                   label=f"кластер {c} — {counts[c]} игроков")
    ax.set(xlabel=f"ПК-1 ({explained[0]:.0%} дисперсии)",
           ylabel=f"ПК-2 ({explained[1]:.0%} дисперсии)",
           title="Стили игроков: кластеры KMeans в 2D (PCA)")
    ax.legend(loc="upper left", fontsize=9, framealpha=0.9)
    return _save(fig, name, results)


def cluster_heatmap(z: pd.DataFrame, top: int = 12, name="clusters_profile.png", results: Path = RESULTS) -> Path:
    """Профиль кластеров: отклонение средних признаков от общего среднего, в сигмах."""
    cols = z.reindex(columns=[c for c in z.columns if c not in ("доля", "игроков")])
    order = cols.abs().mean().sort_values(ascending=False).index[:top]
    data = cols[order]
    fig, ax = plt.subplots(figsize=(max(7, 0.6 * len(order) + 3), 1.4 + 0.5 * len(data)))
    im = ax.imshow(data.to_numpy(dtype=float), cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
    ax.set(xticks=range(len(order)), yticks=range(len(data)),
           xticklabels=[c.replace("_", "\n") for c in order], yticklabels=data.index,
           title="Чем кластеры отличаются от среднего игрока (в сигмах)")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data.to_numpy()[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=7,
                        color="black" if abs(v) < 1.2 else "white")
    fig.colorbar(im, ax=ax, label="σ от среднего", shrink=0.8)
    return _save(fig, name, results)


def feature_importances(imp: pd.Series, title="Важность признаков (RandomForest)",
                        name="feature_importance.png", results: Path = RESULTS) -> Path:
    """Горизонтальная гистограмма важностей — обязательный график задачи."""
    s = imp.sort_values()
    fig, ax = plt.subplots(figsize=(7, max(4, 0.32 * len(s) + 1.5)))
    ax.barh(s.index, s.to_numpy(), color="tab:blue")
    ax.set(xlabel="важность (среднее уменьшение примеси)", ylabel="", title=title)
    ax.grid(axis="x", alpha=0.3)
    return _save(fig, name, results)


def roc_curves(probs: dict[str, np.ndarray], y, name="churn_roc.png", results: Path = RESULTS) -> Path:
    """ROC для всех моделей на одном графике (out-of-fold вероятности)."""
    from lab04.models import roc_points

    fig, ax = plt.subplots(figsize=(6.2, 5))
    for name_, p in probs.items():
        fpr, tpr, auc = roc_points(y, p)
        ax.plot(fpr, tpr, lw=2, label=f"{name_} — AUC {auc:.3f}")
    ax.plot([0, 1], [0, 1], ls="--", c="gray", lw=1, label="случайное угадывание — 0.50")
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate",
           title="Churn: ROC по out-of-fold вероятностям (порог задачи — 0.70)")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    return _save(fig, name, results)


def leak_bars(rows: pd.DataFrame, name="churn_leak.png", results: Path = RESULTS) -> Path:
    """Сколько стоит утечка: честная постановка против признаков «весь период»."""
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    labels = rows["вариант признаков"]
    bars = ax.barh(labels, rows["ROC-AUC"], color=["tab:green", "tab:orange", "tab:red"][: len(rows)])
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.axvline(0.70, color="k", ls="--", lw=1)
    ax.text(0.70, len(rows) - 0.4, " порог 0.70", fontsize=9)
    ax.set(xlabel="ROC-AUC", xlim=(0, 1.06), title="Утечка целевой переменной: честные признаки против подсмотренных")
    ax.invert_yaxis()
    return _save(fig, name, results)


def activity_by_churn(df: pd.DataFrame, obs_end: int, name="activity_by_churn.png",
                      results: Path = RESULTS) -> Path:
    """Проверка метки: как расходится активность ушедших и оставшихся по дням."""
    returned = set(df.loc[df.day >= obs_end, "player_id"])
    per_day = (df.assign(ушёл=~df.player_id.isin(returned))
                 .groupby(["ушёл", "day"]).player_id.nunique()
                 .unstack(0))
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for col, style in ((True, "-"), (False, "-")):
        if col in per_day.columns:
            ax.plot(per_day.index, per_day[col], style, marker="o", ms=3,
                    label="ушёл в окне метки" if col else "остался")
    ax.axvline(obs_end - 0.5, color="k", ls="--", lw=1)
    ax.text(obs_end - 0.3, ax.get_ylim()[1] * 0.9, " граница окна наблюдения", fontsize=9)
    ax.set(xlabel="день", ylabel="игроков в игре", title="Активность по дням: метку видно до границы окна")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    return _save(fig, name, results)
