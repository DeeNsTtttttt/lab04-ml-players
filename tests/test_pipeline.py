"""Тесты пайплайна ЛР 4.

Отдельно проверяется то, на чём работа ломается чаще всего: признаки не должны подглядывать
в окно метки, а честная метрика — быть выше порога 0.70 без подглядывания.
"""

import numpy as np
import pandas as pd
import pytest

from lab04.features import (
    DEFAULT_OBS_END,
    HORIZON,
    RECENCY_COLUMNS,
    SERVICE_COLUMNS,
    STYLE_DROP,
    build_dataset,
    churn_label,
    player_features,
    player_features_leaky,
    player_features_window,
    style_features,
)
from lab04.make_dataset import make
from lab04.models import ari_vs_archetype, churn_model, cluster, cluster_profile, precision_at_top, recall_at_top

OBS = DEFAULT_OBS_END


@pytest.fixture(scope="module")
def df():
    return make(n_players=600, seed=7)


# ---------- признаки и окно наблюдения ----------

def test_features_count_and_no_service_columns(df):
    X, y, _ = build_dataset(df)
    assert X.shape[1] >= 10, "по заданию нужно минимум 10 признаков на игрока"
    assert not set(X.columns) & set(SERVICE_COLUMNS), "правда генератора не должна попадать в признаки"
    assert not X.isna().any().any(), "пропуски в признаках убивают модель молча"
    assert (X.index == y.index).all()


def test_window_features_ignore_sessions_after_boundary(df):
    """Сессии после границы окна не могут менять признаки — иначе это утечка."""
    before = player_features_window(df, obs_end=OBS, horizon=HORIZON)
    with_future = pd.concat([df, df[df.day >= OBS].assign(day=OBS + 3)], ignore_index=True)
    after = player_features_window(with_future, obs_end=OBS, horizon=HORIZON)
    pd.testing.assert_frame_equal(before.loc[after.index], after)


def test_style_features_drop_recency(df):
    assert not set(style_features(df).columns) & set(STYLE_DROP)


def test_recency_feature_bounded_by_window(df):
    X = player_features_window(df, obs_end=OBS, horizon=HORIZON)
    assert X["last_day_obs"].max() < OBS
    assert X["days_since_last"].between(0, OBS - 1).all()


# ---------- метка ----------

def test_churn_label_semantics():
    df = pd.DataFrame({
        "player_id": ["a", "a", "b", "b", "c"],
        "session_id": ["a0", "a1", "b0", "b1", "c0"],
        "day": [1, 10, 2, OBS + 1, OBS + 5],
    })
    y = churn_label(df, obs_end=OBS, horizon=HORIZON)
    assert y["a"] == 1, "игрок, пропавший до границы окна, — ушедший"
    assert y["b"] == 0, "игрок, вернувшийся в окне метки, — не ушедший"
    assert "c" not in y, "у игрока без истории в окне наблюдения предсказывать нечего"


def test_label_matches_generator_truth(df):
    """Поведенческая метка и флаг генератора расходятся ровно на «поздно ушедших» — это ожидаемо."""
    _, y, meta = build_dataset(df)
    agree = (y.values == meta["churned_gen"].values).mean()
    assert 0.75 < agree < 1.0


# ---------- churn ----------

def test_honest_churn_meets_bar(df):
    X, y, _ = build_dataset(df)
    _, auc = churn_model(X, y)
    assert auc >= 0.70, f"по заданию ROC-AUC должен быть не ниже 0.70, получили {auc:.3f}"


def test_leak_inflates_auc(df):
    X, y, _ = build_dataset(df)
    _, auc_honest = churn_model(X, y)
    _, auc_window_leak = churn_model(player_features(df).loc[y.index], y)
    _, auc_answer_leak = churn_model(player_features_leaky(df).loc[y.index], y)
    assert auc_window_leak > auc_honest and auc_answer_leak > auc_honest


def test_auc_survives_without_recency(df):
    X, y, _ = build_dataset(df)
    _, auc = churn_model(X.drop(columns=list(RECENCY_COLUMNS)), y)
    assert auc >= 0.70, "метрика не должна держаться только на давности последней сессии"


def test_precision_and_recall_at_top():
    y = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    perfect = np.array([0.9, 0.1, 0.8, 0.2, 0.7, 0.3, 0.6, 0.4])
    reversed_ = 1 - perfect
    assert precision_at_top(perfect, y, share=0.5) == 1.0
    assert precision_at_top(reversed_, y, share=0.5) == 0.0
    assert recall_at_top(perfect, y, share=0.5) == 1.0
    assert 0.0 <= precision_at_top(np.random.default_rng(0).random(8), y) <= 1.0


# ---------- кластеризация ----------

def test_cluster_recovers_archetypes(df):
    X = style_features(df)
    k, scores, labels = cluster(X)
    assert 2 <= k <= 7
    assert set(scores) == set(range(2, 8))
    ari = ari_vs_archetype(labels, df.groupby("player_id").archetype.first().reindex(X.index))
    assert ari > 0.5, "кластеры должны хотя бы частично совпадать с заложенными архетипами"


def test_cluster_profile_shape(df):
    X = style_features(df)
    _, _, labels = cluster(X)
    means, z = cluster_profile(X, labels)
    assert len(means) == len(set(labels))
    assert {"доля", "игроков"} <= set(means.columns)
    assert abs(means["доля"].sum() - 1.0) < 1e-6
    assert np.isfinite(z.to_numpy(dtype=float)).all()


def test_end_to_end_small():
    df = make(n_players=150, seed=1)
    f = player_features(df)
    assert f.shape[1] >= 10
    k, _, labels = cluster(f)
    assert 2 <= k <= 7 and len(labels) == len(f)
    y = df.groupby("player_id").churned.max().loc[f.index]
    _, auc = churn_model(f, y)
    assert auc > 0.5
