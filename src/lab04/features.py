"""Признаки на уровне игрока и честная постановка churn-задачи.

Два окна (главное против утечки целевой переменной):

    дни [0, obs_end)      — окно наблюдения: только по нему считаются признаки;
    дни [obs_end, horizon) — окно метки: ушёл = ни одной сессии в этом окне.

Признак «давность последней сессии» при такой разделке легален: он считает по окну
наблюдения и физически не видит окно метки. Если же признаки считать по всем 30 дням,
а метку брать из столбца генератора, модель получает AUC ~0.99 — этот вариант оставлен
в `player_features_leaky` ровно для того, чтобы показать подмену в числах (отчёт, раздел 5).
"""

import numpy as np
import pandas as pd

HORIZON = 30  # длительность наблюдаемого периода, дней
DEFAULT_OBS_END = 20  # границу 20/10 выбираем по логике задачи, а не по лучшей метке
#: Служебные столбцы «правды генератора»: в признаки не попадают никогда.
SERVICE_COLUMNS = ("archetype", "churned", "quit_day")
#: Признаки «давности» — на них держится основной прогноз, их оцениваем отдельно (абляция).
RECENCY_COLUMNS = ("last_day_obs", "days_since_last")
#: Для кластеризации стилей давность и динамику убираем: это про отток, а не про манеру играть.
STYLE_DROP = ("last_day_obs", "days_since_last", "activity_trend")

#: Человекочитаемое имя признака — один источник правды для ноутбука, отчёта и таблиц.
FEATURE_LABELS = {
    "n_sessions": "число сессий в окне",
    "avg_len": "средняя длительность сессии, с",
    "total_len": "суммарное время в игре, с",
    "kills_per_session": "убийств на сессию",
    "deaths_per_session": "смертей на сессию",
    "kd_ratio": "K/D со сглаживанием +1",
    "explored_mean": "доля открытой карты за сессию",
    "chats_per_session": "сообщений в чате на сессию",
    "active_days": "дней с хотя бы одной сессией",
    "last_day_obs": "номер последнего активного дня в окне наблюдения",
    "sessions_per_active_day": "сессий на активный день",
    "days_since_last": "дней тишины перед границей окна",
    "activity_trend": "сессии второй половины окна к первой",
    "len_trend": "наклон длительности сессии по дням",
    "deaths_trend": "наклон смертей за сессию по дням",
    "active_gap_mean": "средний интервал между активными днями",
    "chats_per_hour": "сообщений в час игры",
    "death_spike": "максимум смертей за сессию",
    "explored_std": "разброс доли открытой карты",
}


def player_features(df: pd.DataFrame) -> pd.DataFrame:
    """Базовые признаки по всей таблице (11 шт.). Без разбиения на окна — только для
    кластеризации стилей и для демонстрации утечки в churn."""
    g = df.groupby("player_id")
    f = pd.DataFrame({
        "n_sessions": g.session_id.nunique(),
        "avg_len": g.length_s.mean(),
        "total_len": g.length_s.sum(),
        "kills_per_session": g.kills.mean(),
        "deaths_per_session": g.deaths.mean(),
        "kd_ratio": (g.kills.sum() + 1) / (g.deaths.sum() + 1),
        "explored_mean": g.explored.mean(),
        "chats_per_session": g.chats.mean(),
        "active_days": g.day.nunique(),
        "last_day": g.day.max(),
    })
    f["sessions_per_active_day"] = f.n_sessions / f.active_days
    return f


def _slope(df: pd.DataFrame, x: str, y: str) -> pd.Series:
    """НаклонOLS y по x на игрока, векторно. При одной сессии наклон не определён → 0."""
    g = df.assign(_x=df[x], _y=df[y], _xy=df[x] * df[y], _xx=df[x] ** 2).groupby("player_id")
    n = g.size()
    sx, sy, sxy, sxx = g._x.sum(), g._y.sum(), g._xy.sum(), g._xx.sum()
    den = n * sxx - sx * sx
    return ((n * sxy - sx * sy) / den).where(den != 0, 0.0).fillna(0.0)


def player_features_window(df: pd.DataFrame, obs_end: int = DEFAULT_OBS_END,
                           horizon: int = HORIZON) -> pd.DataFrame:
    """18 признаков на игрока по сессиям из окна наблюдения [0, obs_end)."""
    w = df[df.day < obs_end]
    f = player_features(w).rename(columns={"last_day": "last_day_obs"})
    g = w.groupby("player_id")

    # Давность последней сессии относительно границы окна — главный честный сигнал ухода.
    f["days_since_last"] = (obs_end - 1) - f["last_day_obs"]
    # Динамика: вторая половина окна против первой (<=1 — игрок затухает).
    half = obs_end / 2.0
    early = w[w.day < half].groupby("player_id").size()
    late = w[w.day >= half].groupby("player_id").size()
    f["activity_trend"] = (late.reindex(f.index).fillna(0) + 1) / (early.reindex(f.index).fillna(0) + 1)
    # Тренды внутри карьеры: длина сессии и «жесть» (смерти) по дням.
    f["len_trend"] = _slope(w, "day", "length_s").reindex(f.index).fillna(0.0)
    f["deaths_trend"] = _slope(w, "day", "deaths").reindex(f.index).fillna(0.0)
    # Ритм: средний интервал между активными днями (1 — каждый день, больше — рваный ритм).
    gaps = g.day.apply(lambda d: np.mean(np.diff(sorted(d.unique()))) if d.nunique() > 1 else obs_end)
    f["active_gap_mean"] = gaps.reindex(f.index).fillna(obs_end).astype(float)
    # Интенсивность вместо объёма: чаты за час игры, максимум смертей за сессию, разброс исследования.
    f["chats_per_hour"] = g.chats.sum() / (g.length_s.sum() / 3600.0).clip(lower=1e-6)
    f["death_spike"] = g.deaths.max().reindex(f.index).fillna(0).astype(float)
    f["explored_std"] = g.explored.std().reindex(f.index).fillna(0.0)
    return f


def style_features(df: pd.DataFrame, horizon: int = HORIZON) -> pd.DataFrame:
    """15 карьерных признаков для кластеризации: вся наблюдаемая история, без признаков давности."""
    return player_features_window(df, obs_end=horizon, horizon=horizon).drop(columns=list(STYLE_DROP))


def churn_label(df: pd.DataFrame, obs_end: int = DEFAULT_OBS_END,
                horizon: int = HORIZON) -> pd.Series:
    """Метка по поведению: 1 — в окне [obs_end, horizon) игрок не заходил ни разу.

    Учитываются только игроки с хотя бы одной сессией в окне наблюдения: без истории
    предсказывать нечего, и их модель видеть не должна.
    """
    in_obs = sorted(set(df.loc[df.day < obs_end, "player_id"]))
    returned = set(df.loc[df.day >= obs_end, "player_id"]) & set(in_obs)
    return pd.Series([0 if p in returned else 1 for p in in_obs], index=pd.Index(in_obs, name="player_id"),
                     dtype="int64", name="churned_window")


def build_dataset(df: pd.DataFrame, obs_end: int = DEFAULT_OBS_END, horizon: int = HORIZON,
                  drop_columns: tuple[str, ...] = ()) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Собирает (X, y, meta) без утечки. `meta` — служебная правда генератора, не для модели."""
    X = player_features_window(df, obs_end=obs_end, horizon=horizon)
    y = churn_label(df, obs_end=obs_end, horizon=horizon)
    X = X.loc[y.index].drop(columns=list(drop_columns), errors="ignore")
    meta = (df[df.player_id.isin(y.index)]
            .groupby("player_id")
            .agg(archetype=("archetype", "first"), churned_gen=("churned", "max"),
                 quit_day=("quit_day", "min"))
            .loc[y.index])
    return X, y, meta


def player_features_leaky(df: pd.DataFrame) -> pd.DataFrame:
    """Утечка в лоб: признаки по всем 30 дням плюс прямой столбец-ответ генератора.

    Нужен, чтобы показать разницу цифр: такая «модель» читает ответ из таблицы.
    """
    f = player_features(df)
    f["churned_truth"] = df.groupby("player_id").churned.max().reindex(f.index)
    return f
