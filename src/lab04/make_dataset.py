"""Синтетический датасет: 1000+ игроков, 30 дней, 3 архетипа (aggressive / explorer / social).

Про уход. В исходной версии шаблона метка `churned` рисовалась независимо от расписания
сессий: у «ушедших» игроков было просто меньше сессий, а сами сессии стояли равномерно по
всем 30 дням. Из-за этого churn не был временнóм явлением, и предсказать его по окну
наблюдения было нечем — честный ROC-AUC упирался в ~0.67 при любом окне (число приведено в
отчёте, раздел 5). Здесь уход модельно явный: ушедший игрок играет до дня `quit_day`, причём
интенсивность сессий спадает к концу его карьеры. Данные остаются синтетическими, но churn
становится тем, чем он является в постановке, и его можно предсказывать без подглядывания.

Служебные столбцы `archetype`, `churned`, `quit_day` — это «правда генератора». В признаки они
не попадают (см. `features.SERVICE_COLUMNS`); по `archetype` сравниваем кластеры (ARI), по
`churned` сверяем поведенческую метку.
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[2] / "data" / "events.csv"
HORIZON = 30  # длительность наблюдаемого периода, дней
ARCHETYPES = {
    "aggressive": dict(kills=8, deaths=4, explored=0.3, chats=1, sessions=12),
    "explorer": dict(kills=2, deaths=2, explored=0.9, chats=2, sessions=9),
    "social": dict(kills=3, deaths=3, explored=0.5, chats=10, sessions=15),
}


def make(n_players: int = 1200, seed: int = 42, churn_dynamics: bool = True,
         horizon: int = HORIZON) -> pd.DataFrame:
    """Таблица сессий: по строке на сессию, столбцы — события игрока.

    `churn_dynamics=False` воспроизводит поведение старого генератора (метка без временнóй
    динамики) — на этом режиме показано, обваливается ли качество без явного ухода.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for pid in range(n_players):
        arch = rng.choice(list(ARCHETYPES))
        p = ARCHETYPES[arch]
        churned = rng.random() < (0.35 if arch == "aggressive" else 0.2)
        n_sess = max(1, int(rng.poisson(p["sessions"]) * (0.4 if churned else 1)))
        quit_day = horizon
        if churned and churn_dynamics:
            # Ушёл в произвольный день от 8 до horizon-5: часть «ушедших» доживает до окна метки,
            # чтобы метка поведению не была подарена самим флагом генератора.
            quit_day = int(rng.integers(8, horizon - 4))
            # Спад активности к концу карьеры: дни тянутся из beta(1.3, 1.7), то есть гуще в начале.
            days = np.clip((rng.beta(1.3, 1.7, n_sess) * quit_day).astype(int), 0, quit_day - 1)
        else:
            days = rng.integers(0, horizon, n_sess)
        for s, day in enumerate(days):
            rows.append(dict(player_id=f"p{pid}", session_id=f"p{pid}_s{s}", day=int(day),
                             kills=rng.poisson(p["kills"]), deaths=rng.poisson(p["deaths"]),
                             explored=float(np.clip(rng.normal(p["explored"], 0.1), 0, 1)),
                             chats=rng.poisson(p["chats"]), length_s=float(rng.gamma(3, 200)),
                             archetype=arch, churned=int(churned), quit_day=int(quit_day)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    OUT.parent.mkdir(exist_ok=True)
    df = make()
    df.to_csv(OUT, index=False)
    print(f"{len(df)} событий-сессий, {df.player_id.nunique()} игроков, файл {OUT}")
