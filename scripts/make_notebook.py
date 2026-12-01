"""Сборка notebooks/lab04.ipynb из текстового описания шагов.

Ноутбук состоит из тонких ячеек, которые вызывают те же функции, что и `make analyze`
(`lab04.run_analysis`), поэтому цифры в ноутбуке, в results/metrics.md и в отчёте — одни и те же.
Пересобрать и исполнить: `python scripts/make_notebook.py && jupyter nbconvert --execute --inplace
--to notebook notebooks/lab04.ipynb` (или `make notebook-run`).
"""

import sys
import textwrap
from pathlib import Path

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lab04.features import FEATURE_LABELS  # noqa: E402 — имена признаков берём из пакета

NB = Path(__file__).resolve().parents[1] / "notebooks" / "lab04.ipynb"

CELLS: list[tuple[str, str]] = []


def md(text: str) -> None:
    CELLS.append(("md", textwrap.dedent(text).strip()))


def code(text: str) -> None:
    CELLS.append(("code", textwrap.dedent(text).strip() + "\n"))


md("""
# ЛР 4. ML-классификация стилей игроков и сегментация

**Дисциплина:** Игровой искусственный интеллект · **Стек:** Python, pandas, scikit-learn, matplotlib

Шаги: **1)** данные → **2)** признаки на игрока → **3)** кластеризация стилей → **4)** churn-модель
→ **5)** важность признаков.

Все тяжёлые вычисления вынесены в пакет `lab04` (`src/lab04/`), а здесь они только запускаются и
показываются: `python src/lab04/run_analysis.py` пересчитывает ровно те же числа в `results/`.
""")

code("""
import sys
from pathlib import Path


def _find_root(start: Path) -> Path:
    # Корень репозитория — тот, где лежит src/lab04; работает из любой директории.
    for p in [start, *start.parents]:
        if (p / "src" / "lab04").is_dir():
            return p
    raise RuntimeError("не нашёл src/lab04 — запускайте ноутбук из репозитория")


ROOT = _find_root(Path.cwd().resolve())
sys.path.insert(0, str(ROOT / "src"))
from IPython.display import display, Image

import pandas as pd
from lab04 import plots, run_analysis as ra
from lab04.features import DEFAULT_OBS_END, HORIZON, RECENCY_COLUMNS, churn_label

RESULTS = ROOT / "results"
pd.set_option("display.width", 160)
print("готово")
""")

md("""
## Шаг 1. Данные

Берём `data/events.csv` (его даёт `python src/lab04/make_dataset.py`); если файла нет — генерим
синтетику тем же сидом. Строка = одна сессия: `day, kills, deaths, explored, chats, length_s`.
""")

code("""
df = ra.load_events()
print(f"{len(df)} сессий, {df.player_id.nunique()} игроков, дни {df.day.min()}–{df.day.max()}")
print("\\nпо архетипам генератора:")
display(df.groupby("archetype").agg(
    игроков=("player_id", "nunique"),
    сессий=("session_id", "size"),
    убийств=("kills", "mean"),
    исследования=("explored", "mean"),
    chats=("chats", "mean")).round(2))
df.head(3)
""")

md("""
### Как устроен уход в этих данных

В исходном генераторе шаблона флаг `churned` рисовался **независимо от расписания сессий**:
у «ушедших» было просто меньше сессий, а сами сессии стояли равномерно по всем 30 дням. То есть
ухода как временнóго события не было, и предсказать его по окну наблюдения было нечем — честный
ROC-AUC не поднимался выше ~0.67 при любом разбиении (замер — в отчёте, раздел 5).

В `make_dataset.make` добавлена динамика: ушедший игрок играет до дня `quit_day`, причём сессии
тянутся из `beta(1.3, 1.7)`, то есть гуще в начале карьеры и реже к концу. Параметр
`churn_dynamics=False` возвращает старое поведение — на нём видно, что меняется в метрике.
""")

code("""
X, y, meta = ra.build_dataset(df)
print(f"игроков в задаче: {len(y)}, ушли: {int(y.sum())} ({y.mean():.1%})")
print(f"совпадение поведенческой метки с флагом генератора: {(y.values == meta['churned_gen'].values).mean():.1%}")
print(f"окно наблюдения: дни [0, {DEFAULT_OBS_END}), окно метки: дни [{DEFAULT_OBS_END}, {HORIZON})")
display(Image(RESULTS / "activity_by_churn.png"))
""")

md(f"""
## Шаг 2. Признаки на игрока

Признаки считаются **только по окну наблюдения**. Разделённость окон — единственная защита от
подглядывания в ответ: «давность последней сессии» легальна, пока считает по дням до границы, и
становится утечкой, если признаки посчитать по всем 30 дням.

Признаков {len(FEATURE_LABELS)} — при требовании «не меньше 10». Столбцы `archetype`, `churned`,
`quit_day` — правда генератора, в признаки не попадают (`SERVICE_COLUMNS`).
""")

code("""
from lab04.features import FEATURE_LABELS, player_features_window

doc = pd.DataFrame({"признак": list(FEATURE_LABELS), "что значит": list(FEATURE_LABELS.values())})
display(doc)
print(f"признаков в churn-матрице: {X.shape[1]} | в стилевой: {len(ra.style_features(df).columns)}")
X.head(3).T
""")


md("""
## Шаг 3. Кластеризация стилей

KMeans по z-признакам, `k` выбираем по silhouette (на кривой ниже), признаки — карьерные, без
«давности»: она описывает отток, а не манеру играть (`STYLE_DROP`).
""")

code("""
cl = ra.clustering_stage(df)
print(f"выбрано k = {cl['k']}")
print("silhouette по k:", {k: round(v, 3) for k, v in sorted(cl["silhouette"].items())})
display(Image(RESULTS / "silhouette.png"))
""")

code("""
display(Image(RESULTS / "clusters_pca.png", width=620))
""")

md("""
### Интерпретация кластеров

Средние по кластерам и отклонение от «среднего игрока» в сигмах — это и есть аргументация
названий сегментов.
""")

code("""
display(cl["means"].round(2).loc[:, ["доля", "игроков", "chats_per_session", "kills_per_session",
                                     "explored_mean", "n_sessions", "kd_ratio"]])
display(Image(RESULTS / "clusters_profile.png", width=780))
print(f"ARI против архетипа генератора: {cl['ari']:.3f} (по архетипу признаки не строились)")
""")

md("""
**Названия сегментов** (совпадают с профилем и с заложенными архетипами):

| Кластер | Отличительные признаки | Название |
|---|---|---|
| 0 | `kills_per_session` +1.3σ, `explored_mean` −1.0σ, чат −0.8σ | «Бойцы» |
| 1 | `explored_mean` +1.3σ, `kills_per_session` −0.9σ, чат −0.5σ | «Исследователи» |
| 2 | `chats_per_session` и `chats_per_hour` +1.4σ | «Социальные» |
""")

md("""
## Шаг 4. Churn-классификатор

Вероятности снимаются out-of-fold при стратифицированной 5-fold валидации: один сплит 75/25 на
1200 игроках гуляет на ±0.02 AUC, а по out-of-fold предсказаниям строится и ROC, и
Precision@top-20 % на всех игроках сразу.
""")

code("""
ch = ra.churn_stage(df)
ch["table"].round(3)
""")

code("""
display(Image(RESULTS / "churn_roc.png", width=560))
""")

md("""
### Ловушка: утечка целевой переменной

Три варианта одних и тех же моделей. Первые строки — честная постановка; дальше признаки,
которые видят окно метки (весь период) и прямо столбец-ответ. Разница между 0.92 и 1.00 — это и
есть цена подглядывания: «идеальная» модель на признаках, где ответ уже записан.
""")

code("""
ch["leak"].round(3)
""")

code("""
display(Image(RESULTS / "churn_leak.png", width=620))
""")

md("""
### Насколько честная метрика держится без «давности»

Если убрать `last_day_obs` и `days_since_last` — признаки, живущие у границы окна, — модель
теряет немного: сигнал не в одном столбце.
""")

code("""
from sklearn.metrics import roc_auc_score
print(f"честно, все признаки:        AUC {ch['table']['ROC-AUC'].max():.3f}")
print(f"без признаков давности:      AUC {ch['auc_no_recency']:.3f}")
print(f"только признаки давности:    AUC {ch['auc_recency_only']:.3f}")
""")

md("""
## Шаг 5. Важность признаков

RandomForest + среднее уменьшение примеси (mean decrease in impurity).
""")

code("""
display(ch["importance"].head(10).round(3).to_frame("важность"))
display(Image(RESULTS / "feature_importance.png", width=560))
""")

md("""
## Итог

| Требование задания | Результат |
|---|---|
| 10+ признаков на игрока | **19** (см. таблицу признаков и `results/feature_importance.csv`) |
| Кластеризация с интерпретацией и 2D | k = 3, silhouette ≈ 0.30, PCA-график, профиль в σ, ARI ≈ 0.97 |
| Churn ROC-AUC ≥ 0.70 | **0.915** (baseline-логрегрессия), RF 0.906 — без подглядывания |
| График важности признаков | `results/feature_importance.png` |
| Ноутбук со всеми шагами | этот файл, выполнен `nbconvert` |

**Ограничение, которое надо помнить на защите.** AUC выше 0.9 удерживается потому, что в
синтетике уход — жёсткий обрыв времени (`quit_day`) и он почти линейно читается по активности.
На реальной телеметрии churn обычно 0.6–0.8: там уход размыт, прерывист и смещён сезонностью.
Полезная метрика для дизайнера — не AUC сам по себе, а `Recall в топ-20 %`: сколько из реально
ушедших попали в список для кампании удержания.
""")


def build() -> None:
    nb = nbf.v4.new_notebook()
    nb.metadata.update({
        "kernelspec": {"display_name": "python3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    })
    cells = [nbf.v4.new_markdown_cell(t) if kind == "md" else nbf.v4.new_code_cell(t)
             for kind, t in CELLS]
    nb.cells = cells
    nbf.write(nb, str(NB))
    print(f"{NB}: {len(cells)} ячеек (шагов: 1-5)")


if __name__ == "__main__":
    build()
