"""Тесты значимости среднего CAR (этап 2, ТЗ 2.5).

Для каждой модели и окна по событиям со status == ok:
* кросс-секционный t-тест: t = mean(CAR) / (sd(CAR) / sqrt(N)), df = N − 1;
* тест знаков: доля CAR > 0 против 50% (точный биномиальный, нулевые CAR не учитываются);
* тест Уилкоксона (знаковых рангов) — устойчив к тяжёлым хвостам;
* BMP (Boehmer, Musumeci, Poulsen 1991): t-тест по стандартизованным CAR
  (SCAR = CAR / sd ошибки прогноза, см. metrics.py) — учитывает рост
  волатильности в день события и разную волатильность акций.
Все p-значения двусторонние.

Этап 3: те же тесты по группам событий (трети сюрприза, beat/miss), разница
«верхняя минус нижняя» (t-тест Уэлча), кривые среднего CAR по дням и регрессия
CAR на характеристики отчёта с ошибками, кластеризованными по неделе (ТЗ 2.5–2.6).
Placebo и перестановочный тест — этап 4.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as st

from .schemas import conform, empty


def t_test(x) -> tuple[float, float]:
    """Кросс-секционный t-тест среднего против нуля: (t, p)."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 2:
        return np.nan, np.nan
    sd = x.std(ddof=1)
    if sd == 0:
        return np.nan, np.nan
    t = x.mean() / (sd / np.sqrt(n))
    return float(t), float(2 * st.t.sf(abs(t), df=n - 1))


def sign_test(x) -> tuple[float, float]:
    """Доля положительных и p точного биномиального теста против 50% (нули отброшены)."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    pos, neg = int((x > 0).sum()), int((x < 0).sum())
    if pos + neg == 0:
        return np.nan, np.nan
    p = st.binomtest(pos, pos + neg, 0.5, alternative="two-sided").pvalue
    return pos / (pos + neg), float(p)


def wilcoxon_test(x) -> float:
    """p теста знаковых рангов Уилкоксона против медианы 0."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 2 or np.all(x == 0):
        return np.nan
    return float(st.wilcoxon(x, alternative="two-sided").pvalue)


def _test_row(g: pd.DataFrame) -> dict:
    """Все тесты среднего CAR для одного набора событий (строки car с колонками car, scar)."""
    g = g[g["car"].notna()]
    x = g["car"].to_numpy()
    t, p = t_test(x)
    share, p_sign = sign_test(x)
    bmp_t, p_bmp = t_test(g["scar"].to_numpy())
    return {"n": len(x), "mean": float(np.mean(x)) if len(x) else np.nan,
            "median": float(np.median(x)) if len(x) else np.nan,
            "sd": float(np.std(x, ddof=1)) if len(x) > 1 else np.nan,
            "t_stat": t, "p_t": p, "share_pos": share, "p_sign": p_sign,
            "p_wilcoxon": wilcoxon_test(x), "bmp_t": bmp_t, "p_bmp": p_bmp}


def _ok_events(car: pd.DataFrame, events: pd.DataFrame | None) -> pd.DataFrame:
    if events is None:
        return car
    ok = set(events.loc[events["status"] == "ok", "event_id"])
    return car[car["event_id"].isin(ok)]


def car_tests(car: pd.DataFrame, events: pd.DataFrame | None = None) -> pd.DataFrame:
    """Таблица тестов значимости по (model, window). Если дан events — только status == ok."""
    c = _ok_events(car, events)
    rows = []
    for (model, window), g in c.groupby(["model", "window"], sort=False):
        rows.append({
            "model": model, "window": window,
            # для окна main границы у событий могут различаться: пишем самые широкие
            "start": int(g["start"].min()) if len(g) else 0, "end": int(g["end"].max()) if len(g) else 0,
            **_test_row(g),
        })
    return conform(pd.DataFrame(rows), "car_tests") if rows else empty("car_tests")


def format_tests(tests: pd.DataFrame) -> str:
    """Короткая текстовая таблица для консоли (CAR в процентах)."""
    lines = [f"{'модель':16s} {'окно':17s} {'N':>4s} {'ср.CAR,%':>9s} {'медиана,%':>9s} "
             f"{'t':>6s} {'p(t)':>6s} {'доля>0':>6s} {'p(знак)':>7s} {'p(Уилк)':>7s} {'t BMP':>6s} {'p(BMP)':>6s}"]
    for r in tests.itertuples(index=False):
        lines.append(f"{r.model:16s} {r.window + f'[{r.start};{r.end}]':17s} {r.n:4d} {100 * r.mean:9.3f} "
                     f"{100 * r.median:9.3f} {r.t_stat:6.2f} {r.p_t:6.3f} {r.share_pos:6.2f} {r.p_sign:7.3f} "
                     f"{r.p_wilcoxon:7.3f} {r.bmp_t:6.2f} {r.p_bmp:6.3f}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- группы (этап 3)


def welch_test(a, b) -> tuple[float, float, float]:
    """Разница средних a − b и t-тест Уэлча (дисперсии разные): (разница, t, p)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan, np.nan, np.nan
    r = st.ttest_ind(a, b, equal_var=False)
    return float(a.mean() - b.mean()), float(r.statistic), float(r.pvalue)


def surprise_groups(surprise: pd.Series, n_groups: int) -> pd.Series:
    """Группы по квантилям сюрприза: при n_groups = 3 — low / mid / high; NaN → None.

    Границы — квантили по всем событиям с известным сюрпризом; при равных значениях
    порядок задаётся рангом (method='first'), поэтому группы почти равные по размеру.
    """
    labels = {3: ["low", "mid", "high"]}.get(n_groups, [f"q{k + 1}" for k in range(n_groups)])
    s = surprise.astype(float)
    out = pd.Series(None, index=s.index, dtype=object)
    ok = s.notna()
    if ok.sum() >= n_groups:
        out[ok] = pd.qcut(s[ok].rank(method="first"), n_groups, labels=labels).astype(str)
    return out


DIFFS = {"surprise_tercile": ("high", "low"), "beat_miss": ("beat", "miss")}


def group_tests(car: pd.DataFrame, groups: pd.DataFrame, events: pd.DataFrame | None = None) -> pd.DataFrame:
    """Тесты среднего CAR в каждой группе и разница крайних групп.

    groups: event_id, grouping, group (длинная таблица: событие может быть в нескольких группировках).
    Для разницы (high − low, beat − miss) t_stat / p_t — тест Уэлча, остальные тесты не считаются.
    """
    c = _ok_events(car, events)
    m = c.merge(groups, on="event_id", how="inner")
    rows = []
    for (grouping, model, window), g in m.groupby(["grouping", "model", "window"], sort=False):
        order = [x for x in ("low", "mid", "high", "miss", "meet", "beat") if x in set(g["group"])]
        order += sorted(set(g["group"]) - set(order))
        for grp in order:
            rows.append({"grouping": grouping, "group": grp, "model": model, "window": window,
                         **_test_row(g[g["group"] == grp])})
        if grouping in DIFFS:
            hi, lo = DIFFS[grouping]
            a, b = g.loc[g["group"] == hi, "car"], g.loc[g["group"] == lo, "car"]
            d, t, p = welch_test(a, b)
            rows.append({"grouping": grouping, "group": f"{hi}_minus_{lo}", "model": model, "window": window,
                         "n": int(a.notna().sum() + b.notna().sum()), "mean": d, "median": np.nan, "sd": np.nan,
                         "t_stat": t, "p_t": p, "share_pos": np.nan, "p_sign": np.nan, "p_wilcoxon": np.nan,
                         "bmp_t": np.nan, "p_bmp": np.nan})
    return conform(pd.DataFrame(rows), "group_tests") if rows else empty("group_tests")


def car_paths(ar: pd.DataFrame, groups: pd.DataFrame, days: tuple[int, int],
              events: pd.DataFrame | None = None) -> pd.DataFrame:
    """Средний накопленный AR от days[0] до каждого дня для каждой группы (кривые CAR, ТЗ 2.5).

    Событие входит в кривую, только если у него есть AR во все дни days (иначе состав
    группы менялся бы по дням). se — ст. ошибка среднего накопленного AR по событиям.
    """
    a = _ok_events(ar, events)
    a = a[a["rel_day"].between(days[0], days[1])]
    full = a.groupby(["event_id", "model"])["ar"].transform(lambda s: s.notna().all() and len(s) == days[1] - days[0] + 1)
    a = a[full.astype(bool)].sort_values(["event_id", "model", "rel_day"])
    a = a.assign(cum=a.groupby(["event_id", "model"])["ar"].cumsum())
    m = a.merge(groups, on="event_id", how="inner")
    out = (m.groupby(["grouping", "group", "model", "rel_day"])["cum"]
           .agg(n="count", mean_car="mean", sd="std").reset_index())
    out["se"] = out["sd"] / np.sqrt(out["n"])
    return conform(out, "car_paths") if len(out) else empty("car_paths")


# --------------------------------------------------------------------------- регрессия (этап 3)


def winsorize(x, lo: float, hi: float) -> np.ndarray:
    """Обрезать значения по перцентилям lo и hi (доли, например 0.01 и 0.99); NaN остаются NaN."""
    x = np.asarray(x, dtype=float)
    ok = ~np.isnan(x)
    if ok.sum() == 0:
        return x
    a, b = np.quantile(x[ok], [lo, hi])
    return np.where(ok, np.clip(x, a, b), np.nan)


def _cr1_meat(X: np.ndarray, u: np.ndarray, cl: np.ndarray) -> tuple[np.ndarray, int]:
    """Σ_g X_g' u_g u_g' X_g и число кластеров G."""
    k = X.shape[1]
    groups = pd.unique(cl)
    meat = np.zeros((k, k))
    for g in groups:
        s = X[cl == g].T @ u[cl == g]
        meat += np.outer(s, s)
    return meat, len(groups)


def ols_cluster(y, X, clusters, clusters2=None) -> dict:
    """МНК с ошибками, кластеризованными по группам (CR1, как в Stata `vce(cluster)`).

    V = c · (X'X)⁻¹ [Σ_g X_g' u_g u_g' X_g] (X'X)⁻¹,  c = G/(G−1) · (N−1)/(N−K);
    p-значения по t-распределению с G − 1 степенями свободы.
    clusters2 — второе измерение (п. 9 замечаний: компания × неделя): двусторонняя кластеризация
    Cameron–Gelbach–Miller (2011), V = V₁ + V₂ − V₁₂, где V₁₂ — по пересечению кластеров;
    степени свободы — min(G₁, G₂) − 1. Если V не положительно определена на диагонали, se = NaN.
    X должен уже содержать константу. Возвращает coef, se, t, p (массивы), r2, r2_adj, n, n_clusters.
    """
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    cl = np.asarray(clusters)
    n, k = X.shape
    if n <= k:
        raise ValueError(f"Наблюдений ({n}) не больше, чем параметров ({k})")
    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    u = y - X @ beta

    def vcov(c_arr):
        meat, G = _cr1_meat(X, u, c_arr)
        if G < 2:
            raise ValueError("Для кластеризации нужно не меньше 2 кластеров")
        c = G / (G - 1) * (n - 1) / (n - k)
        return c * xtx_inv @ meat @ xtx_inv, G

    V, G = vcov(cl)
    if clusters2 is not None:
        cl2 = np.asarray(clusters2)
        V2, G2 = vcov(cl2)
        both = np.array([f"{a}|{b}" for a, b in zip(cl, cl2)])
        V12, _ = vcov(both)
        V = V + V2 - V12
        G = min(G, G2)
    d = np.diag(V)
    se = np.where(d > 0, np.sqrt(np.where(d > 0, d, 1.0)), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = beta / se
    p = 2 * st.t.sf(np.abs(t), df=G - 1)
    sst = float(((y - y.mean()) ** 2).sum())
    sse = float((u ** 2).sum())
    r2 = 1 - sse / sst if sst > 0 else np.nan
    r2_adj = 1 - (1 - r2) * (n - 1) / (n - k) if sst > 0 else np.nan
    return {"coef": beta, "se": se, "t": t, "p": p, "r2": r2, "r2_adj": r2_adj, "n": n, "n_clusters": G}


SPECS = {
    "fe_only": [],
    "surp": ["surprise"],
    "growth": ["rev_growth", "ni_growth", "margin_change"],
    "full": ["surprise", "rev_growth", "ni_growth", "margin_change"],
}


def regression_sample(data: pd.DataFrame, winsor: tuple[float, float]) -> pd.DataFrame:
    """Общая выборка для всех спецификаций: события, где есть CAR и все регрессоры; винзоризация."""
    cols = ["car", "surprise", "rev_growth", "ni_growth", "margin_change"]
    d = data.dropna(subset=cols).copy()
    for col in cols:
        d[col] = winsorize(d[col].to_numpy(), *winsor)
    return d


def run_regressions(data: pd.DataFrame, winsor: tuple[float, float], quarter_fe: bool = True,
                    cluster2: str | None = None) -> pd.DataFrame:
    """Регрессии CAR на сюрприз и показатели роста (ТЗ 2.6) — одна выборка для всех спецификаций.

    data: event_id, car, surprise, rev_growth, ni_growth, margin_change, cluster, quarter.
    cluster2 — имя колонки второго измерения кластеров (двусторонняя кластеризация) или None.
    Коэффициенты фиксированных эффектов квартала в таблицу не выводятся.
    """
    d = regression_sample(data, winsor)
    if d.empty:
        return empty("regression")
    fe = pd.get_dummies(d["quarter"], prefix="fe", drop_first=True, dtype=float) if quarter_fe else None
    rows = []
    for spec, terms in SPECS.items():
        if spec == "fe_only" and not quarter_fe:
            continue
        X = pd.concat([pd.Series(1.0, index=d.index, name="const"), d[terms]]
                      + ([fe] if fe is not None else []), axis=1)
        r = ols_cluster(d["car"].to_numpy(), X.to_numpy(), d["cluster"].to_numpy(),
                        d[cluster2].to_numpy() if cluster2 else None)
        for j, term in enumerate(X.columns):
            if term.startswith("fe_"):
                continue
            rows.append({"spec": spec, "term": term, "coef": r["coef"][j], "se": r["se"][j],
                         "t_stat": r["t"][j], "p_value": r["p"][j], "n": r["n"], "n_clusters": r["n_clusters"],
                         "r2": r["r2"], "r2_adj": r["r2_adj"]})
    return conform(pd.DataFrame(rows), "regression")


# --------------------------------------------------------------------------- точность консенсуса


def consensus_accuracy(table: pd.DataFrame, sector_of: dict[str, str]) -> pd.DataFrame:
    """Насколько точен консенсус аналитиков по компаниям, секторам и в целом (замечание преподавателя:
    «кому из аналитиков можно доверять»).

    В Alpha Vantage консенсус — среднее по всем аналитикам, без имён, поэтому точность отдельного
    аналитика не измерить; измеряем точность консенсуса. Только события, где сюрприз посчитан от
    консенсуса (surprise_source == consensus). Ошибка консенсуса в % цены — SURP: устойчивее
    surprisePercentage, который взрывается при консенсусе около нуля.

    * share_beat / share_miss — доля событий с EPS выше / ниже консенсуса;
    * median_surprise_pct — медиана surprisePercentage источника;
    * mean_surp, mean_abs_surp — средняя ошибка и средняя абсолютная ошибка в % цены (смещение и точность);
    * t_bias, p_bias — t-тест «средний SURP = 0»: значимо > 0 → консенсус систематически занижен.
    """
    d = table[table["surprise_source"] == "consensus"].dropna(subset=["surp"]).copy()
    d["sector"] = d["ticker"].map(sector_of).fillna("unknown")
    rows = []

    def row(level, key, g):
        t, p = t_test(g["surp"]) if len(g) >= 2 else (np.nan, np.nan)
        rows.append({"level": level, "key": key, "n": len(g),
                     "share_beat": float((g["beat_miss"] == "beat").mean()) if len(g) else np.nan,
                     "share_miss": float((g["beat_miss"] == "miss").mean()) if len(g) else np.nan,
                     "median_surprise_pct": float(g["eps_surprise_pct"].median()) if len(g) else np.nan,
                     "mean_surp": float(g["surp"].mean()) if len(g) else np.nan,
                     "mean_abs_surp": float(g["surp"].abs().mean()) if len(g) else np.nan,
                     "t_bias": t, "p_bias": p})

    row("all", "all", d)
    for key, g in d.groupby("sector", sort=True):
        row("sector", key, g)
    for key, g in d.groupby("ticker", sort=True):
        row("ticker", key, g)
    return conform(pd.DataFrame(rows), "consensus_accuracy") if rows else empty("consensus_accuracy")
