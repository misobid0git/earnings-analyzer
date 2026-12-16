"""Тесты значимости среднего CAR (этап 2, ТЗ 2.5).

Для каждой модели и окна по событиям со status == ok:
* кросс-секционный t-тест: t = mean(CAR) / (sd(CAR) / sqrt(N)), df = N − 1;
* тест знаков: доля CAR > 0 против 50% (точный биномиальный, нулевые CAR не учитываются);
* тест Уилкоксона (знаковых рангов) — устойчив к тяжёлым хвостам;
* BMP (Boehmer, Musumeci, Poulsen 1991): t-тест по стандартизованным CAR
  (SCAR = CAR / sd ошибки прогноза, см. metrics.py) — учитывает рост
  волатильности в день события и разную волатильность акций.
Все p-значения двусторонние.

Регрессии с кластеризацией и placebo — этапы 3–4.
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


def car_tests(car: pd.DataFrame, events: pd.DataFrame | None = None) -> pd.DataFrame:
    """Таблица тестов значимости по (model, window). Если дан events — только status == ok."""
    c = car
    if events is not None:
        ok = set(events.loc[events["status"] == "ok", "event_id"])
        c = c[c["event_id"].isin(ok)]
    rows = []
    for (model, window), g in c.groupby(["model", "window"], sort=False):
        g = g[g["car"].notna()]
        x = g["car"].to_numpy()
        t, p = t_test(x)
        share, p_sign = sign_test(x)
        bmp_t, p_bmp = t_test(g["scar"].to_numpy())
        rows.append({
            "model": model, "window": window,
            # для окна main границы у событий могут различаться: пишем самые широкие
            "start": int(g["start"].min()) if len(g) else 0, "end": int(g["end"].max()) if len(g) else 0,
            "n": len(x), "mean": float(np.mean(x)) if len(x) else np.nan,
            "median": float(np.median(x)) if len(x) else np.nan,
            "sd": float(np.std(x, ddof=1)) if len(x) > 1 else np.nan,
            "t_stat": t, "p_t": p, "share_pos": share, "p_sign": p_sign,
            "p_wilcoxon": wilcoxon_test(x), "bmp_t": bmp_t, "p_bmp": p_bmp,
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
