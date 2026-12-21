"""Модели нормальной доходности, AR и CAR по окнам (этап 2, ТЗ 2.3).

Доходности — простые дневные по скорректированным ценам: R_t = P_t / P_{t-1} - 1.
Доходность считается только между соседними торговыми днями календаря (дни SPY):
если у акции нет цены в какой-то день, доходность этого и следующего дня — пропуск,
а не «склеенная» доходность за два дня.

Модели:
* market_model — R_i = α + β·R_m + ε, МНК на оценочном окне (основная, ТЗ 2.3);
* market_adjusted — α = 0, β = 1, AR = R_i − R_m (проверка устойчивости, ТЗ 2.3);
* sector_model — та же рыночная модель, но R_m — доходность отраслевого SPDR ETF компании
  (config.yaml, `etf`) вместо SPY (проверка устойчивости, этап 4, ТЗ 2.3 и 5.3).

AR_t = R_t − (α + β·R_m,t);  CAR[t1; t2] = Σ AR_t.

Для теста BMP каждому CAR сопоставляется ст. отклонение ошибки прогноза
(MacKinlay 1997, ур. 13; Boehmer, Musumeci, Poulsen 1991):
  market_model, sector_model:
                   Var(CAR) = σ² · [L + L²/T + (Σ R_m,t − L·R̄_m)² / Σ(R_m,τ − R̄_m)²]
  market_adjusted: Var(CAR) = σ² · L,
где L — длина окна, T — число наблюдений оценочного окна, R̄_m — средняя доходность
рынка на оценочном окне. SCAR = CAR / sd(CAR).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .config import Config, event_windows
from .events import trading_calendar
from .schemas import conform, empty

log = logging.getLogger(__name__)

MODELS = ("market_model", "market_adjusted")       # основной расчёт (этапы 2–3)
ROBUSTNESS_MODELS = ("sector_model",)              # только для проверок устойчивости (этап 4)


class MetricsError(ValueError):
    """Ошибка расчёта (вырожденные данные, нарушен контракт)."""


# --------------------------------------------------------------------------- доходности


def returns_matrix(prices: pd.DataFrame, symbols: list[str], calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Простые доходности по adj_close: строки — торговые дни календаря, колонки — символы."""
    p = prices[prices["ticker"].isin(symbols)]
    if p.duplicated(["ticker", "date"]).any():
        dup = p.loc[p.duplicated(["ticker", "date"], keep=False), ["ticker", "date"]].head(3)
        raise MetricsError(f"Цены повторяются по (ticker, date): {dup.to_dict('records')}")
    if (p["adj_close"] <= 0).any():
        raise MetricsError("Неположительная скорректированная цена: сначала validate")
    extra = p.loc[~p["date"].isin(calendar), ["ticker", "date"]]
    if not extra.empty:
        raise MetricsError(
            f"Есть цены в дни, которых нет у бенчмарка (дыра в календаре): {extra.head(3).to_dict('records')}")
    wide = p.pivot(index="date", columns="ticker", values="adj_close").reindex(index=calendar, columns=symbols)
    return wide / wide.shift(1) - 1.0   # пропуск сегодня или вчера → пропуск, без склейки


# --------------------------------------------------------------------------- модели


def fit_market_model(r: np.ndarray, m: np.ndarray) -> dict:
    """МНК R = α + β·R_m + ε по парам без пропусков. σ = sqrt(SSE / (T − 2))."""
    r = np.asarray(r, dtype=float)
    m = np.asarray(m, dtype=float)
    ok = ~(np.isnan(r) | np.isnan(m))
    r, m = r[ok], m[ok]
    n = len(r)
    if n < 3:
        raise MetricsError(f"Для market model нужно не меньше 3 наблюдений, есть {n}")
    mx, my = m.mean(), r.mean()
    sxx = float(((m - mx) ** 2).sum())
    if sxx == 0:
        raise MetricsError("Доходность рынка на оценочном окне постоянна: β не определена")
    beta = float(((m - mx) * (r - my)).sum() / sxx)
    alpha = float(my - beta * mx)
    resid = r - alpha - beta * m
    sse = float((resid ** 2).sum())
    sst = float(((r - my) ** 2).sum())
    return {"alpha": alpha, "beta": beta, "sigma": float(np.sqrt(sse / (n - 2))), "n_obs": n,
            "r2": float(1 - sse / sst) if sst > 0 else np.nan, "mkt_mean": float(mx), "mkt_ss": sxx}


def fit_market_adjusted(r: np.ndarray, m: np.ndarray) -> dict:
    """α = 0, β = 1; σ — выборочное ст. отклонение (R − R_m) на оценочном окне (ddof = 1)."""
    r = np.asarray(r, dtype=float)
    m = np.asarray(m, dtype=float)
    ok = ~(np.isnan(r) | np.isnan(m))
    r, m = r[ok], m[ok]
    n = len(r)
    if n < 3:
        raise MetricsError(f"Для market-adjusted нужно не меньше 3 наблюдений, есть {n}")
    mx = m.mean()
    return {"alpha": 0.0, "beta": 1.0, "sigma": float(np.std(r - m, ddof=1)), "n_obs": n,
            "r2": np.nan, "mkt_mean": float(mx), "mkt_ss": float(((m - mx) ** 2).sum())}


FITTERS = {"market_model": fit_market_model, "market_adjusted": fit_market_adjusted,
           "sector_model": fit_market_model}


def car_sd(model: str, est: dict, mkt_window: np.ndarray) -> float:
    """Ст. отклонение ошибки прогноза CAR на окне с доходностями рынка mkt_window."""
    L = len(mkt_window)
    s2 = est["sigma"] ** 2
    if model in ("market_model", "sector_model"):
        T = est["n_obs"]
        k = (float(np.sum(mkt_window)) - L * est["mkt_mean"]) ** 2 / est["mkt_ss"]
        return float(np.sqrt(s2 * (L + L * L / T + k)))
    if model == "market_adjusted":
        return float(np.sqrt(s2 * L))
    raise MetricsError(f"Неизвестная модель {model}")


# --------------------------------------------------------------------------- event study


def _windows(cfg: Config) -> dict[str, tuple[int, int]]:
    return {name: (int(cfg.windows[name][0]), int(cfg.windows[name][1])) for name in event_windows(cfg.windows)}


def event_study(events: pd.DataFrame, prices: pd.DataFrame, cfg: Config,
                models: tuple[str, ...] = MODELS) -> dict[str, pd.DataFrame]:
    """Оценка моделей, AR по дням и CAR по окнам для событий со status == ok.

    Добавляет исключения (ТЗ 3.2): short_estimation — меньше windows.min_estimation_obs
    наблюдений в оценочном окне; missing_prices — нет доходности акции или рынка
    в окне windows.required_prices. Возвращает events (со статусами), estimation,
    abnormal_returns, car.

    Исключения считаются по SPY для всех моделей, поэтому набор событий не зависит от
    списка моделей. У sector_model рынок — отраслевой ETF компании; если у ETF нет цены,
    CAR окна — пропуск (NaN), а не сумма части дней.
    """
    for m in models:
        if m not in FITTERS:
            raise MetricsError(f"Неизвестная модель {m}")
    cal = trading_calendar(prices, cfg.benchmark)
    bench = cfg.benchmark
    tickers = sorted(set(events["ticker"]))
    etf_of = {c.ticker: c.etf for c in cfg.companies}
    if "sector_model" in models and (missing := [t for t in tickers if t not in etf_of]):
        raise MetricsError(f"Нет отраслевого ETF в config.yaml для {missing}")
    etfs = sorted({etf_of[t] for t in tickers} - {bench} - set(tickers)) if "sector_model" in models else []
    R = returns_matrix(prices, tickers + [bench] + etfs, cal)
    Rv = {t: R[t].to_numpy() for t in R.columns}
    rm_all = Rv[bench]
    n_cal = len(cal)

    w = cfg.windows
    e0, e1 = int(w["estimation"][0]), int(w["estimation"][1])
    min_obs = int(w["min_estimation_obs"])
    req0, req1 = (int(x) for x in w["required_prices"])
    wins = _windows(cfg)
    lo = min(a for a, _ in wins.values())
    hi = max(b for _, b in wins.values())
    rel = np.arange(lo, hi + 1)

    ev = events.copy()
    est_rows, ar_rows, car_rows = [], [], []

    def take(arr, positions):
        out = np.full(len(positions), np.nan)
        ok = (positions >= 0) & (positions < n_cal)
        out[ok] = arr[positions[ok]]
        return out

    for i, e in ev.iterrows():
        if e["status"] != "ok":
            continue
        pos0 = int(cal.get_loc(e["day0"]))
        r_i = Rv[e["ticker"]]
        est_pos = np.arange(pos0 + e0, pos0 + e1 + 1)
        r_est, m_est = take(r_i, est_pos), take(rm_all, est_pos)
        valid = ~(np.isnan(r_est) | np.isnan(m_est))
        if valid.sum() < min_obs:
            ev.loc[i, ["status", "exclusion_reason"]] = ["excluded", "short_estimation"]
            continue
        req_pos = np.arange(pos0 + req0, pos0 + req1 + 1)
        if np.isnan(take(r_i, req_pos)).any() or np.isnan(take(rm_all, req_pos)).any():
            ev.loc[i, ["status", "exclusion_reason"]] = ["excluded", "missing_prices"]
            continue

        ev_pos = pos0 + rel
        r_ev, m_ev = take(r_i, ev_pos), take(rm_all, ev_pos)
        dates = np.array([cal[p] if 0 <= p < n_cal else pd.NaT for p in ev_pos], dtype="datetime64[ns]")
        vdates = est_pos[valid]
        all_wins = dict(wins)
        all_wins["main"] = (int(e["main_start"]), int(e["main_end"]))

        for model in models:
            if model == "sector_model":   # рынок — отраслевой ETF компании
                m_all = Rv[etf_of[e["ticker"]]]
                m_est_m, m_ev_m = take(m_all, est_pos), take(m_all, ev_pos)
            else:
                m_est_m, m_ev_m = m_est, m_ev
            est = FITTERS[model](r_est, m_est_m)
            est_rows.append({"event_id": e["event_id"], "ticker": e["ticker"], "model": model, **est,
                             "est_first": cal[vdates[0]], "est_last": cal[vdates[-1]]})
            expected = est["alpha"] + est["beta"] * m_ev_m
            ar = r_ev - expected
            ar_rows.append(pd.DataFrame({"event_id": e["event_id"], "ticker": e["ticker"], "model": model,
                                         "rel_day": rel, "date": dates, "ret": r_ev, "mkt_ret": m_ev_m,
                                         "expected_ret": expected, "ar": ar}))
            for name, (a, b) in all_wins.items():
                sl = slice(a - lo, b - lo + 1)
                seg, mseg = ar[sl], m_ev_m[sl]
                n_days = int((~np.isnan(seg)).sum())
                full = n_days == len(seg)   # неполное окно не суммируем: пропуск остаётся пропуском
                car = float(seg.sum()) if full else np.nan
                sd = car_sd(model, est, mseg) if full else np.nan
                car_rows.append({"event_id": e["event_id"], "ticker": e["ticker"], "model": model,
                                 "window": name, "start": a, "end": b, "car": car, "car_sd": sd,
                                 "scar": car / sd if full and sd > 0 else np.nan, "n_days": n_days})

    n_ex = (ev["status"] != "ok").sum()
    log.info("Event study: событий в расчёте %d, исключено всего %d", int((ev["status"] == "ok").sum()), int(n_ex))
    estimation = conform(pd.DataFrame(est_rows), "estimation") if est_rows else empty("estimation")
    ars = conform(pd.concat(ar_rows, ignore_index=True), "abnormal_returns") if ar_rows else empty("abnormal_returns")
    cars = conform(pd.DataFrame(car_rows), "car") if car_rows else empty("car")
    return {"events": conform(ev, "events"), "estimation": estimation, "abnormal_returns": ars, "car": cars}


def exclusion_summary(events: pd.DataFrame) -> pd.DataFrame:
    """Сколько событий исключено и почему (для отчёта, ТЗ 3.2)."""
    s = events.assign(reason=events["exclusion_reason"].fillna("").replace("", "ok"))
    return s.groupby("reason").size().rename("events").reset_index()
