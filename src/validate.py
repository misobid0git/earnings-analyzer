"""Проверки качества данных (ТЗ, раздел 5.2).

Каждая проверка возвращает строки отчёта data_quality_report с уровнем:
* error   — грубая ошибка, расчёт не запускается (assert_ok поднимает DataValidationError);
* warning — подозрительно, событие уходит на ручную проверку, но расчёт возможен;
* info    — сводная информация (покрытие, источники).

Проверки ничего не исправляют: они только находят и описывают проблему.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .config import Config
from .schemas import REPORT_TIMES, conform

log = logging.getLogger(__name__)


class DataValidationError(ValueError):
    """Во входных данных есть ошибки уровня error."""


def _issue(check, table, severity, ticker="", key="", detail="") -> dict:
    return {"check": check, "table": table, "severity": severity, "ticker": ticker or "", "key": str(key), "detail": detail}


# --------------------------------------------------------------------------- earnings


def check_earnings(e: pd.DataFrame, cfg: Config) -> list[dict]:
    v = cfg.validation
    out: list[dict] = []
    T = "earnings"

    for col in ("ticker", "report_date"):
        bad = e[e[col].isna()]
        for _, r in bad.iterrows():
            out.append(_issue("missing_required", T, "error", r["ticker"], r.get("fiscal_date_ending"), f"пусто: {col}"))

    has_fde = e[e["fiscal_date_ending"].notna()]
    dup = has_fde[has_fde.duplicated(["ticker", "fiscal_date_ending"], keep=False)]
    for (t, d), _ in dup.groupby(["ticker", "fiscal_date_ending"]):
        out.append(_issue("duplicate_event", T, "error", t, d.date(), "повтор (ticker, fiscal_date_ending)"))
    dup = e[e.duplicated(["ticker", "report_date"], keep=False) & e["report_date"].notna()]
    for (t, d), _ in dup.groupby(["ticker", "report_date"]):
        out.append(_issue("duplicate_event", T, "error", t, d.date(), "два отчёта в одну дату"))

    lag = (e["report_date"] - e["fiscal_date_ending"]).dt.days
    for i in e.index[lag <= 0]:
        r = e.loc[i]
        out.append(_issue("report_before_quarter_end", T, "error", r["ticker"], r["report_date"].date(),
                          f"отчёт {r['report_date'].date()} не позже конца квартала {r['fiscal_date_ending'].date()}"))
    for i in e.index[lag > v["max_report_lag_days"]]:
        r = e.loc[i]
        out.append(_issue("report_lag_too_long", T, "warning", r["ticker"], r["report_date"].date(),
                          f"отчёт через {int(lag[i])} дн. после конца квартала"))

    bad_rt = e[~e["report_time"].isin(REPORT_TIMES)]
    for _, r in bad_rt.iterrows():
        out.append(_issue("bad_report_time", T, "error", r["ticker"], r["report_date"], f"report_time={r['report_time']!r}"))

    diff = (e["eps_reported"] - e["eps_estimated"] - e["eps_surprise"]).abs()
    for i in e.index[diff > 0.011]:
        r = e.loc[i]
        out.append(_issue("surprise_inconsistent", T, "warning", r["ticker"], r["report_date"].date(),
                          f"факт−прогноз={r['eps_reported'] - r['eps_estimated']:.4f}, surprise={r['eps_surprise']:.4f}"))

    no_est = e[e["eps_estimated"].isna()]
    for _, r in no_est.iterrows():
        out.append(_issue("missing_consensus", T, "warning", r["ticker"], r["report_date"].date(),
                          "нет консенсуса EPS: для события понадобится SUE"))

    present = set(e["ticker"])
    for t in cfg.tickers:
        n = int((e["ticker"] == t).sum())
        if t not in present:
            out.append(_issue("ticker_missing", T, "warning", t, "", "нет ни одного отчёта"))
        elif n < 12:
            out.append(_issue("few_events", T, "warning", t, "", f"всего {n} отчётов за период"))

    if not e.empty:
        cov = e.groupby("report_time").size().to_dict()
        out.append(_issue("report_time_coverage", T, "info", "", "", ", ".join(f"{k}={v}" for k, v in sorted(cov.items()))))
    return out


# --------------------------------------------------------------------------- prices


def check_prices(p: pd.DataFrame, cfg: Config) -> list[dict]:
    v = cfg.validation
    out: list[dict] = []
    T = "prices"
    allowed = set(v.get("allowed_jumps", []) or [])

    for _, r in p[p["adj_close"].isna() | p["close"].isna()].iterrows():
        out.append(_issue("missing_price", T, "error", r["ticker"], r["date"].date(), "пустая цена"))
    for _, r in p[(p["adj_close"] <= 0) | (p["close"] <= 0)].iterrows():
        out.append(_issue("nonpositive_price", T, "error", r["ticker"], r["date"].date(),
                          f"close={r['close']}, adj_close={r['adj_close']}"))
    dup = p[p.duplicated(["ticker", "date"], keep=False)]
    for (t, d), _ in dup.groupby(["ticker", "date"]):
        out.append(_issue("duplicate_price", T, "error", t, d.date(), "повтор (ticker, date)"))

    for t, g in p.sort_values("date").groupby("ticker"):
        g = g.drop_duplicates("date")
        ret = g["adj_close"].pct_change()
        for i in g.index[ret.abs() > v["suspicious_abs_return"]]:
            d = g.loc[i, "date"].date()
            if f"{t}:{d}" in allowed:
                continue
            out.append(_issue("suspicious_return", T, "error", t, d,
                              f"дневная доходность {ret[i]:+.1%} (сплит, ошибка источника?)"))
        gaps = g["date"].diff().dt.days
        for i in g.index[gaps > v["max_price_gap_days"]]:
            out.append(_issue("price_gap", T, "warning", t, g.loc[i, "date"].date(), f"разрыв {int(gaps[i])} дн."))
        if g["date"].min() > cfg.price_start + pd.Timedelta(days=10):
            out.append(_issue("short_history", T, "warning", t, g["date"].min().date(),
                              f"цены начинаются {g['date'].min().date()}, нужно с {cfg.price_start.date()}"))

    present = set(p["ticker"])
    if cfg.benchmark not in present:
        out.append(_issue("benchmark_missing", T, "error", cfg.benchmark, "", "нет цен бенчмарка"))
    for sym in cfg.price_symbols:
        if sym not in present and sym != cfg.benchmark:
            out.append(_issue("symbol_missing", T, "warning", sym, "", "нет цен"))

    # Торговые дни акций должны совпадать с днями бенчмарка.
    if cfg.benchmark in present:
        bench_days = set(p.loc[p["ticker"] == cfg.benchmark, "date"])
        for t, g in p.groupby("ticker"):
            extra = set(g["date"]) - bench_days
            if extra:
                out.append(_issue("calendar_mismatch", T, "warning", t, min(extra).date(),
                                  f"{len(extra)} дат нет у бенчмарка"))
    return out


# --------------------------------------------------------------------------- fundamentals


def check_fundamentals(f: pd.DataFrame, cfg: Config) -> list[dict]:
    out: list[dict] = []
    T = "fundamentals"
    neg = f[(f["concept"] == "revenue") & (f["val"] < 0)]
    for _, r in neg.iterrows():
        out.append(_issue("negative_revenue", T, "error", r["ticker"], r["end"].date(), f"{r['tag']}={r['val']}"))
    bad = f[f["start"].notna() & (f["start"] > f["end"])]
    for _, r in bad.iterrows():
        out.append(_issue("period_reversed", T, "error", r["ticker"], r["end"].date(), f"start {r['start'].date()} > end"))
    for t in cfg.tickers:
        g = f[f["ticker"] == t]
        for concept in ("revenue", "net_income"):
            if not (g["concept"] == concept).any():
                out.append(_issue("concept_missing", T, "warning", t, concept, "нет ни одного тега"))
    return out


# --------------------------------------------------------------------------- сверка с 8-K


def check_8k_dates(e: pd.DataFrame, k: pd.DataFrame, cfg: Config) -> list[dict]:
    """Дата отчёта против ближайшей 8-K Item 2.02; расхождение > N дней — ручная проверка."""
    out: list[dict] = []
    T = "earnings"
    max_diff = cfg.validation["max_date_mismatch_days"]
    if k.empty:
        if not e.empty:
            out.append(_issue("no_8k_data", T, "warning", "", "", "нет данных 8-K: сверка дат не выполнена"))
        return out
    acc_dates = k.assign(d=k["acceptance_datetime"].dt.normalize()).groupby("ticker")["d"].apply(
        lambda s: np.array(sorted(s), dtype="datetime64[ns]")
    )
    n_ok = 0
    for _, r in e.iterrows():
        dates = acc_dates.get(r["ticker"])
        if dates is None or len(dates) == 0:
            out.append(_issue("no_8k_for_event", T, "warning", r["ticker"], r["report_date"].date(), "у компании нет 8-K 2.02"))
            continue
        diffs = (dates - np.datetime64(r["report_date"])).astype("timedelta64[D]").astype(int)
        j = int(np.argmin(np.abs(diffs)))
        if abs(diffs[j]) > max_diff:
            out.append(_issue("date_mismatch_8k", T, "warning", r["ticker"], r["report_date"].date(),
                              f"ближайшая 8-K 2.02: {pd.Timestamp(dates[j]).date()} ({diffs[j]:+d} дн.)"))
        else:
            n_ok += 1
    out.append(_issue("date_match_8k", T, "info", "", "", f"совпало с 8-K (±{max_diff} дн.): {n_ok} из {len(e)}"))
    return out


# --------------------------------------------------------------------------- всё вместе


def run_all(tables: dict[str, pd.DataFrame], cfg: Config) -> pd.DataFrame:
    issues: list[dict] = []
    issues += check_earnings(tables["earnings"], cfg)
    issues += check_prices(tables["prices"], cfg)
    issues += check_fundamentals(tables["fundamentals"], cfg)
    issues += check_8k_dates(tables["earnings"], tables["filings_8k"], cfg)
    report = pd.DataFrame(issues, columns=["check", "table", "severity", "ticker", "key", "detail"])
    order = {"error": 0, "warning": 1, "info": 2}
    report = report.sort_values(["severity", "table", "check", "ticker", "key"], key=lambda s: s.map(order) if s.name == "severity" else s)
    return conform(report, "data_quality_report")


def summarize(report: pd.DataFrame) -> str:
    if report.empty:
        return "Проверки данных: замечаний нет."
    counts = report.groupby(["severity", "check"]).size()
    lines = ["Проверки данных:"] + [f"  {sev:7s} {chk:28s} {n}" for (sev, chk), n in counts.items()]
    return "\n".join(lines)


def assert_ok(report: pd.DataFrame, max_shown: int = 10) -> None:
    errors = report[report["severity"] == "error"]
    if errors.empty:
        return
    shown = "\n".join(f"  [{r.check}] {r.table} {r.ticker} {r.key}: {r.detail}" for r in errors.head(max_shown).itertuples())
    more = f"\n  … и ещё {len(errors) - max_shown}" if len(errors) > max_shown else ""
    raise DataValidationError(
        f"Данные не прошли проверку: {len(errors)} ошибок. Расчёт остановлен.\n{shown}{more}\n"
        "Полный список — в data_quality_report.csv."
    )
