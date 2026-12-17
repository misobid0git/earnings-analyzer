"""Таблица событий и день 0 (этап 2, ТЗ 2.1 и 3.2).

Контракт выхода — таблица `events` в src/schemas.py.

Правило дня 0 (ТЗ 2.1):
* pre-market или intraday → день 0 = дата отчёта (если это торговый день);
* post-market → следующий торговый день после даты отчёта;
* время неизвестно → дата отчёта, а основным окном берётся [-1; +1];
* дата отчёта пришлась на выходной или праздник → первый торговый день после неё.

Торговый календарь — дни, в которые есть цена бенчмарка (SPY). Праздники биржи
поэтому учитываются автоматически, без отдельного списка.

Время отчёта сверяется с формой 8-K Item 2.02, поданной в тот же день. Если они
расходятся, по умолчанию верим 8-K (официальное время приёма SEC) — правило
`events.time_conflict_rule` в config.yaml; такое событие помечено `conflict`.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .config import Config
from .schemas import conform

log = logging.getLogger(__name__)


class EventError(ValueError):
    """Таблицу событий нельзя построить (нет календаря, повтор события и т. п.)."""


def trading_calendar(prices: pd.DataFrame, benchmark: str) -> pd.DatetimeIndex:
    """Торговые дни = дни, в которые есть цена бенчмарка."""
    d = prices.loc[(prices["ticker"] == benchmark) & prices["adj_close"].notna(), "date"]
    if d.empty:
        raise EventError(f"Нет цен бенчмарка {benchmark}: торговый календарь не построить")
    if d.duplicated().any():
        raise EventError(f"Цены бенчмарка {benchmark} повторяются по датам")
    return pd.DatetimeIndex(np.sort(d.to_numpy()))


def compute_day0(report_date: pd.Timestamp, report_time: str, calendar: pd.DatetimeIndex) -> pd.Timestamp:
    """День 0 по правилу ТЗ 2.1. NaT, если нужного торгового дня нет в календаре."""
    if pd.isna(report_date):
        return pd.NaT
    report_date = pd.Timestamp(report_date).normalize()
    pos = int(calendar.searchsorted(report_date, side="left"))  # первый торговый день >= даты отчёта
    if report_time == "post-market" and pos < len(calendar) and calendar[pos] == report_date:
        pos += 1
    if pos >= len(calendar) or report_date < calendar[0]:
        return pd.NaT  # дата вне периода цен: торговый день не определить
    return calendar[pos]


def align_report_dates_to_8k(earnings: pd.DataFrame, filings: pd.DataFrame, max_days: int,
                             rule: str = "sec_8k") -> pd.DataFrame:
    """Дата отчёта, расходящаяся с 8-K Item 2.02 на 1…max_days дней, берётся из 8-K (правило sec_8k).

    Пример (Alpha Vantage, EOG): пресс-релиз и 8-K 07.11.2024 в 16:22 (после закрытия), а в источнике
    дата 08.11.2024 «post-market» — день 0 сдвинулся бы на торговый день позже реакции. Меняется только
    отчёт без 8-K в ту же дату и ровно с одной 8-K Item 2.02 в пределах max_days; время тогда берётся
    сверкой с этой 8-K (reconcile_report_time). Каждое изменение пишется в лог.
    """
    if rule != "sec_8k" or filings.empty or earnings.empty or max_days <= 0:
        return earnings
    f = filings[filings["items"].fillna("").str.contains("2.02", regex=False)]
    f = f.assign(acc_date=f["acceptance_datetime"].dt.normalize())
    out = earnings.copy()
    changed = []
    for i, r in out.iterrows():
        g = f[f["ticker"] == r["ticker"]]
        if g.empty or (g["acc_date"] == r["report_date"]).any():
            continue
        gap = (g["acc_date"] - r["report_date"]).dt.days.abs()
        near = g.loc[gap <= max_days, "acc_date"].unique()
        if len(near) != 1:
            continue
        new = pd.Timestamp(near[0])
        if ((out["ticker"] == r["ticker"]) & (out["report_date"] == new)).any():
            continue  # не создаём повтор события
        changed.append(f"{r['ticker']} {r['report_date'].date()} → {new.date()}")
        out.loc[i, "report_date"] = new
    if changed:
        log.warning("Дата отчёта взята из 8-K Item 2.02 (источник расходился на ≤ %d дн.) в %d событиях: %s",
                    max_days, len(changed), ", ".join(changed))
    return out


def reconcile_report_time(earnings: pd.DataFrame, filings: pd.DataFrame, rule: str = "sec_8k") -> pd.DataFrame:
    """Сверить время отчёта с 8-K Item 2.02, поданной в тот же день (по времени Нью-Йорка).

    Добавляет колонку time_check_8k: match | conflict | no_8k | unknown.
    При conflict и rule == "sec_8k" время и источник берутся из 8-K.
    """
    out = earnings.copy()
    out["time_check_8k"] = "no_8k"
    if filings.empty or out.empty:
        return out
    f = filings.assign(acc_date=filings["acceptance_datetime"].dt.normalize())
    # первая 8-K дня: пресс-релиз о результатах подаётся раньше возможных исправлений
    f = f.sort_values("acceptance_datetime").drop_duplicates(["ticker", "acc_date"], keep="first")
    rt8 = out.merge(
        f[["ticker", "acc_date", "report_time"]].rename(columns={"acc_date": "report_date", "report_time": "rt_8k"}),
        on=["ticker", "report_date"], how="left",
    )["rt_8k"].to_numpy()
    has = pd.notna(rt8) & (rt8 != "unknown")
    own = out["report_time"].to_numpy()
    own_known = own != "unknown"
    check = np.where(~has, "no_8k", np.where(~own_known, "unknown", np.where(own == rt8, "match", "conflict")))
    out["time_check_8k"] = check
    if rule == "sec_8k":
        take = (check == "conflict") | ((check == "unknown") & has)
        out.loc[take, "report_time"] = rt8[take]
        out.loc[take, "report_time_source"] = "sec_8k"
    n_conf = int((check == "conflict").sum())
    if n_conf:
        rows = out.loc[check == "conflict", ["ticker", "report_date"]]
        log.warning("Время отчёта расходится с 8-K в %d событиях (правило: %s): %s", n_conf, rule,
                    ", ".join(f"{t} {d.date()}" for t, d in rows.itertuples(index=False)))
    return out


def _close_reports(e: pd.DataFrame, min_days: int) -> pd.Series:
    """True для отчётов, у которых другой отчёт той же компании ближе min_days дней."""
    flag = pd.Series(False, index=e.index)
    if min_days <= 0:
        return flag
    for _, g in e.sort_values("report_date").groupby("ticker"):
        d = g["report_date"]
        gap_prev = d.diff().dt.days
        gap_next = -d.diff(-1).dt.days
        close = (gap_prev <= min_days) | (gap_next <= min_days)
        flag.loc[g.index] = close.fillna(False).to_numpy()
    return flag


def build_events(earnings: pd.DataFrame, filings: pd.DataFrame, prices: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Таблица событий: день 0, основное окно и причины исключения.

    Исключения на этом шаге (ТЗ 3.2): нет торгового дня 0 в данных цен; другой отчёт
    той же компании ближе `events.min_days_between_reports` дней. Исключения по ценам
    (короткое оценочное окно, пропуски цен) добавляет metrics.event_study.
    """
    if earnings.duplicated(["ticker", "report_date"]).any():
        dup = earnings.loc[earnings.duplicated(["ticker", "report_date"], keep=False), ["ticker", "report_date"]]
        raise EventError(f"Повтор события (ticker, report_date): {dup.drop_duplicates().to_dict('records')[:5]}")

    rule = cfg.events.get("time_conflict_rule", "sec_8k")
    e = reconcile_report_time(earnings, filings, rule).reset_index(drop=True)
    cal = trading_calendar(prices, cfg.benchmark)
    w = cfg.windows
    unknown_window = w[w.get("main_if_time_unknown", "event_wide")]

    e["day0"] = [compute_day0(d, t, cal) for d, t in zip(e["report_date"], e["report_time"])]
    known = e["report_time"] != "unknown"
    e["main_start"] = np.where(known, int(w["event_main"][0]), int(unknown_window[0]))
    e["main_end"] = np.where(known, int(w["event_main"][1]), int(unknown_window[1]))
    e["event_id"] = e["ticker"] + "_" + e["report_date"].dt.strftime("%Y-%m-%d")

    reason = pd.Series("", index=e.index, dtype=object)
    reason[e["day0"].isna()] = "no_day0"
    close = _close_reports(e, int(cfg.events.get("min_days_between_reports", 3)))
    reason[(reason == "") & close] = "close_reports"
    e["status"] = np.where(reason == "", "ok", "excluded")
    e["exclusion_reason"] = reason

    out = conform(e, "events").sort_values(["ticker", "report_date"]).reset_index(drop=True)
    log.info("Событий: %d, исключено на шаге events: %d", len(out), int((out["status"] != "ok").sum()))
    return out


def confounding_8k(events: pd.DataFrame, filings: pd.DataFrame, items: list[str],
                   window_days: tuple[int, int]) -> pd.DataFrame:
    """Сопутствующие существенные новости компании по формам 8-K (п. 11 замечаний).

    Для каждого события берутся 8-K той же компании, поданные в [report_date + window_days[0];
    report_date + window_days[1]] календарных дней, и их пункты (items). Событие помечается,
    если среди пунктов есть существенные (`analysis.confounding_items`: сделки 1.01/2.01,
    списания 2.05/2.06, смена руководства 5.02 и т. п.).

    Ограничение: в снимке есть только 8-K с Item 2.02 (отчётность). Отдельные 8-K без отчётности
    (например, о сделке через день) и новости вне SEC (иски, прогнозы конкурентов) так не видны;
    для них остаются ручные пометки analysis.case_notes. Возвращает event_id, other_8k_items, confounded_8k.
    """
    cols = ["event_id", "other_8k_items", "confounded_8k"]
    if events.empty:
        return pd.DataFrame(columns=cols)
    want = {str(i) for i in items}
    f = filings.copy()
    f["filing_date"] = pd.to_datetime(f["filing_date"])
    lo, hi = (int(x) for x in window_days)
    rows = []
    for r in events[["event_id", "ticker", "report_date"]].itertuples(index=False):
        rd = pd.Timestamp(r.report_date)
        m = f[(f["ticker"] == r.ticker) & f["filing_date"].between(rd + pd.Timedelta(days=lo), rd + pd.Timedelta(days=hi))]
        found = sorted({i.strip() for its in m["items"].astype(str) for i in its.split(",")} & want)
        rows.append({"event_id": r.event_id, "other_8k_items": ",".join(found), "confounded_8k": bool(found)})
    return pd.DataFrame(rows, columns=cols)
