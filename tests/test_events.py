"""День 0, сверка времени с 8-K и исключения (events.py, ТЗ 2.1, 3.2, 5.1)."""

import pandas as pd
import pytest

from src.events import EventError, build_events, compute_day0, reconcile_report_time
from src.schemas import check_contract
from tests.helpers_es import cfg_with, earnings_rows, filings_rows, prices_from_returns

# Реальный календарь NYSE на начало июля 2024: 4 июля — праздник, 6–7 июля — выходные.
CAL = pd.DatetimeIndex(["2024-06-28", "2024-07-01", "2024-07-02", "2024-07-03", "2024-07-05",
                        "2024-07-08", "2024-07-09"])
T = pd.Timestamp


@pytest.mark.parametrize("report_date, report_time, expected", [
    ("2024-07-02", "pre-market", "2024-07-02"),    # до открытия → тот же день
    ("2024-07-02", "intraday", "2024-07-02"),      # во время торгов → тот же день
    ("2024-07-02", "post-market", "2024-07-03"),   # после закрытия → следующий торговый день
    ("2024-06-28", "post-market", "2024-07-01"),   # пятница после закрытия → понедельник
    ("2024-07-03", "post-market", "2024-07-05"),   # перед праздником → первый день после праздника
    ("2024-07-04", "pre-market", "2024-07-05"),    # отчёт в праздник → следующий торговый день
    ("2024-07-06", "post-market", "2024-07-08"),   # отчёт в субботу → понедельник
    ("2024-07-02", "unknown", "2024-07-02"),       # время неизвестно → дата отчёта
])
def test_day0_rules(report_date, report_time, expected):
    assert compute_day0(T(report_date), report_time, CAL) == T(expected)


def test_day0_outside_price_calendar_is_nat():
    assert pd.isna(compute_day0(T("2024-07-09"), "post-market", CAL))   # следующего дня нет
    assert pd.isna(compute_day0(T("2024-07-20"), "pre-market", CAL))
    assert pd.isna(compute_day0(T("2024-06-01"), "pre-market", CAL))    # раньше начала цен


def _prices():
    dates = pd.bdate_range("2024-01-01", "2024-03-29")
    n = len(dates) - 1
    return prices_from_returns(dates, {"SPY": [0.001] * n, "AAA": [0.002] * n, "BBB": [0.0] * n})


def test_reconcile_conflict_takes_8k():
    e = earnings_rows([
        {"ticker": "AAA", "report_date": "2024-02-01", "report_time": "pre-market"},   # 8-K говорит post
        {"ticker": "AAA", "report_date": "2024-02-08", "report_time": "pre-market"},   # совпадает
        {"ticker": "AAA", "report_date": "2024-02-15", "report_time": "unknown"},      # заполняется из 8-K
        {"ticker": "AAA", "report_date": "2024-02-22", "report_time": "post-market"},  # нет 8-K
    ])
    f = filings_rows([
        {"ticker": "AAA", "acceptance_datetime": "2024-02-01 16:05:00", "report_time": "post-market"},
        {"ticker": "AAA", "acceptance_datetime": "2024-02-08 07:00:00", "report_time": "pre-market"},
        {"ticker": "AAA", "acceptance_datetime": "2024-02-15 16:30:00", "report_time": "post-market"},
    ])
    out = reconcile_report_time(e, f, "sec_8k")
    assert list(out["time_check_8k"]) == ["conflict", "match", "unknown", "no_8k"]
    assert list(out["report_time"]) == ["post-market", "pre-market", "post-market", "post-market"]
    assert list(out["report_time_source"]) == ["sec_8k", "alphavantage", "sec_8k", "alphavantage"]

    keep = reconcile_report_time(e, f, "earnings_source")
    assert list(keep["report_time"]) == ["pre-market", "pre-market", "unknown", "post-market"]
    assert keep.loc[0, "time_check_8k"] == "conflict"   # расхождение всё равно помечено


def test_build_events_contract_and_main_window(tmp_path):
    cfg = cfg_with(tmp_path)
    e = earnings_rows([
        {"ticker": "AAA", "report_date": "2024-02-01", "report_time": "post-market"},
        {"ticker": "BBB", "report_date": "2024-02-01", "report_time": "unknown"},
    ])
    ev = build_events(e, filings_rows([]), _prices(), cfg)
    check_contract(ev, "events")
    a = ev.set_index("event_id")
    assert a.loc["AAA_2024-02-01", "day0"] == T("2024-02-02")
    assert (a.loc["AAA_2024-02-01", "main_start"], a.loc["AAA_2024-02-01", "main_end"]) == (0, 1)
    # время неизвестно → основное окно [-1; +1] (ТЗ 2.1)
    assert a.loc["BBB_2024-02-01", "day0"] == T("2024-02-01")
    assert (a.loc["BBB_2024-02-01", "main_start"], a.loc["BBB_2024-02-01", "main_end"]) == (-1, 1)
    assert set(ev["status"]) == {"ok"}


def test_close_reports_excluded(tmp_path):
    cfg = cfg_with(tmp_path)
    e = earnings_rows([
        {"ticker": "AAA", "report_date": "2024-02-01", "report_time": "pre-market"},
        {"ticker": "AAA", "report_date": "2024-02-03", "report_time": "pre-market"},   # через 2 дня
        {"ticker": "AAA", "report_date": "2024-03-01", "report_time": "pre-market"},
        {"ticker": "BBB", "report_date": "2024-02-02", "report_time": "pre-market"},   # другая компания — не мешает
    ])
    ev = build_events(e, filings_rows([]), _prices(), cfg).set_index("event_id")
    assert ev.loc["AAA_2024-02-01", "exclusion_reason"] == "close_reports"
    assert ev.loc["AAA_2024-02-03", "exclusion_reason"] == "close_reports"
    assert ev.loc["AAA_2024-03-01", "status"] == "ok"
    assert ev.loc["BBB_2024-02-02", "status"] == "ok"


def test_event_outside_prices_excluded(tmp_path):
    cfg = cfg_with(tmp_path)
    e = earnings_rows([{"ticker": "AAA", "report_date": "2024-03-29", "report_time": "post-market"}])
    ev = build_events(e, filings_rows([]), _prices(), cfg)
    assert ev.loc[0, "exclusion_reason"] == "no_day0" and ev.loc[0, "status"] == "excluded"


# ---- тесты, которые должны упасть на испорченных входах


def test_duplicate_event_raises(tmp_path):
    cfg = cfg_with(tmp_path)
    e = earnings_rows([{"ticker": "AAA", "report_date": "2024-02-01", "report_time": "pre-market"}] * 2)
    with pytest.raises(EventError, match="Повтор события"):
        build_events(e, filings_rows([]), _prices(), cfg)


def test_no_benchmark_raises(tmp_path):
    cfg = cfg_with(tmp_path)
    p = _prices()
    e = earnings_rows([{"ticker": "AAA", "report_date": "2024-02-01", "report_time": "pre-market"}])
    with pytest.raises(EventError, match="бенчмарка"):
        build_events(e, filings_rows([]), p[p["ticker"] != "SPY"], cfg)


def test_duplicated_benchmark_dates_raise(tmp_path):
    cfg = cfg_with(tmp_path)
    p = _prices()
    p = pd.concat([p, p[p["ticker"] == "SPY"].head(1)])
    e = earnings_rows([{"ticker": "AAA", "report_date": "2024-02-01", "report_time": "pre-market"}])
    with pytest.raises(EventError, match="повторяются"):
        build_events(e, filings_rows([]), p, cfg)


# --------------------------------------------------------------------------- дата отчёта из 8-K


def _earn_8k(report_date, acc):
    import pandas as pd

    from src.schemas import conform
    earn = conform(pd.DataFrame([{"ticker": "EOG", "fiscal_date_ending": "2024-09-30", "report_date": report_date,
                                  "report_time": "post-market", "report_time_source": "alphavantage",
                                  "eps_reported": 2.89, "eps_estimated": 2.77, "eps_surprise": 0.12,
                                  "eps_surprise_pct": 4.3, "source": "alphavantage"}]), "earnings")
    filings = conform(pd.DataFrame([{"ticker": "EOG", "cik": 821189, "accession": "a", "filing_date": acc[:10],
                                     "acceptance_datetime": acc, "items": "2.02,7.01,9.01",
                                     "report_time": "post-market"}]), "filings_8k")
    return earn, filings


def test_align_date_to_8k_eog_case():
    """EOG: 8-K 07.11.2024 16:22, в Alpha Vantage 08.11 post-market → дата 07.11, день 0 = 08.11."""
    import pandas as pd

    from src.events import align_report_dates_to_8k
    earn, filings = _earn_8k("2024-11-08", "2024-11-07 16:22:00")
    out = align_report_dates_to_8k(earn, filings, max_days=1)
    assert out.loc[0, "report_date"] == pd.Timestamp("2024-11-07")
    assert earn.loc[0, "report_date"] == pd.Timestamp("2024-11-08")       # вход не меняется


def test_align_date_untouched_when_same_day_or_far_or_rule_off():
    import pandas as pd

    from src.events import align_report_dates_to_8k
    earn, filings = _earn_8k("2024-11-07", "2024-11-07 16:22:00")
    assert align_report_dates_to_8k(earn, filings, 1).loc[0, "report_date"] == pd.Timestamp("2024-11-07")
    earn, filings = _earn_8k("2024-11-11", "2024-11-07 16:22:00")         # 4 дня — не трогаем (warning в validate)
    assert align_report_dates_to_8k(earn, filings, 1).loc[0, "report_date"] == pd.Timestamp("2024-11-11")
    earn, filings = _earn_8k("2024-11-08", "2024-11-07 16:22:00")
    out = align_report_dates_to_8k(earn, filings, 1, rule="earnings_source")
    assert out.loc[0, "report_date"] == pd.Timestamp("2024-11-08")
