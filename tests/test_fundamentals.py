"""Этап 3: кварталы из XBRL, Q4 из годовых данных, рост, маржа, SURP и SUE (ТЗ 2.4, 3.1, 5.1)."""

import numpy as np
import pandas as pd
import pytest

from src.fundamentals import (
    build_features,
    consensus_excluded,
    first_disclosure,
    growth_features,
    pick_pair,
    quarterly_facts,
    surprise_checks,
    surprise_measures,
)
from src.schemas import check_contract, conform
from tests.helpers_es import cfg_with, earnings_rows, prices_from_returns


def fact(start, end, val, filed, tag="Revenues", concept="revenue", ticker="AAA", fp="Q1"):
    return {"ticker": ticker, "cik": 1, "concept": concept, "tag": tag, "unit": "USD", "start": start, "end": end,
            "val": val, "fy": 2023.0, "fp": fp, "form": "10-Q" if fp != "FY" else "10-K", "filed": filed,
            "accn": f"{tag}-{end}-{filed}"}


def facts(rows):
    return conform(pd.DataFrame(rows), "fundamentals")


# --------------------------------------------------------------------------- первое раскрытие и Q4


def test_first_disclosure_keeps_earliest_filed():
    """Одна и та же цифра в двух отчётах: берётся первое раскрытие, а не пересчитанное позже."""
    f = facts([fact("2023-01-01", "2023-03-31", 105.0, "2024-05-01"),   # пересчёт в отчёте следующего года
               fact("2023-01-01", "2023-03-31", 100.0, "2023-05-01")])
    out = first_disclosure(f)
    assert len(out) == 1 and out["val"].iloc[0] == 100.0


def test_q4_from_annual(small_cfg):
    """ТЗ 5.1: год 100, Q1–Q3 = 20 + 25 + 25 → Q4 = 30, период ≈ 90 дней."""
    f = facts([fact("2023-01-01", "2023-03-31", 20, "2023-05-01"),
               fact("2023-04-01", "2023-06-30", 25, "2023-08-01"),
               fact("2023-07-01", "2023-09-30", 25, "2023-11-01"),
               fact("2023-01-01", "2023-12-31", 100, "2024-02-01", fp="FY")])
    q = quarterly_facts(f, small_cfg)
    q4 = q[q["end"] == pd.Timestamp("2023-12-31")]
    assert len(q4) == 1
    assert q4["val"].iloc[0] == pytest.approx(30.0)
    assert bool(q4["derived"].iloc[0])
    assert q4["start"].iloc[0] == pd.Timestamp("2023-10-01")
    assert len(q[~q["derived"]]) == 3                       # годовой факт сам кварталом не стал


def test_q4_not_derived_without_three_quarters(small_cfg):
    f = facts([fact("2023-01-01", "2023-03-31", 20, "2023-05-01"),
               fact("2023-04-01", "2023-06-30", 25, "2023-08-01"),
               fact("2023-01-01", "2023-12-31", 100, "2024-02-01", fp="FY")])
    q = quarterly_facts(f, small_cfg)
    assert (q["end"] == pd.Timestamp("2023-12-31")).sum() == 0     # пропуск остаётся пропуском


def test_q4_reported_directly_is_not_overwritten(small_cfg):
    f = facts([fact("2023-01-01", "2023-03-31", 20, "2023-05-01"),
               fact("2023-04-01", "2023-06-30", 25, "2023-08-01"),
               fact("2023-07-01", "2023-09-30", 25, "2023-11-01"),
               fact("2023-10-01", "2023-12-31", 31, "2024-02-01", fp="Q4"),
               fact("2023-01-01", "2023-12-31", 100, "2024-02-01", fp="FY")])
    q = quarterly_facts(f, small_cfg)
    q4 = q[q["end"] == pd.Timestamp("2023-12-31")]
    assert len(q4) == 1 and q4["val"].iloc[0] == 31 and not q4["derived"].iloc[0]


def test_half_year_and_ytd_facts_are_not_quarters(small_cfg):
    f = facts([fact("2023-01-01", "2023-06-30", 45, "2023-08-01", fp="Q2")])   # 6 месяцев нарастающим итогом
    assert quarterly_facts(f, small_cfg).empty


# --------------------------------------------------------------------------- выбор тега


def test_pick_pair_uses_same_tag_for_both_quarters():
    """Рост не считается между разными тегами: берётся первый тег, у которого есть оба квартала."""
    q = pd.DataFrame({
        "ticker": "AAA", "concept": "revenue",
        "tag": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                "RevenueFromContractWithCustomerExcludingAssessedTax"],
        "start": pd.to_datetime(["2024-01-01", "2024-01-01", "2023-01-01"]),
        "end": pd.to_datetime(["2024-03-31", "2024-03-31", "2023-03-31"]),
        "val": [120.0, 110.0, 100.0], "filed": pd.Timestamp("2024-05-01"), "derived": False})
    r = pick_pair(q, "revenue", pd.Timestamp("2024-03-31"), tol=10)
    assert (r["cur"], r["prev"], r["tag"]) == (110.0, 100.0, "RevenueFromContractWithCustomerExcludingAssessedTax")


def test_pick_pair_tolerates_52_53_week_year_ends():
    """AAPL: квартал Alpha Vantage 2025-09-30, в XBRL 2025-09-27 и год назад 2024-09-28."""
    q = pd.DataFrame({"ticker": "AAPL", "concept": "revenue", "tag": "Revenues",
                      "start": pd.to_datetime(["2025-06-29", "2024-06-30"]),
                      "end": pd.to_datetime(["2025-09-27", "2024-09-28"]),
                      "val": [102.0, 95.0], "filed": pd.Timestamp("2025-11-01"), "derived": False})
    r = pick_pair(q, "revenue", pd.Timestamp("2025-09-27"), tol=10)
    assert (r["cur"], r["prev"]) == (102.0, 95.0)
    r = pick_pair(q, "revenue", pd.Timestamp("2026-09-30"), tol=10)
    assert np.isnan(r["cur"]) and np.isnan(r["prev"]) and r["tag"] is None


# --------------------------------------------------------------------------- look-ahead (п. 1 замечаний)


def _pit_facts():
    """Q1 2023 раскрыт в 10-Q 2023-05-01 (100) и пересчитан в 10-Q 2024-05-01 (90, другой тег);
    Q1 2024 раскрыт в 10-Q 2024-05-01 (120)."""
    return pd.DataFrame({
        "ticker": "AAA", "concept": "revenue",
        "tag": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                "RevenueFromContractWithCustomerExcludingAssessedTax"],
        "start": pd.to_datetime(["2023-01-01", "2023-01-01", "2024-01-01"]),
        "end": pd.to_datetime(["2023-03-31", "2023-03-31", "2024-03-31"]),
        "val": [100.0, 90.0, 120.0],
        "filed": pd.to_datetime(["2023-05-01", "2024-05-01", "2024-05-01"]), "derived": False})


def test_pick_pair_prior_year_only_as_known_on_report_date():
    """Пересчитанная задним числом цифра q−4 (раскрыта после даты отчёта) не используется."""
    r = pick_pair(_pit_facts(), "revenue", pd.Timestamp("2024-03-31"), tol=10,
                  report_date=pd.Timestamp("2024-04-25"), max_current_lag=100)
    # пара по тегу RevenueFromContract… требует q−4 = 90, раскрытое 2024-05-01 > 2024-04-25 — нельзя;
    # у тега Revenues нет q — рост не определён, но q берётся
    assert r["cur"] == 120.0 and np.isnan(r["prev"])
    assert r["cur_filed"] == pd.Timestamp("2024-05-01")


def test_pick_pair_without_report_date_keeps_old_behaviour():
    r = pick_pair(_pit_facts(), "revenue", pd.Timestamp("2024-03-31"), tol=10)
    assert (r["cur"], r["prev"]) == (120.0, 90.0)


def test_pick_pair_current_quarter_first_seen_a_year_later_is_rejected():
    """Цифра квартала, впервые раскрытая через год (сравнительные данные следующего отчёта), — look-ahead."""
    q = _pit_facts()
    q.loc[2, "filed"] = pd.Timestamp("2025-05-01")
    r = pick_pair(q, "revenue", pd.Timestamp("2024-03-31"), tol=10,
                  report_date=pd.Timestamp("2024-04-25"), max_current_lag=100)
    assert np.isnan(r["cur"]) and r["tag"] is None


# --------------------------------------------------------------------------- рост и маржа


def test_growth_with_loss_in_base_is_positive():
    """ТЗ 5.1: NI с −2 до +1 → рост положительный (делим на модуль базы): (1 − (−2)) / 2 = +150%."""
    g = growth_features(rev=100.0, rev_prev=100.0, ni=1.0, ni_prev=-2.0, ni_base_min_share=0.01)
    assert g["ni_growth"] == pytest.approx(1.5)
    assert g["ni_growth_flag"] == "ok"


def test_growth_small_base_is_undefined():
    """|NI_{q−4}| < 1% выручки → рост прибыли не определён и не идёт в регрессию."""
    g = growth_features(rev=1000.0, rev_prev=1000.0, ni=50.0, ni_prev=5.0, ni_base_min_share=0.01)
    assert np.isnan(g["ni_growth"]) and g["ni_growth_flag"] == "small_base"
    assert g["rev_growth"] == pytest.approx(0.0)
    assert g["margin_change"] == pytest.approx(0.045)          # 5% − 0,5%: маржа считается


def test_growth_revenue_and_margin_by_hand():
    g = growth_features(rev=120.0, rev_prev=100.0, ni=18.0, ni_prev=20.0, ni_base_min_share=0.01)
    assert g["rev_growth"] == pytest.approx(0.20)
    assert g["ni_growth"] == pytest.approx(-0.10)
    assert g["margin"] == pytest.approx(0.15)
    assert g["margin_change"] == pytest.approx(-0.05)          # 15% − 20% = −5 п.п.


def test_growth_missing_prior_year():
    g = growth_features(rev=120.0, rev_prev=np.nan, ni=18.0, ni_prev=np.nan, ni_base_min_share=0.01)
    assert np.isnan(g["rev_growth"]) and np.isnan(g["ni_growth"]) and np.isnan(g["margin_change"])
    assert g["ni_growth_flag"] == "missing"


# --------------------------------------------------------------------------- сюрприз


def test_surp_and_sue_by_hand():
    """EPS 1,10, консенсус 1,00, год назад 0,90, P(−2) = 50: SURP = 0,2%, SUE = 0,4%."""
    s = surprise_measures(1.10, 1.00, 0.90, 50.0, consensus_ok=True)
    assert s["surp"] == pytest.approx(0.002) and s["sue"] == pytest.approx(0.004)
    assert s["surprise"] == pytest.approx(0.002) and s["surprise_source"] == "consensus"


def test_sue_fallback_when_consensus_excluded():
    s = surprise_measures(1.10, 1.00, 0.90, 50.0, consensus_ok=False)
    assert np.isnan(s["surp"]) and s["surprise"] == pytest.approx(0.004) and s["surprise_source"] == "sue"
    s = surprise_measures(1.10, np.nan, np.nan, 50.0, consensus_ok=True)
    assert np.isnan(s["surprise"]) and s["surprise_source"] == "none"


def test_consensus_exclusion_rule():
    rules = [{"ticker": "WMT", "from": "2021-01-01", "to": "2024-02-29", "reason": "сплит"}]
    assert consensus_excluded("WMT", pd.Timestamp("2023-11-16"), rules) == "сплит"
    assert consensus_excluded("WMT", pd.Timestamp("2024-05-16"), rules) == ""
    assert consensus_excluded("AAPL", pd.Timestamp("2023-11-16"), rules) == ""


# --------------------------------------------------------------------------- build_features целиком


def _feature_inputs(tmp_path, exclude=None):
    """Одна компания AAA, отчёт за Q1 2024 (post-market 2024-04-25), год назад — Q1 2023."""
    cfg = cfg_with(tmp_path)
    if exclude is not None:
        cfg.surprise["exclude_consensus"] = exclude
    dates = pd.bdate_range("2024-04-01", "2024-05-10")
    n = len(dates) - 1
    prices = prices_from_returns(dates, {"AAA": np.zeros(n), "SPY": np.zeros(n)}, base={"AAA": 50.0})
    earn = earnings_rows([
        {"ticker": "AAA", "fiscal_date_ending": "2023-03-31", "report_date": "2023-04-27",
         "report_time": "post-market", "eps_reported": 0.90, "eps_estimated": 0.85},
        {"ticker": "AAA", "fiscal_date_ending": "2024-03-31", "report_date": "2024-04-25",
         "report_time": "post-market", "eps_reported": 1.10, "eps_estimated": 1.00, "eps_surprise_pct": 10.0},
    ])
    fund = facts([
        fact("2023-01-01", "2023-03-31", 1000.0, "2023-05-01"),
        fact("2024-01-01", "2024-03-31", 1200.0, "2024-05-01"),
        fact("2023-01-01", "2023-03-31", 200.0, "2023-05-01", tag="NetIncomeLoss", concept="net_income"),
        fact("2024-01-01", "2024-03-31", 180.0, "2024-05-01", tag="NetIncomeLoss", concept="net_income"),
    ])
    events = pd.DataFrame({
        "event_id": ["AAA_2024-04-25"], "ticker": ["AAA"], "fiscal_date_ending": [pd.Timestamp("2024-03-31")],
        "report_date": [pd.Timestamp("2024-04-25")], "report_time": ["post-market"],
        "report_time_source": ["alphavantage"], "time_check_8k": ["match"], "day0": [pd.Timestamp("2024-04-26")],
        "main_start": [0], "main_end": [1], "status": ["ok"], "exclusion_reason": [""]})
    events = conform(events, "events")
    return cfg, events, earn, fund, prices


def test_build_features_end_to_end(tmp_path):
    cfg, events, earn, fund, prices = _feature_inputs(tmp_path)
    f = build_features(events, earn, fund, prices, cfg)
    check_contract(f, "features")
    r = f.iloc[0]
    assert r["price_m2"] == pytest.approx(50.0)                 # цены постоянные
    assert r["surp"] == pytest.approx(0.10 / 50)                # (1,10 − 1,00) / 50
    assert r["eps_prev_year"] == pytest.approx(0.90)
    assert r["sue"] == pytest.approx(0.20 / 50)                 # (1,10 − 0,90) / 50
    assert r["surprise_source"] == "consensus" and r["beat_miss"] == "beat"
    assert r["rev_growth"] == pytest.approx(0.20)
    assert r["ni_growth"] == pytest.approx(-0.10)
    assert r["margin_change"] == pytest.approx(0.15 - 0.20)
    assert r["rev_tag"] == "Revenues" and r["ni_tag"] == "NetIncomeLoss"


def test_build_features_price_is_two_trading_days_before_day0(tmp_path):
    """P(−2) — цена закрытия за 2 торговых дня до дня 0 (а не до даты отчёта)."""
    cfg, events, earn, fund, prices = _feature_inputs(tmp_path)
    prices.loc[(prices["ticker"] == "AAA") & (prices["date"] == pd.Timestamp("2024-04-24")), "close"] = 40.0
    f = build_features(events, earn, fund, prices, cfg)
    assert f["price_m2"].iloc[0] == pytest.approx(40.0)         # день 0 = пт 26.04 → день −2 = ср 24.04


def test_build_features_excluded_consensus_uses_sue(tmp_path):
    cfg, events, earn, fund, prices = _feature_inputs(
        tmp_path, exclude=[{"ticker": "AAA", "from": "2024-01-01", "to": "2024-12-31", "reason": "тест"}])
    f = build_features(events, earn, fund, prices, cfg)
    r = f.iloc[0]
    assert np.isnan(r["surp"]) and r["surprise_source"] == "sue" and r["surprise"] == pytest.approx(0.004)
    assert r["consensus_excluded"] == "тест" and r["beat_miss"] == "none"


def test_build_features_infers_quarter_without_fiscal_date(tmp_path):
    """Нет fiscal_date_ending (yfinance) → квартал = последний конец периода XBRL до даты отчёта."""
    cfg, events, earn, fund, prices = _feature_inputs(tmp_path)
    events["fiscal_date_ending"] = pd.NaT
    earn["fiscal_date_ending"] = pd.NaT
    f = build_features(events, earn, fund, prices, cfg)
    assert f["period_end"].iloc[0] == pd.Timestamp("2024-03-31") and f["period_source"].iloc[0] == "inferred"
    assert f["rev_growth"].iloc[0] == pytest.approx(0.20)


def test_surprise_checks_lists_large_surprises(tmp_path):
    cfg, events, earn, fund, prices = _feature_inputs(tmp_path)
    f = build_features(events, earn, fund, prices, cfg)
    assert surprise_checks(f, cfg).empty
    f.loc[0, "eps_surprise_pct"] = -96.3
    chk = surprise_checks(f, cfg)
    check_contract(chk, "data_quality_report")
    assert list(chk["key"]) == ["AAA_2024-04-25"] and chk["severity"].iloc[0] == "warning"
