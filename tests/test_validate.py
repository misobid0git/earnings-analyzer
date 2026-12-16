"""Проверки данных: чистые данные проходят, испорченные — ловятся (ТЗ 5.1, «тесты, которые должны упасть»)."""

import pandas as pd
import pytest

from src.validate import DataValidationError, assert_ok, run_all


def errors(report, check=None):
    e = report[report["severity"] == "error"]
    return e if check is None else e[e["check"] == check]


def warnings(report, check):
    return report[(report["severity"] == "warning") & (report["check"] == check)]


def test_clean_data_passes(clean_tables, small_cfg):
    report = run_all(clean_tables, small_cfg)
    assert errors(report).empty, report[report["severity"] == "error"].to_string()
    assert_ok(report)
    assert not report[report["check"] == "date_match_8k"].empty


def test_duplicate_event_fails(clean_tables, small_cfg):
    e = clean_tables["earnings"]
    clean_tables["earnings"] = pd.concat([e, e.iloc[[0]]], ignore_index=True)
    report = run_all(clean_tables, small_cfg)
    assert len(errors(report, "duplicate_event")) >= 1
    with pytest.raises(DataValidationError, match="duplicate_event"):
        assert_ok(report)


def test_price_times_100_fails(clean_tables, small_cfg):
    p = clean_tables["prices"]
    i = p.index[(p["ticker"] == "AAA")][300]
    p.loc[i, ["close", "adj_close"]] *= 100
    report = run_all(clean_tables, small_cfg)
    bad = errors(report, "suspicious_return")
    assert set(bad["ticker"]) == {"AAA"} and len(bad) == 2  # скачок вверх и обратно


def test_allowed_jump_whitelist(clean_tables, small_cfg):
    p = clean_tables["prices"]
    g = p[p["ticker"] == "AAA"]
    i = g.index[300]
    p.loc[g.index[300:], ["close", "adj_close"]] *= 3  # «настоящий» скачок +200%
    small_cfg.validation["allowed_jumps"] = [f"AAA:{p.loc[i, 'date'].date()}"]
    assert errors(run_all(clean_tables, small_cfg), "suspicious_return").empty


def test_swapped_dates_fail(clean_tables, small_cfg):
    e = clean_tables["earnings"]
    e.loc[0, ["fiscal_date_ending", "report_date"]] = e.loc[0, ["report_date", "fiscal_date_ending"]].values
    report = run_all(clean_tables, small_cfg)
    assert len(errors(report, "report_before_quarter_end")) == 1


def test_long_report_lag_is_warning(clean_tables, small_cfg):
    e = clean_tables["earnings"]
    e.loc[0, "fiscal_date_ending"] = e.loc[0, "report_date"] - pd.Timedelta(days=120)
    report = run_all(clean_tables, small_cfg)
    assert len(warnings(report, "report_lag_too_long")) == 1 and errors(report).empty


def test_negative_revenue_fails(clean_tables, small_cfg):
    f = clean_tables["fundamentals"]
    f.loc[f.index[f["concept"] == "revenue"][0], "val"] = -5.0
    assert len(errors(run_all(clean_tables, small_cfg), "negative_revenue")) == 1


def test_nonpositive_price_fails(clean_tables, small_cfg):
    clean_tables["prices"].loc[10, "adj_close"] = 0.0
    assert len(errors(run_all(clean_tables, small_cfg), "nonpositive_price")) == 1


def test_missing_benchmark_fails(clean_tables, small_cfg):
    p = clean_tables["prices"]
    clean_tables["prices"] = p[p["ticker"] != "SPY"].reset_index(drop=True)
    assert len(errors(run_all(clean_tables, small_cfg), "benchmark_missing")) == 1


def test_bad_report_time_fails(clean_tables, small_cfg):
    clean_tables["earnings"].loc[0, "report_time"] = "evening"
    assert len(errors(run_all(clean_tables, small_cfg), "bad_report_time")) == 1


def test_inconsistent_surprise_warns(clean_tables, small_cfg):
    clean_tables["earnings"].loc[0, "eps_surprise"] = 1.0
    assert len(warnings(run_all(clean_tables, small_cfg), "surprise_inconsistent")) == 1


def test_8k_date_mismatch_warns(clean_tables, small_cfg):
    k = clean_tables["filings_8k"]
    first = k.index[k["ticker"] == "AAA"][0]
    k.loc[first, "acceptance_datetime"] += pd.Timedelta(days=5)
    w = warnings(run_all(clean_tables, small_cfg), "date_mismatch_8k")
    assert list(w["ticker"]) == ["AAA"]


def test_missing_ticker_and_price_gap_warn(clean_tables, small_cfg):
    e = clean_tables["earnings"]
    clean_tables["earnings"] = e[e["ticker"] != "BBB"].reset_index(drop=True)
    p = clean_tables["prices"]
    gap = (p["ticker"] == "AAA") & p["date"].between("2023-05-01", "2023-05-20")
    clean_tables["prices"] = p[~gap].reset_index(drop=True)
    report = run_all(clean_tables, small_cfg)
    assert list(warnings(report, "ticker_missing")["ticker"]) == ["BBB"]
    assert list(warnings(report, "price_gap")["ticker"]) == ["AAA"]
