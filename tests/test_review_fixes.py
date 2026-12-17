"""Тесты на ошибки, найденные по замечаниям рецензента (декабрь 2026, п. 1–4, 9, 11, 13).

Каждый тест на снимке ловит конкретную найденную ошибку, если её вернуть:
* п. 2: EPS Honeywell в Alpha Vantage ровно в 2 раза больше пресс-релизов;
* п. 1: цифры XBRL, впервые раскрытые после даты отчёта (look-ahead);
* п. 4: сплиты NVDA, WMT и выделения MRK, HON в ценах;
* п. 3: база EPS источника (GAAP / adjusted) против консенсуса.
Синтетические тесты проверяют сами функции на известных ответах.
"""

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.eps_audit import eps_audit, price_action_jumps, split_factor, ticker_summary
from src.events import confounding_8k
from src.fundamentals import apply_eps_scale
from src.main import run_analysis
from src.schemas import check_contract
from src.snapshot import load_snapshot
from src.stats import ols_cluster


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def tables(cfg):
    return load_snapshot(cfg.path("snapshot"))


@pytest.fixture(scope="module")
def res(tables, cfg):
    return run_analysis(tables, cfg)


# --------------------------------------------------------------------------- синтетика


def test_split_factor_multiplies_later_splits_only():
    splits = [{"ticker": "NVDA", "date": "2021-07-20", "ratio": 4}, {"ticker": "NVDA", "date": "2024-06-10", "ratio": 10}]
    assert split_factor("NVDA", pd.Timestamp("2021-05-26"), splits) == 40
    assert split_factor("NVDA", pd.Timestamp("2024-05-22"), splits) == 10
    assert split_factor("NVDA", pd.Timestamp("2024-08-28"), splits) == 1
    assert split_factor("AAPL", pd.Timestamp("2021-05-26"), splits) == 1


def test_apply_eps_scale_scales_eps_and_consensus_not_percent():
    e = pd.DataFrame({"ticker": ["HON", "AAPL"], "report_date": pd.to_datetime(["2025-10-23", "2025-10-30"]),
                      "eps_reported": [5.64, 1.85], "eps_estimated": [5.13, 1.77], "eps_surprise": [0.51, 0.08],
                      "eps_surprise_pct": [9.94, 4.52]})
    out = apply_eps_scale(e, [{"ticker": "HON", "factor": 0.5}])
    assert out.loc[0, ["eps_reported", "eps_estimated", "eps_surprise"]].tolist() == [2.82, 2.565, 0.255]
    assert out.loc[0, "eps_surprise_pct"] == 9.94
    assert out.loc[1, "eps_reported"] == 1.85
    assert e.loc[0, "eps_reported"] == 5.64        # вход не изменён


def test_two_way_clustering_with_identical_dimensions_equals_one_way():
    rng = np.random.default_rng(1)
    X = np.column_stack([np.ones(200), rng.normal(size=200)])
    y = X @ [0.1, 0.5] + rng.normal(size=200)
    cl = np.repeat(np.arange(20), 10)
    one, two = ols_cluster(y, X, cl), ols_cluster(y, X, cl, cl)
    np.testing.assert_allclose(one["se"], two["se"])


def test_confounding_8k_flags_material_items_only():
    ev = pd.DataFrame({"event_id": ["A_2024-01-10", "B_2024-01-10"], "ticker": ["A", "B"],
                       "report_date": pd.to_datetime(["2024-01-10", "2024-01-10"])})
    f = pd.DataFrame({"ticker": ["A", "B", "B"], "filing_date": ["2024-01-10", "2024-01-10", "2024-03-01"],
                      "items": ["2.02,5.02,9.01", "2.02,7.01,8.01,9.01", "2.02,1.01"]})
    out = confounding_8k(ev, f, ["1.01", "5.02"], (-1, 3)).set_index("event_id")
    assert out.loc["A_2024-01-10", "confounded_8k"] and out.loc["A_2024-01-10", "other_8k_items"] == "5.02"
    assert not out.loc["B_2024-01-10", "confounded_8k"]      # 7.01, 8.01 — рутина; 1.01 — вне окна


# --------------------------------------------------------------------------- п. 2: Honeywell


def test_honeywell_eps_matches_press_release(res):
    """Пресс-релиз Honeywell за 3 кв. 2025: adjusted EPS $2,82 (GAAP $2,86). Alpha Vantage отдаёт 5,64."""
    f = res["features"].set_index("event_id")
    assert f.loc["HON_2025-10-23", "eps_reported"] == pytest.approx(2.82)
    assert f.loc["HON_2025-10-23", "eps_estimated"] == pytest.approx(2.565)


def test_every_ticker_eps_scale_matches_gaap(res):
    """После поправок config.yaml медиана EPS источника / GAAP EPS у каждой компании в допуске."""
    s = res["eps_audit_tickers"]
    assert s["scale_ok"].all(), s[~s["scale_ok"]].to_string()
    assert len(s) == 30


def test_scale_check_catches_honeywell_without_fix(tables, cfg):
    """Если убрать поправку масштаба, проверка обязана найти Honeywell (медиана ≈ 2)."""
    from dataclasses import replace

    raw = {**cfg.surprise, "eps_scale": []}
    res0 = run_analysis(tables, replace(cfg, surprise=raw))
    s = res0["eps_audit_tickers"].set_index("ticker")
    assert not s.loc["HON", "scale_ok"] and s.loc["HON", "median_ratio"] == pytest.approx(2.0, abs=0.2)
    assert s.drop("HON")["scale_ok"].all()


# --------------------------------------------------------------------------- п. 4: сплиты и выделения


def test_split_adjusted_eps_matches_gaap_for_split_companies(res):
    """NVDA (4:1 в 2021, 10:1 в 2024), WMT (3:1 в 2024): EPS Alpha Vantage уже в текущем числе акций."""
    s = res["eps_audit_tickers"].set_index("ticker")
    for t in ("NVDA", "WMT"):
        assert 0.9 <= s.loc[t, "median_ratio"] <= 1.15


def test_prices_have_no_jump_on_corporate_action_dates(tables, cfg):
    j = price_action_jumps(tables["prices"], cfg)
    assert len(j) == 5 and j["ok"].all(), j.to_string()


# --------------------------------------------------------------------------- п. 1: look-ahead


def test_prior_year_figures_were_public_on_report_date(res):
    f = res["features"]
    for col in ("rev_prev_filed", "ni_prev_filed"):
        known = f[col].notna()
        assert (f.loc[known, col] <= f.loc[known, "report_date"]).all()


def test_current_quarter_figures_come_from_same_quarter_filing(res, cfg):
    lag = int(cfg.features["max_current_filed_lag_days"])
    f = res["features"]
    for col in ("rev_filed", "ni_filed"):
        known = f[col].notna()
        days = (f.loc[known, col] - f.loc[known, "report_date"]).dt.days
        assert days.between(0, lag).all(), f.loc[known][~days.between(0, lag)][["event_id", col]].to_string()


def test_restated_comparatives_no_longer_used(res):
    """JNJ 2023-01-24: выручка Q4 2022 до 2024 г. раскрыта только в пересчёте (выделение Kenvue) — не берётся."""
    f = res["features"].set_index("event_id")
    assert np.isnan(f.loc["JNJ_2023-01-24", "rev"])


# --------------------------------------------------------------------------- п. 3, 9, 11 в отчёте


def test_eps_audit_contract_and_flags(res):
    a = res["eps_audit"]
    check_contract(a, "eps_audit")
    assert len(a) == len(res["features"])
    flagged = set(a.loc[a["basis_flag"], "event_id"])
    assert {"LMT_2025-07-22", "BAC_2024-01-12"} <= flagged


def test_robustness_has_reviewer_variants(res, tables, cfg):
    from src.robustness import run_robustness

    grid = run_robustness(res, tables, cfg)["robustness"].set_index("variant")
    for v in ("cluster_firm", "cluster_firm_week", "no_basis_flag", "no_confounded_8k"):
        assert v in grid.index
    assert grid.loc["cluster_firm", "cluster"] == "firm"
    # кластеры по компаниям меняют только ошибки, не коэффициенты
    assert grid.loc["cluster_firm", "b1"] == pytest.approx(grid.loc["base", "b1"])
    assert grid.loc["cluster_firm", "diff"] == pytest.approx(grid.loc["base", "diff"])


# --------------------------------------------------------------------------- п. 17: штамп версии


def test_config_hash_changes_with_parameters_only(cfg):
    from dataclasses import replace

    from src.provenance import config_hash, provenance

    assert config_hash(cfg) == config_hash(load_config())
    raw = {**cfg.raw, "surprise": {**cfg.raw["surprise"], "price_day": 3}}
    assert config_hash(replace(cfg, raw=raw)) != config_hash(cfg)
    p = provenance(cfg)
    assert set(p["snapshot_sha256"]) == {"earnings", "filings_8k", "fundamentals", "prices"}
    assert len(p["config_sha256"]) == 64
