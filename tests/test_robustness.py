"""Этап 4: отраслевая модель, placebo, перестановочный тест, сетка устойчивости (ТЗ 5.3).

Тесты с известным ответом на синтетике; свойства на снимке — в test_headline.py.
"""

import numpy as np
import pandas as pd
import pytest

from src.config import ConfigError, parse_config
from src.events import build_events, trading_calendar
from src.metrics import event_study
from src.robustness import (_sample_mask, permutation_test, placebo_events, placebo_passed, placebo_summary,
                            robustness_grid, run_robustness)
from src.schemas import check_contract
from tests.conftest import SMALL_CONFIG, make_clean_tables


def _events(cfg, tables):
    return build_events(tables["earnings"], tables["filings_8k"], tables["prices"], cfg)


def test_sector_model_equals_market_model_when_etf_is_spy(small_cfg, clean_tables):
    """Если цены отраслевого ETF совпадают с SPY, отраслевая модель даёт тот же CAR, что market model."""
    p = clean_tables["prices"]
    spy = p[p["ticker"] == "SPY"]
    for etf in ("XLK", "XLE"):
        p.loc[p["ticker"] == etf, ["close", "adj_close"]] = spy[["close", "adj_close"]].to_numpy()
    res = event_study(_events(small_cfg, clean_tables), p, small_cfg, models=("market_model", "sector_model"))
    c = res["car"].pivot_table(index=["event_id", "window"], columns="model", values=["car", "car_sd"])
    np.testing.assert_allclose(c[("car", "sector_model")], c[("car", "market_model")], rtol=0, atol=1e-15)
    np.testing.assert_allclose(c[("car_sd", "sector_model")], c[("car_sd", "market_model")], rtol=0, atol=1e-15)


def test_sector_model_uses_company_etf(small_cfg, clean_tables):
    """AR отраслевой модели = R − (α + β·R_ETF) с ETF своей компании (AAA → XLK, BBB → XLE)."""
    res = event_study(_events(small_cfg, clean_tables), clean_tables["prices"], small_cfg, models=("sector_model",))
    ar = res["abnormal_returns"]
    p = clean_tables["prices"].pivot(index="date", columns="ticker", values="adj_close")
    r = p / p.shift(1) - 1
    for ticker, etf in (("AAA", "XLK"), ("BBB", "XLE")):
        a = ar[ar["ticker"] == ticker].dropna(subset=["mkt_ret"])
        np.testing.assert_allclose(a["mkt_ret"], r.loc[a["date"], etf].to_numpy(), rtol=1e-12)


def test_default_models_unchanged(small_cfg, clean_tables):
    """Основной расчёт (этапы 2–3) по-прежнему считает только market model и market-adjusted."""
    res = event_study(_events(small_cfg, clean_tables), clean_tables["prices"], small_cfg)
    assert set(res["car"]["model"]) == {"market_model", "market_adjusted"}


def test_placebo_dates_respect_distance_and_sample(small_cfg, clean_tables):
    ev = _events(small_cfg, clean_tables)
    cal = trading_calendar(clean_tables["prices"], "SPY")
    pe = placebo_events(ev, cal, small_cfg, np.random.default_rng(0))
    check_contract(pe, "events")
    draws = small_cfg.robustness["placebo_draws_per_event"]
    assert pe.groupby("ticker").size().to_dict() == {t: draws * n for t, n in ev.groupby("ticker").size().items()}
    assert pe["event_id"].is_unique and (pe["status"] == "ok").all()
    assert pe["day0"].between(small_cfg.start_date, small_cfg.end_date).all()
    dist = small_cfg.robustness["placebo_min_distance"]
    for t, g in pe.groupby("ticker"):
        real = cal.get_indexer(ev.loc[ev["ticker"] == t, "day0"])
        fake = cal.get_indexer(g["day0"])
        assert np.abs(fake[:, None] - real[None, :]).min() >= dist
    assert (pe["main_start"] == 0).all() and (pe["main_end"] == 1).all()


def test_placebo_is_reproducible(small_cfg, clean_tables):
    ev = _events(small_cfg, clean_tables)
    cal = trading_calendar(clean_tables["prices"], "SPY")
    a = placebo_events(ev, cal, small_cfg, np.random.default_rng(7))
    b = placebo_events(ev, cal, small_cfg, np.random.default_rng(7))
    c = placebo_events(ev, cal, small_cfg, np.random.default_rng(8))
    pd.testing.assert_frame_equal(a, b)
    assert not a["day0"].equals(c["day0"])


def test_placebo_fails_when_not_enough_dates(clean_tables):
    raw = {**SMALL_CONFIG, "robustness": {**SMALL_CONFIG["robustness"], "placebo_draws_per_event": 100}}
    cfg = parse_config(raw)
    tables = make_clean_tables(cfg)
    with pytest.raises(ValueError, match="кандидатов"):
        placebo_events(_events(cfg, tables), trading_calendar(tables["prices"], "SPY"), cfg, np.random.default_rng(0))


def test_placebo_summary_known_answer():
    car = pd.DataFrame({"event_id": ["a", "b", "c", "d"], "model": "market_model", "window": "main",
                        "car": [0.01, -0.01, 0.03, -0.01], "scar": [0.5, -3.0, 2.5, 0.1]})
    ev = pd.DataFrame({"event_id": ["a", "b", "c", "d"], "status": ["ok", "ok", "ok", "excluded"]})
    s = placebo_summary(car, ev, "placebo")
    check_contract(s, "placebo")
    r = s.iloc[0]
    assert r["n"] == 3 and r["mean"] == pytest.approx(0.01)
    assert r["share_sig"] == pytest.approx(2 / 3)          # |−3,0| и |2,5| > 1,96
    assert r["mean_abs"] == pytest.approx(0.05 / 3)


@pytest.mark.parametrize("mean, p, passed", [(-0.001, 0.2, True), (-0.001, 0.01, False), (0.004, 0.3, False)])
def test_placebo_criterion(small_cfg, mean, p, passed):
    s = pd.DataFrame({"sample": ["placebo"], "model": ["market_model"], "mean": [mean], "p_t": [p]})
    assert placebo_passed(s, small_cfg) is passed


def _perm_table(n=120, signal=1.0, seed=0):
    rng = np.random.default_rng(seed)
    s = rng.normal(0, 0.01, n)
    return pd.DataFrame({"event_id": [f"e{k}" for k in range(n)], "surprise": s,
                         "car": signal * s + rng.normal(0, 0.01, n),
                         "rev_growth": rng.normal(0, 0.1, n), "ni_growth": rng.normal(0, 0.1, n),
                         "margin_change": rng.normal(0, 0.01, n),
                         "quarter": np.where(np.arange(n) % 2 == 0, "2023Q1", "2023Q2"),
                         "cluster": [f"w{k % 30}" for k in range(n)]})


def test_permutation_real_statistics_match_regression(small_cfg):
    """Реальный b₁ перестановочного теста совпадает с b₁ полной регрессии stats.run_regressions."""
    from src.stats import run_regressions

    t = _perm_table(signal=3.0)
    perm = permutation_test(t, small_cfg, np.random.default_rng(0))
    check_contract(perm["summary"], "permutation")
    reg = run_regressions(t, (0.01, 0.99), True)
    b = reg[(reg["spec"] == "full") & (reg["term"] == "surprise")]["coef"].iloc[0]
    assert perm["summary"].set_index("statistic").loc["b1_full", "real"] == pytest.approx(b, rel=1e-10)


def test_permutation_strong_signal_gives_minimal_p(small_cfg):
    perm = permutation_test(_perm_table(signal=3.0), small_cfg, np.random.default_rng(0))["summary"]
    n = small_cfg.robustness["permutations"]
    assert (perm["n_extreme"] == 0).all()
    assert perm["p_value"].tolist() == pytest.approx([1 / (n + 1)] * 2)


def test_permutation_no_signal_gives_large_p(small_cfg):
    perm = permutation_test(_perm_table(signal=0.0, seed=3), small_cfg, np.random.default_rng(0))["summary"]
    assert (perm["p_value"] > 0.05).all()
    assert (perm["perm_q025"] < 0).all() and (perm["perm_q975"] > 0).all()


def test_permutation_too_few_events(small_cfg):
    perm = permutation_test(_perm_table(n=4), small_cfg, np.random.default_rng(0))["summary"]
    assert perm["real"].isna().all() and perm["p_value"].isna().all()


def _grid_table(n=150, seed=0):
    t = _perm_table(n=n, signal=3.0, seed=seed)
    for model in ("market_model", "market_adjusted", "sector_model"):
        for w in ("main", "event_wide"):
            t[f"car__{model}__{w}"] = t["car"] + (0.0 if (model, w) == ("market_model", "main") else 1e-4)
    t["sue"] = t["surprise"].sample(frac=1, random_state=1).to_numpy()   # SUE без связи с CAR
    t["surprise_source"] = ["consensus"] * (n - 5) + ["sue"] * 5
    t["earnings_source"] = ["alphavantage"] * (n - 10) + ["yfinance"] * 10
    t["time_check_8k"] = ["match"] * (n - 2) + ["conflict"] * 2
    t["ticker"] = [f"T{i % 15:02d}" for i in range(n)]                      # для кластеров по компаниям (п. 9)
    t["report_date"] = pd.Timestamp("2023-01-02") + pd.to_timedelta(np.arange(n) * 3, unit="D")
    return t


def test_robustness_grid_flags(small_cfg):
    g = robustness_grid(_grid_table(), small_cfg)
    check_contract(g, "robustness")
    r = g.set_index("variant")
    assert r.loc["base", "robust"]
    assert r.loc["base", "model"] == "market_model" and r.loc["base", "window"] == "main"
    assert r.loc[["market_adjusted/main", "sector_model/event_wide", "no_winsor"], "robust"].all()
    assert not r.loc["sue", "robust"]                       # связь сюрприза с CAR пропала
    assert r.loc["consensus_only", "n_events"] == 145
    assert r.loc["alphavantage_only", "n_events"] == 140
    assert r.loc["time_confirmed_8k", "n_events"] == 148


def test_sample_masks(small_cfg):
    t = _grid_table(n=40)
    t.loc[0, "event_id"] = "ADBE_2022-09-15"
    cfg = parse_config({**SMALL_CONFIG, "analysis": {**SMALL_CONFIG["analysis"],
                                                     "case_notes": {"ADBE_2022-09-15": "Figma"}}})
    assert _sample_mask(t, "no_confounded", cfg).sum() == 39
    t.loc[1, "sue"] = np.nan
    assert _sample_mask(t, "sue_available", cfg).sum() == 39
    with pytest.raises(ValueError):
        _sample_mask(t, "nonsense", cfg)


def test_run_robustness_requires_config_keys(small_cfg, clean_tables):
    raw = {k: v for k, v in SMALL_CONFIG.items() if k != "robustness"}
    cfg = parse_config(raw)
    with pytest.raises(ConfigError, match="robustness"):
        run_robustness({}, clean_tables, cfg)


def test_sector_model_requires_etf_in_config(small_cfg, clean_tables):
    from src.metrics import MetricsError

    ev = _events(small_cfg, clean_tables)
    ev.loc[0, "ticker"] = "ZZZ"
    with pytest.raises(MetricsError, match="отраслевого ETF"):
        event_study(ev, clean_tables["prices"], small_cfg, models=("sector_model",))
