"""Market model, AR/CAR и исключения (metrics.py, ТЗ 2.3, 3.2, 5.1)."""

import numpy as np
import pandas as pd
import pytest

from src.events import build_events
from src.metrics import MetricsError, event_study, fit_market_model, returns_matrix
from src.schemas import check_contract
from tests.helpers_es import cfg_with, earnings_rows, filings_rows, prices_from_returns


def synthetic(seed=1, n=400, alpha=0.001, beta=1.5, noise=0.002, jump_at=None, jump=0.05):
    """Синтетика из ТЗ 5.1: R_i = 0,001 + 1,5·R_m + шум; при jump_at — скачок в этот день."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n + 1)
    rm = rng.normal(0.0004, 0.01, n)
    ri = alpha + beta * rm + rng.normal(0, noise, n)
    if jump_at is not None:
        ri[jump_at - 1] += jump          # доходность дня dates[jump_at]
    return dates, prices_from_returns(dates, {"SPY": rm, "AAA": ri})


def run(tmp_path, prices, report_date, report_time="pre-market", windows=None):
    cfg = cfg_with(tmp_path, windows=windows)
    e = earnings_rows([{"ticker": "AAA", "report_date": report_date, "report_time": report_time}])
    ev = build_events(e, filings_rows([]), prices, cfg)
    return event_study(ev, prices, cfg)


def test_beta_recovered_and_jump_is_abnormal(tmp_path):
    dates, p = synthetic(jump_at=300)
    res = run(tmp_path, p, dates[300])
    est = res["estimation"].set_index("model").loc["market_model"]
    assert abs(est["beta"] - 1.5) < 0.05                  # ТЗ 5.1: β в пределах 1,5 ± 0,05
    assert abs(est["alpha"] - 0.001) < 0.0005
    assert est["n_obs"] == 240
    ar = res["abnormal_returns"]
    ar0 = ar[(ar["model"] == "market_model") & (ar["rel_day"] == 0)]["ar"].item()
    assert abs(ar0 - 0.05) < 0.01                          # скачок +5% в день 0 → AR₀ ≈ 5%
    for name in ("events", "estimation", "abnormal_returns", "car"):
        check_contract(res[name], name)


def test_post_market_shifts_reaction_into_day0(tmp_path):
    """Скачок в день после отчёта post-market попадает в AR₀, а не в AR₊₁."""
    dates, p = synthetic(jump_at=300)
    res = run(tmp_path, p, dates[299], "post-market")
    assert res["events"].loc[0, "day0"] == dates[300]
    ar = res["abnormal_returns"].query("model == 'market_model'").set_index("rel_day")["ar"]
    assert abs(ar[0] - 0.05) < 0.01 and abs(ar[1]) < 0.01


def test_car_is_sum_of_ar(tmp_path):
    dates, p = synthetic(jump_at=300)
    res = run(tmp_path, p, dates[300])
    ar = res["abnormal_returns"].query("model == 'market_model'").set_index("rel_day")["ar"]
    car = res["car"].query("model == 'market_model'").set_index("window")
    assert car.loc["event_main", "car"] == pytest.approx(ar[0] + ar[1], abs=1e-15)
    assert car.loc["drift", "car"] == pytest.approx(ar.loc[2:20].sum(), abs=1e-14)
    assert car.loc["pre_event", "car"] == pytest.approx(ar.loc[-5:-2].sum(), abs=1e-14)
    assert car.loc["main", "car"] == car.loc["event_main", "car"]


def test_market_adjusted_ar(tmp_path):
    dates, p = synthetic(jump_at=300)
    res = run(tmp_path, p, dates[300])
    ar = res["abnormal_returns"].query("model == 'market_adjusted'")
    assert np.allclose(ar["ar"], ar["ret"] - ar["mkt_ret"], atol=1e-15)


def test_returns_not_stitched_over_missing_day():
    dates = pd.bdate_range("2024-01-01", periods=5)
    p = prices_from_returns(dates, {"SPY": [0.01] * 4, "AAA": [0.02] * 4})
    p = p[~((p["ticker"] == "AAA") & (p["date"] == dates[2]))]
    R = returns_matrix(p, ["AAA", "SPY"], pd.DatetimeIndex(dates))
    assert R["AAA"].isna().tolist() == [True, False, True, True, False]


def test_ols_matches_numpy_polyfit():
    rng = np.random.default_rng(3)
    m = rng.normal(0, 0.01, 200)
    r = 0.0005 + 0.8 * m + rng.normal(0, 0.005, 200)
    est = fit_market_model(r, m)
    beta, alpha = np.polyfit(m, r, 1)
    assert est["beta"] == pytest.approx(beta, rel=1e-12)
    assert est["alpha"] == pytest.approx(alpha, rel=1e-9)
    resid = r - alpha - beta * m
    assert est["sigma"] == pytest.approx(np.sqrt((resid ** 2).sum() / 198), rel=1e-12)


# ---- исключения и тесты, которые должны упасть на испорченных входах


def test_short_estimation_excluded(tmp_path):
    dates, p = synthetic(n=150)
    res = run(tmp_path, p, dates[110])          # до дня 0 только 110 дней: < 120 наблюдений
    assert res["events"].loc[0, "exclusion_reason"] == "short_estimation"
    assert res["car"].empty


def test_missing_price_in_required_window_excluded(tmp_path):
    dates, p = synthetic()
    p = p[~((p["ticker"] == "AAA") & (p["date"] == dates[310]))]   # день +10
    res = run(tmp_path, p, dates[300])
    assert res["events"].loc[0, "exclusion_reason"] == "missing_prices"


def test_missing_price_before_required_window_gives_nan_car(tmp_path):
    """Пропуск в дне −4 (вне [−1; +20]): событие остаётся, но CAR[−5; −2] — пропуск, а не сумма части дней."""
    dates, p = synthetic()
    p = p[~((p["ticker"] == "AAA") & (p["date"] == dates[296]))]   # день −4 → нет R в −4 и −3
    res = run(tmp_path, p, dates[300])
    car = res["car"].query("model == 'market_model'").set_index("window")
    assert res["events"].loc[0, "status"] == "ok"
    assert np.isnan(car.loc["pre_event", "car"]) and car.loc["pre_event", "n_days"] == 2
    assert not np.isnan(car.loc["event_main", "car"])


def test_missing_stock_price_on_day1_excluded(tmp_path):
    dates, p = synthetic()
    p = p[~((p["ticker"] == "AAA") & (p["date"] == dates[301]))]   # день +1
    res = run(tmp_path, p, dates[300])
    assert res["events"].loc[0, "exclusion_reason"] == "missing_prices"


def test_missing_benchmark_day_raises(tmp_path):
    """Нет цены SPY в день, когда акция торговалась: иначе доходности молча склеились бы за 2 дня."""
    dates, p = synthetic()
    p = p[~((p["ticker"] == "SPY") & (p["date"] == dates[301]))]
    cfg = cfg_with(tmp_path)
    e = earnings_rows([{"ticker": "AAA", "report_date": dates[300], "report_time": "pre-market"}])
    ev = build_events(e, filings_rows([]), p, cfg)
    with pytest.raises(MetricsError, match="дыра в календаре"):
        event_study(ev, p, cfg)


def test_lagged_market_destroys_beta(tmp_path):
    """Сдвиг рынка на день (ошибка выравнивания дат) должен заметно испортить β."""
    dates, p = synthetic()
    spy = p[p["ticker"] == "SPY"].copy()
    spy["adj_close"] = spy["adj_close"].shift(1).bfill()
    p2 = pd.concat([p[p["ticker"] != "SPY"], spy])
    est = run(tmp_path, p2, dates[300])["estimation"].set_index("model").loc["market_model"]
    assert abs(est["beta"] - 1.5) > 1.0


def test_duplicate_prices_raise(tmp_path):
    dates, p = synthetic()
    p = pd.concat([p, p[p["ticker"] == "AAA"].head(1)])
    cfg = cfg_with(tmp_path)
    e = earnings_rows([{"ticker": "AAA", "report_date": dates[300], "report_time": "pre-market"}])
    ev = build_events(e, filings_rows([]), p, cfg)
    with pytest.raises(MetricsError, match="повторяются"):
        event_study(ev, p, cfg)


def test_nonpositive_price_raises(tmp_path):
    dates, p = synthetic()
    p.loc[p.index[(p["ticker"] == "AAA")][5], "adj_close"] = 0.0
    cfg = cfg_with(tmp_path)
    e = earnings_rows([{"ticker": "AAA", "report_date": dates[300], "report_time": "pre-market"}])
    ev = build_events(e, filings_rows([]), p, cfg)
    with pytest.raises(MetricsError, match="Неположительная"):
        event_study(ev, p, cfg)


def test_constant_market_raises():
    with pytest.raises(MetricsError, match="постоянна"):
        fit_market_model(np.array([0.01, 0.02, 0.03, 0.0]), np.zeros(4))
