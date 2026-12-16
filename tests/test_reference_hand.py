"""Ручной эталон: пример, посчитанный на бумаге (docs/reference_example.md).

Оценочное окно — 5 дней, доходности подобраны так, чтобы МНК давал ровные числа:
R_m = (0,01; −0,01; 0,02; −0,02; 0), остатки e = (0,001; 0,001; −0,001; −0,001; 0)
(Σe = 0 и Σe·R_m = 0), поэтому α = 0,001 и β = 1,5 точно. Все ожидаемые числа
ниже выведены вручную в docs/reference_example.md; программа должна их воспроизвести.
"""

import numpy as np
import pandas as pd
import pytest

from src.events import build_events
from src.metrics import event_study
from src.stats import car_tests
from tests.helpers_es import cfg_with, earnings_rows, filings_rows, prices_from_returns

WINDOWS = {"estimation": [-7, -3], "min_estimation_obs": 5, "event_main": [0, 1], "event_wide": [-1, 1],
           "pre_event": [-2, -2], "drift": [2, 2], "required_prices": [-1, 2]}

#               rel: -7     -6     -5     -4     -3     -2      -1     0      1      2
RM = np.array([0.010, -0.010, 0.020, -0.020, 0.000, 0.005, 0.000, 0.010, -0.010, 0.020])
RI = np.array([0.017, -0.013, 0.030, -0.030, 0.001, 0.0085, 0.003, 0.066, -0.024, 0.027])
DATES = pd.bdate_range("2024-01-01", periods=11)   # DATES[0] — база цен (день −8), DATES[8] — день 0

SIGMA2 = 4e-6 / 3          # SSE / (T − 2) = 4·10⁻⁶ / 3


@pytest.fixture(params=[("pre-market", 8), ("post-market", 7)], ids=["pre-market", "post-market"])
def result(request, tmp_path):
    """Одно и то же событие: отчёт до открытия в день 0 или после закрытия накануне."""
    rt, k = request.param
    cfg = cfg_with(tmp_path, windows=WINDOWS)
    p = prices_from_returns(DATES, {"SPY": RM, "AAA": RI}, base={"SPY": 400.0, "AAA": 50.0})
    e = earnings_rows([{"ticker": "AAA", "report_date": DATES[k], "report_time": rt}])
    ev = build_events(e, filings_rows([]), p, cfg)
    assert ev.loc[0, "day0"] == DATES[8]
    return event_study(ev, p, cfg)


def test_market_model_parameters(result):
    est = result["estimation"].set_index("model").loc["market_model"]
    assert est["alpha"] == pytest.approx(0.001, abs=1e-12)
    assert est["beta"] == pytest.approx(1.5, abs=1e-10)
    assert est["sigma"] == pytest.approx(np.sqrt(SIGMA2), abs=1e-12)        # 0,0011547
    assert est["n_obs"] == 5
    assert est["r2"] == pytest.approx(1 - 4e-6 / 2.254e-3, abs=1e-10)       # 0,998225
    assert est["mkt_mean"] == pytest.approx(0.0, abs=1e-15)
    assert est["mkt_ss"] == pytest.approx(0.001, abs=1e-14)


def test_abnormal_returns(result):
    ar = result["abnormal_returns"].query("model == 'market_model'").set_index("rel_day")["ar"]
    expected = {-2: 0.0, -1: 0.002, 0: 0.05, 1: -0.01, 2: -0.004}
    for d, v in expected.items():
        assert ar[d] == pytest.approx(v, abs=1e-12), d


def test_car_and_standardization(result):
    car = result["car"].query("model == 'market_model'").set_index("window")
    assert car.loc["event_main", "car"] == pytest.approx(0.04, abs=1e-12)
    assert car.loc["event_wide", "car"] == pytest.approx(0.042, abs=1e-12)
    assert car.loc["pre_event", "car"] == pytest.approx(0.0, abs=1e-12)
    assert car.loc["drift", "car"] == pytest.approx(-0.004, abs=1e-12)
    # Var(CAR) = σ²·[L + L²/T + (ΣR_m − L·R̄_m)² / SS_m]
    assert car.loc["event_main", "car_sd"] == pytest.approx(np.sqrt(SIGMA2 * 2.8), abs=1e-12)   # L=2: 2 + 0,8 + 0
    assert car.loc["event_wide", "car_sd"] == pytest.approx(np.sqrt(SIGMA2 * 4.8), abs=1e-12)   # L=3: 3 + 1,8 + 0
    assert car.loc["drift", "car_sd"] == pytest.approx(np.sqrt(SIGMA2 * 1.6), abs=1e-12)        # L=1: 1 + 0,2 + 0,4
    assert car.loc["event_main", "scar"] == pytest.approx(0.04 / np.sqrt(SIGMA2 * 2.8), rel=1e-9)  # 20,70


def test_market_adjusted(result):
    est = result["estimation"].set_index("model").loc["market_adjusted"]
    assert est["sigma"] == pytest.approx(np.sqrt(254e-6 / 4), abs=1e-12)    # 0,0079687
    car = result["car"].query("model == 'market_adjusted'").set_index("window")
    assert car.loc["event_main", "car"] == pytest.approx(0.056 - 0.014, abs=1e-12)
    assert car.loc["event_main", "car_sd"] == pytest.approx(np.sqrt(254e-6 / 4 * 2), abs=1e-12)


def test_distorted_day0_breaks_reference(tmp_path):
    """Тест, который должен «упасть»: если день 0 сдвинут (отчёт post-market принят за pre-market),
    CAR[0; +1] заметно отличается от эталона — значит, эталон действительно проверяет день 0."""
    cfg = cfg_with(tmp_path, windows={**WINDOWS, "min_estimation_obs": 4})   # чтобы событие не исключилось
    p = prices_from_returns(DATES, {"SPY": RM, "AAA": RI})
    e = earnings_rows([{"ticker": "AAA", "report_date": DATES[7], "report_time": "pre-market"}])
    res = event_study(build_events(e, filings_rows([]), p, cfg), p, cfg)
    car = res["car"].query("model == 'market_model' and window == 'event_main'")["car"].item()
    assert abs(car - 0.04) > 0.01


def test_tests_table_on_one_event(result):
    t = car_tests(result["car"], result["events"]).set_index(["model", "window"])
    assert t.loc[("market_model", "event_main"), "n"] == 1
    assert t.loc[("market_model", "event_main"), "mean"] == pytest.approx(0.04, abs=1e-12)
    assert np.isnan(t.loc[("market_model", "event_main"), "t_stat"])   # при N = 1 t не определён
