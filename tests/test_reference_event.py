"""Эталон на реальном событии: NVDA, отчёт 28.08.2024 после закрытия (ТЗ 5.1, «Ручной эталон»).

tests/fixtures/reference_event/NVDA_2024-08-28.xlsx построена скриптом
scripts/make_reference_xlsx.py: в ней только цены из снимка, а α, β, σ, AR и CAR
считаются формулами Excel (INTERCEPT, SLOPE, STEYX, SUM) и пересчитаны LibreOffice.
Код проекта в книге не участвует, поэтому совпадение — независимая проверка.
ТЗ требует совпадения до 4-го знака; проверяем строже — до 1e-10.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import openpyxl
import pytest

from src.config import load_config
from src.events import build_events
from src.metrics import event_study
from src.schemas import conform
from tests.helpers_es import earnings_rows, filings_rows


BOOK = Path(__file__).parent / "fixtures" / "reference_event" / "NVDA_2024-08-28.xlsx"
TOL = 1e-10


@pytest.fixture(scope="module")
def book():
    wb = openpyxl.load_workbook(BOOK, data_only=True)
    calc = {r[0]: r[1] for r in wb["calc"].iter_rows(min_row=2, values_only=True)}
    rows = list(wb["data"].iter_rows(min_row=2, values_only=True))
    data = pd.DataFrame(rows, columns=[c.value for c in wb["data"][1]])
    assert all(isinstance(v, (int, float)) for v in calc.values()), "в книге нет посчитанных значений"
    return calc, data


@pytest.fixture(scope="module")
def program(book):
    _, data = book
    cfg = load_config()
    prices = []
    for sym, col in (("NVDA", "NVDA_adj_close"), ("SPY", "SPY_adj_close")):
        prices.append(pd.DataFrame({"date": pd.to_datetime(data["date"]), "ticker": sym, "close": data[col],
                                    "adj_close": data[col], "volume": 1.0, "source": "yfinance"}))
    prices = conform(pd.concat(prices), "prices")
    e = earnings_rows([{"ticker": "NVDA", "report_date": "2024-08-28", "report_time": "post-market"}])
    ev = build_events(e, filings_rows([]), prices, cfg)
    return event_study(ev, prices, cfg)


def test_day0(program, book):
    _, data = book
    day0 = pd.Timestamp(data.loc[data["rel_day"] == 0, "date"].item())
    assert program["events"].loc[0, "day0"] == day0 == pd.Timestamp("2024-08-29")


def test_parameters_match_excel(program, book):
    calc, _ = book
    mm = program["estimation"].set_index("model").loc["market_model"]
    for k in ("alpha", "beta", "sigma", "r2", "mkt_mean", "mkt_ss"):
        assert mm[k] == pytest.approx(calc[k], abs=TOL), k
    assert mm["n_obs"] == calc["n_obs"] == 240
    ma = program["estimation"].set_index("model").loc["market_adjusted"]
    assert ma["sigma"] == pytest.approx(calc["sigma_market_adjusted"], abs=TOL)


def test_ar_and_car_match_excel(program, book):
    calc, data = book
    car = program["car"].set_index(["model", "window"])
    for model in ("market_model", "market_adjusted"):
        for w in ("event_main", "event_wide", "pre_event", "drift"):
            assert car.loc[(model, w), "car"] == pytest.approx(calc[f"CAR_{model}_{w}"], abs=TOL), (model, w)
    for w in ("event_main", "event_wide", "pre_event", "drift"):
        assert car.loc[("market_model", w), "car_sd"] == pytest.approx(calc[f"SD_market_model_{w}"], abs=TOL), w
    ar = program["abnormal_returns"].query("model == 'market_model'").set_index("rel_day")["ar"]
    xl = data.set_index("rel_day")["AR_market_model"].dropna()
    assert len(xl) == 26
    assert np.allclose(ar.loc[xl.index].to_numpy(), xl.to_numpy(), atol=TOL, rtol=0)


def test_reference_values_in_words(program):
    """Для защиты: NVDA превзошла консенсус, но CAR[0; +1] ≈ −7,7% (β ≈ 2,52)."""
    car = program["car"].set_index(["model", "window"]).loc[("market_model", "event_main"), "car"]
    assert car == pytest.approx(-0.0769, abs=5e-5)


def test_pre_market_mistake_would_not_match_excel(book, program):
    """Тест, который должен «упасть»: отчёт post-market, ошибочно принятый за pre-market,
    даёт день 0 = 28.08 и CAR, не совпадающий с эталоном."""
    calc, data = book
    cfg = load_config()
    prices = []
    for sym, col in (("NVDA", "NVDA_adj_close"), ("SPY", "SPY_adj_close")):
        prices.append(pd.DataFrame({"date": pd.to_datetime(data["date"]), "ticker": sym, "close": data[col],
                                    "adj_close": data[col], "volume": 1.0, "source": "yfinance"}))
    prices = conform(pd.concat(prices), "prices")
    e = earnings_rows([{"ticker": "NVDA", "report_date": "2024-08-28", "report_time": "pre-market"}])
    res = event_study(build_events(e, filings_rows([]), prices, cfg), prices, cfg)
    wrong = res["car"].set_index(["model", "window"]).loc[("market_model", "event_main"), "car"]
    # ошибка дня 0 сдвигает окно на день: CAR −7,43% вместо −7,69% — эталон это ловит
    assert abs(wrong - calc["CAR_market_model_event_main"]) > 1e-3


def test_book_prices_match_snapshot(book):
    """Книга построена из текущего снимка: доходности в книге = доходности снимка.
    Если снимок обновили и тест упал — перестройте книгу (см. scripts/make_reference_xlsx.py)."""
    from src.snapshot import load_snapshot

    _, data = book
    cfg = load_config()
    p = load_snapshot(cfg.path("snapshot"))["prices"]
    for sym, col in (("NVDA", "NVDA_adj_close"), ("SPY", "SPY_adj_close")):
        s = p[p["ticker"] == sym].set_index("date")["adj_close"]
        snap = s.reindex(pd.to_datetime(data["date"])).to_numpy()
        r_book = data[col].to_numpy()[1:] / data[col].to_numpy()[:-1] - 1
        r_snap = snap[1:] / snap[:-1] - 1
        assert np.allclose(r_book, r_snap, atol=1e-9, rtol=0), sym
