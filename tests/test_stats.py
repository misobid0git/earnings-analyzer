"""Тесты значимости на примерах с известным ответом (stats.py, ТЗ 2.5)."""

import numpy as np
import pandas as pd
import pytest

from src.schemas import check_contract, conform
from src.stats import car_tests, sign_test, t_test, wilcoxon_test


def test_t_test_known_answer():
    # x = 1..5: среднее 3, sd = sqrt(2,5), t = 3 / (sqrt(2,5)/sqrt(5)) = 3·sqrt(2) = 4,2426; df = 4
    t, p = t_test([1, 2, 3, 4, 5])
    assert t == pytest.approx(3 * np.sqrt(2), rel=1e-12)
    assert p == pytest.approx(0.01324, abs=1e-5)     # таблица t-распределения, df = 4


def test_sign_test_known_answer():
    # 8 «плюсов» из 10: p = 2·(C(10,8) + C(10,9) + C(10,10)) / 2¹⁰ = 2·56/1024 = 0,109375
    share, p = sign_test([1] * 8 + [-1] * 2 + [0, np.nan])   # ноль и пропуск не считаются
    assert share == 0.8
    assert p == pytest.approx(0.109375, abs=1e-12)


def test_wilcoxon_known_answer():
    # ранги |x|: 1..6; W− = 6. Подмножеств {1..6} с суммой ≤ 6 — 14 из 64, p = 2·14/64 = 0,4375
    assert wilcoxon_test([1, 2, 3, 4, 5, -6]) == pytest.approx(0.4375, abs=1e-12)


def test_degenerate_inputs_give_nan():
    assert np.isnan(t_test([0.01])[0])
    assert np.isnan(t_test([0.01, 0.01])[0])       # sd = 0
    assert np.isnan(sign_test([0, 0])[1])
    assert np.isnan(wilcoxon_test([0, 0, 0]))


def _car(values, scar, model="market_model", window="event_main"):
    n = len(values)
    return conform(pd.DataFrame({"event_id": [f"E{k}" for k in range(n)], "ticker": "AAA", "model": model,
                                 "window": window, "start": 0, "end": 1, "car": values, "car_sd": 1.0,
                                 "scar": scar, "n_days": 2}), "car")


def test_car_tests_table():
    car = _car([0.01, 0.02, 0.03, 0.04, 0.05, np.nan], [1, 2, 3, 4, 5, np.nan])
    t = car_tests(car)
    check_contract(t, "car_tests")
    r = t.iloc[0]
    assert r["n"] == 5                                # пропуск не входит в расчёт
    assert r["mean"] == pytest.approx(0.03) and r["median"] == pytest.approx(0.03)
    assert r["t_stat"] == pytest.approx(3 * np.sqrt(2), rel=1e-12)
    assert r["bmp_t"] == pytest.approx(3 * np.sqrt(2), rel=1e-12)   # BMP = t-тест по SCAR
    assert r["share_pos"] == 1.0


def test_car_tests_uses_only_ok_events():
    car = _car([0.01, 0.02, 0.03, 10.0], [1, 2, 3, 100])
    events = pd.DataFrame({"event_id": ["E0", "E1", "E2", "E3"], "status": ["ok", "ok", "ok", "excluded"]})
    r = car_tests(car, events).iloc[0]
    assert r["n"] == 3 and r["mean"] == pytest.approx(0.02)


def test_outlier_moves_t_but_not_sign_test():
    """Зачем нужны непараметрические тесты: один выброс меняет среднее, но не долю знаков."""
    base = [0.01, -0.01] * 10
    _, p_sign = sign_test(base)
    _, p_sign_out = sign_test(base[:-1] + [-0.5])
    assert p_sign == p_sign_out
    assert t_test(base[:-1] + [-0.5])[0] < -0.9
