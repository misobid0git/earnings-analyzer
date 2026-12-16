"""Этап 3: группы, разница групп, кривые CAR, винзоризация и регрессия с кластеризацией (ТЗ 2.5–2.6)."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats as st

from src.schemas import check_contract
from src.stats import (
    car_paths,
    group_tests,
    ols_cluster,
    regression_sample,
    run_regressions,
    surprise_groups,
    welch_test,
    winsorize,
)

# --------------------------------------------------------------------------- регрессия: ручные эталоны


def test_ols_cluster_constant_only_by_hand():
    """Ручной расчёт. y = [1, 2, 3, 6], кластеры [a, a, b, b], X = константа.

    b = среднее = 3; остатки u = [−2, −1, 0, 3]; суммы по кластерам: a = −3, b = 3;
    «мясо» = 9 + 9 = 18; (X'X)⁻¹ = 1/4; c = G/(G−1)·(N−1)/(N−K) = 2·3/3 = 2;
    V = 2 · 18 / 16 = 2,25 → se = 1,5; t = 3 / 1,5 = 2; p = 2·P(t₁ > 2) (G − 1 = 1 ст. свободы).
    """
    r = ols_cluster([1, 2, 3, 6], np.ones((4, 1)), ["a", "a", "b", "b"])
    assert r["coef"][0] == pytest.approx(3.0)
    assert r["se"][0] == pytest.approx(1.5)
    assert r["t"][0] == pytest.approx(2.0)
    assert r["p"][0] == pytest.approx(2 * st.t.sf(2.0, df=1))
    assert r["p"][0] == pytest.approx(0.2951672353, abs=1e-9)
    assert r["n"] == 4 and r["n_clusters"] == 2


def test_ols_cluster_slope_by_hand_and_statsmodels():
    """x = 0..5, y = [0, 1, 3, 2, 5, 4], кластеры по парам.

    Руками: x̄ = ȳ = 2,5; Sxy = 15,5; Sxx = Syy = 17,5 → b = 15,5/17,5 = 0,885714;
    a = 2,5 − 2,5·b = 0,285714; R² = Sxy² / (Sxx·Syy) = 0,784490.
    Ошибки сверены со statsmodels 0.15 (OLS, cov_type='cluster', use_t=True):
    se = [0,36433954, 0,10594962], p = [0,51505487, 0,0140091].
    """
    x = np.arange(6.0)
    X = np.column_stack([np.ones(6), x])
    r = ols_cluster([0, 1, 3, 2, 5, 4], X, [1, 1, 2, 2, 3, 3])
    assert r["coef"] == pytest.approx([0.2857142857, 0.8857142857])
    assert r["r2"] == pytest.approx(15.5 ** 2 / 17.5 ** 2)
    assert r["r2_adj"] == pytest.approx(1 - (1 - r["r2"]) * 5 / 4)
    assert r["se"] == pytest.approx([0.36433954, 0.10594962], abs=1e-8)
    assert r["p"] == pytest.approx([0.51505487, 0.0140091], abs=1e-7)


def test_ols_cluster_singletons_equal_hc1():
    """Каждое наблюдение — свой кластер: CR1 совпадает с HC1 = N/(N−K)·(X'X)⁻¹ Σ x x' u² (X'X)⁻¹."""
    rng = np.random.default_rng(1)
    n = 40
    X = np.column_stack([np.ones(n), rng.normal(size=n), rng.normal(size=n)])
    y = X @ [0.5, 1.0, -2.0] + rng.normal(size=n) * (1 + np.abs(X[:, 1]))
    r = ols_cluster(y, X, np.arange(n))
    b = np.linalg.solve(X.T @ X, X.T @ y)
    u = y - X @ b
    inv = np.linalg.inv(X.T @ X)
    hc1 = n / (n - 3) * inv @ (X.T * u ** 2) @ X @ inv
    assert r["se"] == pytest.approx(np.sqrt(np.diag(hc1)))


def test_ols_cluster_recovers_known_coefficients():
    rng = np.random.default_rng(7)
    n = 2000
    x = rng.normal(size=n)
    y = 0.01 + 3.0 * x + rng.normal(scale=0.5, size=n)
    r = ols_cluster(y, np.column_stack([np.ones(n), x]), np.arange(n) // 10)
    assert r["coef"][1] == pytest.approx(3.0, abs=0.05)
    assert r["p"][1] < 1e-10


def test_ols_cluster_rejects_degenerate_input():
    with pytest.raises(ValueError):
        ols_cluster([1.0, 2.0], np.ones((2, 2)), [1, 2])
    with pytest.raises(ValueError):
        ols_cluster([1.0, 2.0, 3.0], np.ones((3, 1)), [1, 1, 1])


def test_winsorize():
    x = np.array([np.nan, *range(1, 101)], dtype=float)
    w = winsorize(x, 0.01, 0.99)
    assert np.isnan(w[0])
    lo, hi = np.quantile(np.arange(1, 101), [0.01, 0.99])
    assert w[1] == pytest.approx(lo) and w[-1] == pytest.approx(hi)
    assert np.array_equal(w[2:-1], x[2:-1])                     # середина не тронута


def _reg_data(n=300, seed=3):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"event_id": [f"E{k}" for k in range(n)],
                      "surprise": rng.normal(0, 0.003, n), "rev_growth": rng.normal(0.05, 0.1, n),
                      "ni_growth": rng.normal(0.1, 0.3, n), "margin_change": rng.normal(0, 0.02, n),
                      "cluster": [f"W{k // 5}" for k in range(n)], "quarter": [f"Q{k % 4}" for k in range(n)]})
    d["car"] = 4.0 * d["surprise"] + rng.normal(0, 0.03, n)
    return d


def test_run_regressions_specs_share_one_sample():
    d = _reg_data()
    d.loc[0, "ni_growth"] = np.nan                               # событие без роста прибыли выпадает из ВСЕХ спецификаций
    reg = run_regressions(d, (0.01, 0.99), quarter_fe=True)
    check_contract(reg, "regression")
    assert set(reg["spec"]) == {"fe_only", "surp", "growth", "full"}
    assert reg["n"].nunique() == 1 and reg["n"].iloc[0] == len(d) - 1
    assert not reg["term"].str.startswith("fe_").any()          # FE квартала в таблицу не выводятся
    full = reg[(reg["spec"] == "full") & (reg["term"] == "surprise")].iloc[0]
    assert full["coef"] == pytest.approx(4.0, abs=1.0) and full["p_value"] < 0.001
    r2 = reg.groupby("spec")["r2"].first()
    assert r2["full"] >= r2["surp"] >= r2["fe_only"] and r2["full"] >= r2["growth"]


def test_regression_sample_winsorizes_outlier():
    d = _reg_data()
    d.loc[5, "surprise"] = 10.0                                  # ошибка данных размером 1000% цены
    s = regression_sample(d, (0.01, 0.99))
    assert s["surprise"].max() < 0.02


# --------------------------------------------------------------------------- группы


def test_surprise_groups_terciles():
    s = pd.Series([0.5, -1.0, 0.0, 2.0, np.nan, 1.0, -0.5])
    g = surprise_groups(s, 3)
    assert pd.isna(g[4])
    assert list(g[[1, 6]]) == ["low", "low"] and list(g[[2, 0]]) == ["mid", "mid"] and list(g[[5, 3]]) == ["high", "high"]


def test_welch_difference_by_hand():
    d, t, p = welch_test([1.0, 2.0, 3.0], [0.0, 0.0, 1.0, 1.0])
    assert d == pytest.approx(1.5)
    se = np.sqrt(1.0 / 3 + (1.0 / 3) / 4)                        # s²: 1 и 1/3
    assert t == pytest.approx(1.5 / se)
    assert p == pytest.approx(st.ttest_ind([1, 2, 3], [0, 0, 1, 1], equal_var=False).pvalue)


def _car(event_ids, cars, window="main", model="market_model"):
    return pd.DataFrame({"event_id": event_ids, "ticker": "X", "model": model, "window": window, "start": 0,
                         "end": 1, "car": cars, "car_sd": 0.01, "scar": np.asarray(cars) / 0.01, "n_days": 2})


def test_group_tests_means_and_difference():
    car = _car(["a", "b", "c", "d", "e", "f"], [-0.03, -0.01, 0.0, 0.01, 0.02, 0.04])
    groups = pd.DataFrame({"event_id": list("abcdef"), "grouping": "surprise_tercile",
                           "group": ["low", "low", "mid", "mid", "high", "high"]})
    gt = group_tests(car, groups)
    check_contract(gt, "group_tests")
    assert list(gt["group"]) == ["low", "mid", "high", "high_minus_low"]
    m = gt.set_index("group")["mean"]
    assert m["low"] == pytest.approx(-0.02) and m["high"] == pytest.approx(0.03)
    assert m["high_minus_low"] == pytest.approx(0.05)
    assert gt.set_index("group").loc["high_minus_low", "n"] == 4


def test_group_tests_skip_excluded_events():
    car = _car(["a", "b", "c"], [0.01, 0.02, 9.0])
    groups = pd.DataFrame({"event_id": list("abc"), "grouping": "beat_miss", "group": "beat"})
    events = pd.DataFrame({"event_id": list("abc"), "status": ["ok", "ok", "excluded"]})
    gt = group_tests(car, groups, events)
    assert gt.set_index("group").loc["beat", "n"] == 2


def test_car_paths_cumulate_from_first_day():
    rows = []
    for eid, grp_ar in (("a", 0.01), ("b", 0.03)):
        for d in range(-1, 3):
            rows.append({"event_id": eid, "ticker": "X", "model": "market_model", "rel_day": d,
                         "date": pd.Timestamp("2024-01-01"), "ret": 0, "mkt_ret": 0, "expected_ret": 0,
                         "ar": grp_ar if d >= 0 else 0.0})
    ar = pd.DataFrame(rows)
    groups = pd.DataFrame({"event_id": ["a", "b"], "grouping": "surprise_tercile", "group": "high"})
    p = car_paths(ar, groups, (-1, 2))
    check_contract(p, "car_paths")
    m = p.set_index("rel_day")["mean_car"]
    assert m[-1] == pytest.approx(0.0) and m[0] == pytest.approx(0.02) and m[2] == pytest.approx(0.06)
    assert p["n"].eq(2).all()


def test_car_paths_drop_events_with_gaps():
    """Событие с пропуском AR в окне кривой не входит в неё (иначе состав группы менялся бы по дням)."""
    rows = [{"event_id": e, "ticker": "X", "model": "m", "rel_day": d, "date": pd.Timestamp("2024-01-01"),
             "ret": 0, "mkt_ret": 0, "expected_ret": 0, "ar": (np.nan if (e == "b" and d == 1) else 0.01)}
            for e in ("a", "b") for d in range(0, 3)]
    p = car_paths(pd.DataFrame(rows), pd.DataFrame({"event_id": ["a", "b"], "grouping": "g", "group": "x"}), (0, 2))
    assert p["n"].eq(1).all()
