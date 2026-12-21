"""Замечания преподавателя (декабрь 2026): бутстрап, широкие окна, точность консенсуса.

Тесты с известным ответом на синтетике; числа на снимке — в test_headline.py.
"""

import copy

import numpy as np
import pandas as pd
import pytest

from src.config import ConfigError, event_windows, parse_config
from src.events import build_events
from src.metrics import event_study
from src.robustness import _boot_index, bootstrap
from src.schemas import check_contract
from src.stats import consensus_accuracy
from tests.conftest import SMALL_CONFIG


def _table(n_firms=6, per_firm=20, seed=0, slope=2.0, noise=0.01):
    """Синтетическая таблица анализа: CAR = slope·сюрприз + шум, все регрессоры есть."""
    rng = np.random.default_rng(seed)
    n = n_firms * per_firm
    s = rng.normal(0, 0.005, n)
    return pd.DataFrame({
        "event_id": [f"E{i}" for i in range(n)],
        "ticker": np.repeat([f"T{k}" for k in range(n_firms)], per_firm),
        "car": slope * s + rng.normal(0, noise, n), "surprise": s,
        "rev_growth": rng.normal(0.05, 0.1, n), "ni_growth": rng.normal(0.05, 0.2, n),
        "margin_change": rng.normal(0, 0.01, n),
        "quarter": np.tile(["2023Q1", "2023Q2", "2023Q3", "2023Q4"], n // 4),
    })


# --------------------------------------------------------------------------- бутстрап


def test_boot_index_event_and_firm():
    groups = np.array(["A", "A", "A", "B", "C", "C"])
    rng = np.random.default_rng(0)
    i = _boot_index(groups, "event", rng)
    assert len(i) == 6 and i.min() >= 0 and i.max() < 6
    for _ in range(20):   # firm: компания целиком — каждая выбранная компания со всеми строками
        j = _boot_index(groups, "firm", rng)
        picked = groups[j]
        for f in np.unique(picked):
            assert (picked == f).sum() % (groups == f).sum() == 0
    with pytest.raises(ValueError):
        _boot_index(groups, "week", rng)


def test_bootstrap_constant_car_gives_degenerate_interval(small_cfg):
    """Если CAR у всех событий одинаков, любой бутстрап даёт ровно его: ДИ = [c; c], ошибка 0."""
    t = _table()
    t["car"] = 0.01
    b = bootstrap(t, small_cfg)["summary"].set_index(["statistic", "scheme"])
    for scheme in ("event", "firm"):
        r = b.loc[("mean_car", scheme)]
        assert r["ci_low"] == pytest.approx(0.01) and r["ci_high"] == pytest.approx(0.01)
        assert r["boot_se"] == pytest.approx(0, abs=1e-15) and r["significant"]


def test_bootstrap_finds_real_effect_and_misses_absent_one(small_cfg):
    b = bootstrap(_table(slope=3.0), small_cfg)["summary"]
    check_contract(b, "bootstrap")
    assert len(b) == 6 and (b["n_boot"] == small_cfg.robustness["bootstrap_draws"]).all()
    s = b.set_index(["statistic", "scheme"])
    for scheme in ("event", "firm"):
        assert s.loc[("b1_full", scheme), "significant"] and s.loc[("high_minus_low", scheme), "significant"]
        assert s.loc[("b1_full", scheme), "ci_low"] < 3.0 < s.loc[("b1_full", scheme), "ci_high"]
        assert s.loc[("b1_full", scheme), "ci_low"] <= s.loc[("b1_full", scheme), "real"] <= s.loc[("b1_full", scheme), "ci_high"]
    # без эффекта (фиксированные seed синтетики и бутстрапа) ДИ накрывает 0
    s0 = bootstrap(_table(slope=0.0, seed=0), small_cfg)["summary"].set_index(["statistic", "scheme"])
    assert s0.loc[("b1_full", "event"), "ci_low"] < 0 < s0.loc[("b1_full", "event"), "ci_high"]


def test_bootstrap_reproducible_and_needs_config(small_cfg):
    t = _table()
    a = bootstrap(t, small_cfg)["summary"]
    b = bootstrap(t, small_cfg)["summary"]
    pd.testing.assert_frame_equal(a, b)
    raw = copy.deepcopy(SMALL_CONFIG)
    del raw["robustness"]["bootstrap_draws"]
    with pytest.raises(ConfigError):
        bootstrap(t, parse_config(raw))


def test_bootstrap_firm_interval_wider_when_firms_differ(small_cfg):
    """Если CAR сильно различается между компаниями, кластерный бутстрап даёт ДИ среднего шире."""
    t = _table(n_firms=10, per_firm=20)
    t["car"] = np.repeat(np.linspace(-0.05, 0.05, 10), 20) + np.random.default_rng(1).normal(0, 0.001, 200)
    s = bootstrap(t, small_cfg)["summary"].set_index(["statistic", "scheme"])
    assert s.loc[("mean_car", "firm"), "boot_se"] > 3 * s.loc[("mean_car", "event"), "boot_se"]


# --------------------------------------------------------------------------- широкие окна


def _wide_cfg():
    raw = copy.deepcopy(SMALL_CONFIG)
    raw["windows"].update({"run_up": [-10, -1], "long": [-10, 20]})
    return parse_config(raw)


def test_optional_windows_are_validated():
    assert event_windows(SMALL_CONFIG["windows"]) == ("event_main", "event_wide", "pre_event", "drift")
    assert event_windows(_wide_cfg().windows)[-2:] == ("run_up", "long")
    raw = copy.deepcopy(SMALL_CONFIG)
    raw["windows"]["run_up"] = [-11, -1]   # пересекается с оценочным окном [−250; −11]
    with pytest.raises(ConfigError):
        parse_config(raw)


def test_wide_windows_are_sums_of_ar(clean_tables):
    cfg = _wide_cfg()
    ev = build_events(clean_tables["earnings"], clean_tables["filings_8k"], clean_tables["prices"], cfg)
    res = event_study(ev, clean_tables["prices"], cfg, models=("market_model",))
    car = res["car"].set_index(["event_id", "window"])["car"]
    ar = res["abnormal_returns"].set_index(["event_id", "rel_day"])["ar"]
    eid = res["events"].loc[res["events"]["status"] == "ok", "event_id"].iloc[0]
    a = ar.loc[eid]
    assert car[(eid, "run_up")] == pytest.approx(a.loc[-10:-1].sum(), abs=1e-14)
    assert car[(eid, "long")] == pytest.approx(a.loc[-10:20].sum(), abs=1e-14)
    # старые окна от широких не зависят
    assert car[(eid, "pre_event")] == pytest.approx(a.loc[-5:-2].sum(), abs=1e-14)


# --------------------------------------------------------------------------- точность консенсуса


def test_consensus_accuracy_known_answer():
    t = pd.DataFrame({
        "ticker": ["A", "A", "A", "B", "B", "C"],
        "surprise_source": ["consensus"] * 5 + ["sue"],
        "surp": [0.001, 0.003, -0.001, 0.0, 0.002, 0.05],
        "eps_surprise_pct": [5.0, 10.0, -2.0, 0.0, 4.0, 99.0],
        "beat_miss": ["beat", "beat", "miss", "meet", "beat", "beat"],
    })
    ca = consensus_accuracy(t, {"A": "Tech", "B": "Energy"})
    check_contract(ca, "consensus_accuracy")
    r = ca.set_index(["level", "key"])
    assert r.loc[("all", "all"), "n"] == 5                     # SUE-событие C не входит
    assert r.loc[("all", "all"), "share_beat"] == pytest.approx(0.6)
    assert r.loc[("ticker", "A"), "mean_surp"] == pytest.approx(0.001)
    assert r.loc[("ticker", "A"), "mean_abs_surp"] == pytest.approx(0.005 / 3)
    assert r.loc[("ticker", "A"), "median_surprise_pct"] == pytest.approx(5.0)
    assert r.loc[("sector", "Energy"), "share_miss"] == 0 and r.loc[("sector", "Tech"), "share_miss"] == pytest.approx(1 / 3)
    assert set(r.loc["sector"].index) == {"Tech", "Energy"}


# --------------------------------------------------------------------------- сюрприз сверх обычного


def _excess_table(n_firms=20, per_firm=20, seed=0, b_typ=0.0, b_exc=3.0, noise=0.002, car_noise=0.0005):
    """Синтетика: у каждой компании свой обычный запас μ_f; CAR = b_typ·μ_f + b_exc·(SURP − μ_f) + шум."""
    rng = np.random.default_rng(seed)
    rows = []
    for f in range(n_firms):
        mu = 0.0002 * (f + 1)
        for q in range(per_firm):
            s = mu + rng.normal(0, noise)
            rows.append({"event_id": f"F{f}_{q}", "ticker": f"F{f}",
                         "report_date": pd.Timestamp("2021-01-15") + pd.Timedelta(days=91 * q + f),
                         "surprise_source": "consensus", "surp": s,
                         "car": b_typ * mu + b_exc * (s - mu) + rng.normal(0, car_noise)})
    t = pd.DataFrame(rows)
    t["cluster"] = t["report_date"].dt.to_period("W-SUN").astype(str)
    t["quarter"] = t["report_date"].dt.to_period("Q").astype(str)
    return t


def test_typical_uses_only_past_reports(small_cfg):
    from src.excess import add_excess_surprise

    t = pd.DataFrame({"ticker": ["A"] * 6, "report_date": pd.date_range("2022-01-01", periods=6, freq="90D"),
                      "surprise_source": ["consensus", "consensus", "sue", "consensus", "consensus", "consensus"],
                      "surp": [1.0, 2.0, np.nan, 3.0, 4.0, 10.0]})
    raw = copy.deepcopy(SMALL_CONFIG)
    raw["surprise"]["excess"] = {"min_prior": 2, "max_prior": 3}
    x = add_excess_surprise(t, parse_config(raw)).sort_values("report_date")
    assert x["surp_typical"].isna().tolist()[:2] == [True, True]   # меньше 2 прошлых отчётов
    assert x["surp_typical"].iloc[2] == pytest.approx(1.5)
    assert np.isnan(x["surp_excess"].iloc[2])                     # SUE-событие: сюрприза от консенсуса нет
    assert x["surp_typical"].iloc[3] == pytest.approx(1.5)        # SUE-отчёт в историю не входит
    assert x["surp_typical"].iloc[5] == pytest.approx(3.0)        # последние 3: 2, 3, 4 (не 10 — это сам отчёт)
    assert x["surp_excess"].iloc[5] == pytest.approx(7.0)


def test_excess_analysis_detects_discounted_typical(small_cfg):
    """Рынок вычитает обычный запас (b_typ = 0): b при excess ≈ 3, при typical ≈ 0, разница значима."""
    from src.excess import excess_analysis

    x = excess_analysis(_excess_table(b_typ=0.0, b_exc=3.0), small_cfg)
    check_contract(x, "excess_surprise")
    g = x.set_index(["analysis", "spec", "term"])
    assert g.loc[("regression", "decomposition", "surp_excess"), "coef"] == pytest.approx(3.0, abs=0.5)
    assert abs(g.loc[("regression", "decomposition", "surp_typical"), "coef"]) < 1.5
    assert g.loc[("regression", "excess", "surp_excess"), "r2"] > g.loc[("regression", "surp", "surp"), "r2"]
    assert g.loc[("regression", "decomposition", "excess_minus_typical"), "ci_low"] > 0


def test_excess_analysis_same_reaction(small_cfg):
    """Рынок реагирует на весь SURP (b_typ = b_exc): коэффициенты разложения близки, ДИ разницы накрывает 0.

    Разброс сюрприза вокруг обычного запаса мал, чтобы запас оценивался по 4–8 кварталам точно: при шумной
    оценке коэффициент при typical занижается (ошибка измерения) — см. оговорку в отчёте."""
    from src.excess import excess_analysis

    g = excess_analysis(_excess_table(b_typ=3.0, b_exc=3.0, noise=0.0003), small_cfg).set_index(["analysis", "spec", "term"])
    r = g.loc[("regression", "decomposition", "excess_minus_typical")]
    assert r["ci_low"] < 0 < r["ci_high"]
