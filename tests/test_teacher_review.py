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
