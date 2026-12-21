"""Интеграция этапа 3 на снимке: контракты, полнота, проверки здравого смысла и сверки с отчётностью.

Числа результатов (b₁, средние CAR групп) здесь не фиксируются: регрессионные тесты
с зафиксированными числами — этап 4 (ТЗ 5.1). Здесь — свойства, которые не должны
зависеть от уточнений метода.
"""

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.main import run_analysis
from src.schemas import check_contract
from src.snapshot import load_snapshot


@pytest.fixture(scope="module")
def res():
    cfg = load_config()
    return run_analysis(load_snapshot(cfg.path("snapshot")), cfg)


def test_contracts(res):
    for name in ("features", "group_tests", "car_paths", "regression"):
        check_contract(res[name], name)
    check_contract(res["surprise_checks"], "data_quality_report")


def test_every_event_has_features_row(res):
    f, ev = res["features"], res["events"]
    assert f["event_id"].is_unique and set(f["event_id"]) == set(ev["event_id"])
    assert (f["price_m2"] > 0).all()
    # пропуск сюрприза только там, где нет и годного консенсуса, и EPS год назад
    none = f[f["surprise_source"] == "none"]
    assert (none["consensus_excluded"] != "").all() and none["eps_prev_year"].isna().all()


@pytest.mark.parametrize("eid, rev, ni", [
    # Сверка с пресс-релизами (млрд $): AAPL Q4 FY2025 — выручка 102,466, прибыль 27,466 (Q4 = год − 3 квартала);
    # NVDA Q2 FY2025 — выручка 30,040, прибыль 16,599.
    ("AAPL_2025-10-30", 102.466e9, 27.466e9),
    ("NVDA_2024-08-28", 30.040e9, 16.599e9),
])
def test_xbrl_quarters_match_press_releases(res, eid, rev, ni):
    r = res["features"].set_index("event_id").loc[eid]
    assert r["rev"] == pytest.approx(rev, rel=1e-4)
    assert r["ni"] == pytest.approx(ni, rel=1e-4)


def test_wmt_presplit_consensus_excluded(res):
    """WMT до сплита 3:1: консенсус Alpha Vantage не используется (config.yaml), сюрприз — SUE или пропуск."""
    f = res["features"]
    w = f[(f["ticker"] == "WMT") & (f["report_date"] <= pd.Timestamp("2024-02-29"))]
    assert len(w) == 13 and w["surp"].isna().all() and (w["surprise_source"] != "consensus").all()
    after = f[(f["ticker"] == "WMT") & (f["report_date"] > pd.Timestamp("2024-02-29"))]
    assert (after["surprise_source"] == "consensus").all()


def test_large_surprises_are_listed_for_manual_check(res):
    chk = res["surprise_checks"]
    assert "WMT_2023-11-16" in set(chk["key"])
    assert (chk.loc[chk["ticker"] == "WMT", "severity"] == "info").all()   # уже разобраны и исключены


def test_groups_partition_events(res):
    g = res["groups"]
    terc = g[g["grouping"] == "surprise_tercile"]
    sizes = terc["group"].value_counts()
    assert set(sizes.index) == {"low", "mid", "high"} and sizes.max() - sizes.min() <= 1
    n_surprise = res["table"]["surprise"].notna().sum()
    assert len(terc) == n_surprise and terc["event_id"].is_unique


def test_regression_uses_one_sample_and_clusters(res):
    reg = res["regression"]
    assert reg["n"].nunique() == 1 and reg["n_clusters"].nunique() == 1
    assert 100 < reg["n_clusters"].iloc[0] < reg["n"].iloc[0]     # недель меньше, чем событий
    assert set(reg["spec"]) == {"fe_only", "surp", "growth", "full"}
    assert np.isfinite(reg["se"]).all() and (reg["se"] > 0).all()


def test_car_paths_cover_configured_days(res):
    p = res["car_paths"]
    assert p["rel_day"].min() == -10 and p["rel_day"].max() == 20
    # первая точка кривой = средний AR дня −10 (накопление начинается с него)
    ar = res["abnormal_returns"]
    first = p[(p["grouping"] == "surprise_tercile") & (p["rel_day"] == -10) & (p["model"] == "market_model")]
    ids = res["groups"].query("grouping == 'surprise_tercile' and group == 'high'")["event_id"]
    a = ar[(ar["model"] == "market_model") & (ar["rel_day"] == -10) & ar["event_id"].isin(ids)]["ar"].mean()
    assert first.set_index("group").loc["high", "mean_car"] == pytest.approx(a)


def test_paradox_events_satisfy_definition(res):
    cfg = load_config()
    p = res["paradox"]
    assert len(p) > 0
    assert (p["ni_growth"] > cfg.analysis["paradox_min_ni_growth"]).all()
    assert (p["car"] < cfg.analysis["paradox_max_car"]).all()
    assert "NVDA_2024-08-28" in set(p["event_id"])               # эталонное событие этапа 2
