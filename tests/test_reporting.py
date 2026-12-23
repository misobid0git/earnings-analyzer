"""Этап 3: объяснение по правилам, карточка, «парадоксы», графики, CLI report/case (ТЗ 4.3, RQ5)."""

import numpy as np
import pandas as pd
import pytest

from src.main import main
from src.reporting import case_card, drift_md, explain, paradox_events, rq5_share
from tests.helpers_es import cfg_with
from tests.test_snapshot_and_cli import project  # noqa: F401 — фикстура проекта на синтетике


def row(**kw):
    base = {"ticker": "NVDA", "report_date": pd.Timestamp("2024-08-28"), "day0": pd.Timestamp("2024-08-29"),
            "report_time": "post-market", "main_start": 0, "main_end": 1, "period_end": pd.Timestamp("2024-07-28"),
            "ni_growth": 1.68, "ni_growth_flag": "ok", "rev_growth": 1.22, "surprise_source": "consensus",
            "eps_reported": 0.68, "eps_estimated": 0.63, "eps_surprise_pct": 7.94, "eps_prev_year": 0.27,
            "surp": 0.00039, "sue": 0.0032, "surprise": 0.00039, "price_m2": 128.3, "consensus_excluded": "",
            "margin": 0.553, "margin_prev": 0.458, "margin_change": 0.094, "rev": 30.04e9, "rev_prev": 13.51e9,
            "rev_tag": "Revenues", "ni": 16.6e9, "ni_prev": 6.19e9, "ni_tag": "NetIncomeLoss",
            "car": -0.0769, "car_main": -0.0769, "car_event_wide": -0.085, "car_pre_event": -0.012,
            "car_drift": -0.052, "ret_main": -0.050, "mkt_main": 0.010}
    base.update(kw)
    return base


def test_explain_paradox_not_explained_by_numbers():
    """NVDA 28.08.2024: прибыль +168%, EPS выше консенсуса, маржа выросла, а CAR −7,7%."""
    lines = explain(row())
    assert lines[0] == "прибыль +168% г/г, выручка +122% г/г, EPS выше консенсуса на 7.9%, маржа +9.4 п.п."
    assert lines[1] == "акция −5.0%, рынок +1.0%, аномальная часть (CAR) −7.7%"
    assert lines[2].startswith("Числа отчёта падение не объясняют")


def test_explain_negative_surprise_and_margin():
    """Пример из ТЗ 4.3: «прибыль +40% г/г, но EPS ниже консенсуса на 3%, маржа −2 п.п.»."""
    lines = explain(row(ni_growth=0.40, eps_reported=0.97, eps_estimated=1.0, eps_surprise_pct=-3.0,
                        surprise=-0.0003, margin_change=-0.02, car=-0.05))
    assert "прибыль +40% г/г" in lines[0] and "EPS ниже консенсуса на 3.0%" in lines[0] and "маржа −2.0 п.п." in lines[0]
    assert lines[-1] == "Падение согласуется с данными: сюрприз по EPS того же знака; маржа изменилась в ту же сторону."


def test_explain_positive_reaction_and_missing_data():
    lines = explain(row(car=0.04, ni_growth=np.nan, ni_growth_flag="small_base", margin_change=np.nan))
    assert "рост прибыли не определён" in lines[0]
    assert lines[-1] == "Рост согласуется с данными: сюрприз по EPS того же знака."


def test_explain_sue_fallback():
    lines = explain(row(surprise_source="sue", surp=np.nan, sue=-0.01, surprise=-0.01))
    assert "консенсуса нет, SUE −1.00% цены" in lines[0]


def test_case_card_contents():
    ar = pd.DataFrame({"rel_day": [0, 1], "date": pd.to_datetime(["2024-08-29", "2024-08-30"]),
                       "ret": [-0.0638, 0.0151], "mkt_ret": [0.0001, 0.0095], "expected_ret": [0.0022, 0.026],
                       "ar": [-0.066, -0.0109]})
    md = case_card(row(), ar, note="тестовая пометка")
    assert md.startswith("# NVDA: отчёт 2024-08-28 (post-market)")
    for s in ("30.04 млрд $", "+168.0%", "+9.4 п.п.", "| Консенсус EPS | 0.63 |", "main [0; +1] | −7.69%",
              "| +0 | 2024-08-29 |", "Пометка: тестовая пометка"):
        assert s in md


def test_paradox_selection_and_rq5(tmp_path):
    cfg = cfg_with(tmp_path)
    cfg.analysis.update({"paradox_min_ni_growth": 0.20, "paradox_max_car": -0.03})
    t = pd.DataFrame({"event_id": list("abcde"),
                      "ni_growth": [0.5, 0.5, 0.1, 0.5, np.nan],
                      "car": [-0.10, -0.04, -0.10, 0.02, -0.2],
                      "surprise": [-0.001, 0.002, 0.0, 0.0, 0.0],
                      "margin_change": [0.01, -0.01, 0.0, 0.0, 0.0]})
    p = paradox_events(t, cfg)
    assert list(p["event_id"]) == ["a", "b"]                      # c: рост мал, d: CAR > 0, e: рост не определён
    q = rq5_share(p)
    assert q == {"n": 2, "neg_surprise": 1, "margin_down": 1, "either": 2, "share_either": 1.0}


def test_cli_report_and_case_on_synthetic(project, capsys):  # noqa: F811
    """Команды report и case работают на синтетике (где регрессию посчитать нельзя: нет кварталов год назад)."""
    cfg = str(project / "config.yaml")
    assert main(["--config", cfg, "report", "--source", "processed"]) == 0
    out = project / "output"
    for f in ("report.md", "features.csv", "group_tests.csv", "car_paths.csv", "regression.csv",
              "surprise_checks.csv", "figures/car_by_group.png", "figures/surp_vs_car.png"):
        assert (out / f).exists(), f
    assert "Регрессия не посчитана" in (out / "report.md").read_text(encoding="utf-8")
    capsys.readouterr()
    assert main(["--config", cfg, "case", "AAA", "2099-01-01", "--source", "processed"]) == 2
    assert "не найдено" in capsys.readouterr().err


@pytest.mark.parametrize("eid", ["NVDA_2024-08-28"])
def test_cli_case_on_snapshot(tmp_path, eid, capsys):
    """Демо из ТЗ 4.3: карточка NVDA 28.08.2024 со снимка; CAR совпадает с эталоном этапа 2 (−7,69%)."""
    import shutil

    from src.config import ROOT

    shutil.copy(ROOT / "config.yaml", tmp_path / "config.yaml")
    (tmp_path / "data").mkdir()
    shutil.copytree(ROOT / "data" / "snapshot", tmp_path / "data" / "snapshot")
    assert main(["--config", str(tmp_path / "config.yaml"), "case", "NVDA", "2024-08-28"]) == 0
    md = (tmp_path / "output" / "cases" / f"{eid}.md").read_text(encoding="utf-8")
    assert "main [0; +1] | −7.69%" in md
    assert "EPS выше консенсуса на 7.9%" in md and "Числа отчёта падение не объясняют" in md


def _drift_tests(p_by_model):
    return pd.DataFrame([{"grouping": "surprise_tercile", "group": "high_minus_low", "model": m, "window": "drift",
                          "n": 398, "mean": 0.01, "t_stat": 2.0, "p_t": p} for m, p in p_by_model.items()])


@pytest.mark.parametrize("p_values, expected", [
    ({"market_model": 0.23, "market_adjusted": 0.02}, "в 1 из 2 (market-adjusted (R − R_SPY)), в остальных — нет"),
    ({"market_model": 0.23, "market_adjusted": 0.40}, "Ни в одной модели разница не значима"),
    ({"market_model": 0.01, "market_adjusted": 0.02}, "значима на 5% во всех моделях"),
])
def test_drift_section_shows_every_model(p_values, expected):
    """RQ4: если модели расходятся, отчёт говорит об этом, а не показывает только основную."""
    md = "\n".join(drift_md(_drift_tests(p_values), {"drift": [2, 20]}))
    assert expected in md and "[+2; +20]" in md
    assert "market model (SPY)" in md and "market-adjusted (R − R_SPY)" in md


def test_drift_section_empty_without_window():
    assert drift_md(_drift_tests({"market_model": 0.2}).assign(window="main"), {"drift": [2, 20]}) == []
