"""Интеграция этапа 2: вся цепочка на снимке и через командную строку."""

import numpy as np
import pandas as pd

from src.config import load_config
from src.main import main, run_event_study
from src.schemas import check_contract, read_table, write_table
from src.snapshot import load_snapshot
from tests.test_snapshot_and_cli import project  # noqa: F401 — фикстура проекта на синтетике


def test_event_study_on_snapshot():
    cfg = load_config()
    tables = load_snapshot(cfg.path("snapshot"))
    res = run_event_study(tables, cfg)
    for name in ("events", "estimation", "abnormal_returns", "car", "car_tests"):
        check_contract(res[name], name)
    ev = res["events"]
    assert len(ev) == len(tables["earnings"])                    # ни одно событие не потеряно молча
    assert ev["event_id"].is_unique
    ok = ev[ev["status"] == "ok"]
    assert (ev.loc[ev["status"] != "ok", "exclusion_reason"] != "").all()
    # день 0 не раньше даты отчёта и не позже чем через 4 календарных дня (выходные + праздник)
    lag = (ok["day0"] - ok["report_date"]).dt.days
    assert lag.between(0, 4).all()
    assert (lag[ok["report_time"] == "post-market"] >= 1).all()
    # у каждого события в расчёте есть CAR основного окна по обеим моделям
    main_car = res["car"].query("window == 'main'")
    assert set(main_car["event_id"]) == set(ok["event_id"])
    assert main_car["car"].notna().all() and np.isfinite(main_car["scar"]).all()
    est = res["estimation"].query("model == 'market_model'")
    assert (est["n_obs"] >= cfg.windows["min_estimation_obs"]).all()
    assert est["beta"].between(-1, 5).all()                     # грубая проверка здравого смысла


def test_report_time_conflicts_resolved_by_8k():
    """Расхождения Alpha Vantage и 8-K: 4 из этапа 1 — MSFT (июль 2021–2023) и BAC (15.04.2021) — и 2 после
    перекачки энергетики из Alpha Vantage (17.12.2026): CVX 28.07.2023 и XOM 26.04.2024 (8-K до открытия)."""
    cfg = load_config()
    res = run_event_study(load_snapshot(cfg.path("snapshot")), cfg)
    conf = res["events"].query("time_check_8k == 'conflict'").set_index("event_id")
    assert set(conf.index) == {"MSFT_2021-07-27", "MSFT_2022-07-26", "MSFT_2023-07-25", "BAC_2021-04-15",
                               "CVX_2023-07-28", "XOM_2024-04-26"}
    assert (conf["report_time_source"] == "sec_8k").all()
    assert conf.loc["MSFT_2023-07-25", "report_time"] == "post-market"
    assert conf.loc["MSFT_2023-07-25", "day0"] == pd.Timestamp("2023-07-26")
    assert conf.loc["XOM_2024-04-26", "report_time"] == "pre-market"
    # EOG: дата Alpha Vantage на день позже 8-K → дата из 8-K, день 0 — следующий торговый день после релиза
    ev = res["events"].set_index("event_id")
    assert ev.loc["EOG_2024-11-07", "day0"] == pd.Timestamp("2024-11-08")
    assert ev.loc["EOG_2025-02-27", "day0"] == pd.Timestamp("2025-02-28")


def test_cli_event_study(project, capsys):  # noqa: F811
    cfg = str(project / "config.yaml")
    assert main(["--config", cfg, "event-study", "--source", "processed"]) == 0
    for name in ("events", "estimation", "abnormal_returns", "car", "car_tests"):
        read_table(project / "output" / f"{name}.csv", name)
    assert "event_main" in capsys.readouterr().out


def test_cli_event_study_refuses_bad_data(project, capsys):  # noqa: F811
    path = project / "data" / "processed" / "prices.csv"
    p = read_table(path, "prices")
    p.loc[5, "adj_close"] = -1.0
    write_table(p, path, "prices")
    assert main(["--config", str(project / "config.yaml"), "event-study", "--source", "processed"]) == 1
    assert "Расчёт остановлен" in capsys.readouterr().err
    assert not (project / "output" / "car.csv").exists()
