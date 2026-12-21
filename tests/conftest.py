"""Общие фикстуры: маленький конфиг и синтетический «чистый» набор данных.

Синтетические данные построены так, чтобы проходить все проверки validate.py;
тесты «которые должны упасть» портят их по одной вещи.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import parse_config
from src.schemas import conform

FIXTURES = Path(__file__).parent / "fixtures"

SMALL_CONFIG = {
    "sample": {"start_date": "2023-01-01", "end_date": "2023-12-31",
               "price_start": "2022-06-01", "price_end": "2024-03-29"},
    "benchmark": "SPY",
    "companies": [
        {"ticker": "AAA", "sector": "Technology", "etf": "XLK"},
        {"ticker": "BBB", "sector": "Energy", "etf": "XLE"},
    ],
    "windows": {"estimation": [-250, -11], "min_estimation_obs": 120, "event_main": [0, 1],
                "event_wide": [-1, 1], "pre_event": [-5, -2], "drift": [2, 20],
                "required_prices": [-1, 20], "main_if_time_unknown": "event_wide"},
    "validation": {"max_report_lag_days": 100, "suspicious_abs_return": 0.5,
                   "max_date_mismatch_days": 1, "max_price_gap_days": 7},
    "report_time": {"market_open": "09:30", "market_close": "16:00", "timezone": "America/New_York"},
    "sources": {"earnings": ["alphavantage", "yfinance"], "prices": ["yfinance", "stooq"],
                "sec_rate_limit_per_sec": 8, "alphavantage_daily_limit": 25},
    "paths": {"raw": "data/raw", "processed": "data/processed", "snapshot": "data/snapshot", "output": "output",
              "manual_check": "data/manual_check.csv", "results": "docs/results"},
    "features": {"quarter_days": [80, 100], "annual_days": [350, 380], "quarter_end_tolerance_days": 10,
                 "ni_base_min_share": 0.01},
    "surprise": {"price_day": 2, "check_abs_pct": 50, "exclude_consensus": [],
                 "excess": {"min_prior": 4, "max_prior": 8}},
    "analysis": {"model": "market_model", "surprise_groups": 3, "path_days": [-5, 20], "winsorize": [0.01, 0.99],
                 "cluster": "report_week", "quarter_fe": True, "paradox_min_ni_growth": 0.20,
                 "paradox_max_car": -0.03, "case_notes": {}},
    "robustness": {"seed": 1, "placebo_draws_per_event": 3, "placebo_min_distance": 20,
                   "placebo_max_abs_mean": 0.003, "permutations": 50,
                   "bootstrap_seed": 2, "bootstrap_draws": 40},
    "manual_check": {"n_events": 5, "per_person": 2, "seed": 7, "eps_tolerance": 0.01, "consensus_tolerance": 0.02},
}


@pytest.fixture
def small_cfg(tmp_path):
    return parse_config(SMALL_CONFIG, root=tmp_path)


def make_clean_tables(cfg, seed: int = 0) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(cfg.price_start, cfg.price_end)
    prices = []
    for sym in cfg.price_symbols:
        r = rng.normal(0.0003, 0.012, len(days))
        px = 100 * np.cumprod(1 + r)
        prices.append(pd.DataFrame({"date": days, "ticker": sym, "close": px, "adj_close": px * 0.99,
                                    "volume": 1e6, "source": "yfinance"}))
    prices = conform(pd.concat(prices), "prices")

    q_ends = pd.to_datetime(["2022-12-31", "2023-03-31", "2023-06-30", "2023-09-30"])
    earn, filings, facts = [], [], []
    for k, t in enumerate(cfg.tickers):
        cik = 1000 + k
        for j, qe in enumerate(q_ends):
            rd = pd.bdate_range(qe + pd.Timedelta(days=25), periods=1)[0]
            est = 1.0 + 0.1 * j
            act = est + 0.05
            earn.append({"ticker": t, "fiscal_date_ending": qe, "report_date": rd, "report_time": "unknown",
                         "report_time_source": "none", "eps_reported": act, "eps_estimated": est,
                         "eps_surprise": act - est, "eps_surprise_pct": 100 * (act - est) / est, "source": "alphavantage"})
            filings.append({"ticker": t, "cik": cik, "accession": f"{cik}-{j}", "filing_date": rd,
                            "acceptance_datetime": rd + pd.Timedelta(hours=16, minutes=5),
                            "items": "2.02,9.01", "report_time": "post-market"})
            for concept, tag, val in (("revenue", "Revenues", 1e9 + j), ("net_income", "NetIncomeLoss", 1e8 + j)):
                facts.append({"ticker": t, "cik": cik, "concept": concept, "tag": tag, "unit": "USD",
                              "start": qe - pd.offsets.QuarterBegin(startingMonth=1), "end": qe, "val": val,
                              "fy": float(qe.year), "fp": f"Q{qe.quarter}", "form": "10-Q", "filed": rd, "accn": f"{cik}-{j}"})
    return {
        "earnings": conform(pd.DataFrame(earn), "earnings"),
        "prices": prices,
        "fundamentals": conform(pd.DataFrame(facts), "fundamentals"),
        "filings_8k": conform(pd.DataFrame(filings), "filings_8k"),
    }


@pytest.fixture
def clean_tables(small_cfg):
    return make_clean_tables(small_cfg)
