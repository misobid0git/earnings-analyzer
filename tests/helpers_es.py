"""Помощники для тестов этапа 2: маленькие наборы цен и событий с известным ответом."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from src.config import parse_config
from src.schemas import conform, empty
from tests.conftest import SMALL_CONFIG


def cfg_with(tmp_path, windows: dict | None = None, events: dict | None = None):
    raw = copy.deepcopy(SMALL_CONFIG)
    if windows:
        raw["windows"].update(windows)
    raw["events"] = {"time_conflict_rule": "sec_8k", "min_days_between_reports": 3, **(events or {})}
    return parse_config(raw, root=tmp_path)


def prices_from_returns(dates, returns: dict[str, np.ndarray], base: dict[str, float] | None = None) -> pd.DataFrame:
    """Цены из доходностей: P_0 = base, P_t = P_{t-1}·(1 + R_t). returns[sym] длины len(dates) - 1."""
    rows = []
    for sym, r in returns.items():
        p0 = (base or {}).get(sym, 100.0)
        px = p0 * np.concatenate([[1.0], np.cumprod(1 + np.asarray(r, dtype=float))])
        rows.append(pd.DataFrame({"date": dates, "ticker": sym, "close": px, "adj_close": px,
                                  "volume": 1e6, "source": "yfinance"}))
    return conform(pd.concat(rows), "prices")


def earnings_rows(rows: list[dict]) -> pd.DataFrame:
    base = {"fiscal_date_ending": pd.NaT, "report_time_source": "alphavantage", "eps_reported": 1.0,
            "eps_estimated": 1.0, "eps_surprise": 0.0, "eps_surprise_pct": 0.0, "source": "alphavantage"}
    return conform(pd.DataFrame([{**base, **r} for r in rows]), "earnings")


def filings_rows(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return empty("filings_8k")
    out = []
    for k, r in enumerate(rows):
        ts = pd.Timestamp(r["acceptance_datetime"])
        out.append({"ticker": r["ticker"], "cik": 1, "accession": f"acc-{k}", "filing_date": ts.normalize(),
                    "acceptance_datetime": ts, "items": "2.02", "report_time": r["report_time"]})
    return conform(pd.DataFrame(out), "filings_8k")
