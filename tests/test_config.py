import copy

import pytest

from src.config import ConfigError, get_secret, load_config, load_dotenv, parse_config
from tests.conftest import SMALL_CONFIG


def test_project_config_loads():
    cfg = load_config()
    assert len(cfg.tickers) == 30
    sectors = {}
    for c in cfg.companies:
        sectors[c.sector] = sectors.get(c.sector, 0) + 1
    assert sectors == {s: 5 for s in sectors} and len(sectors) == 6
    assert cfg.benchmark == "SPY"
    assert cfg.benchmark in cfg.price_symbols and set(cfg.etfs) <= set(cfg.price_symbols)
    assert cfg.windows["estimation"] == [-250, -11]


def test_duplicate_ticker_rejected():
    raw = copy.deepcopy(SMALL_CONFIG)
    raw["companies"].append({"ticker": "aaa", "sector": "X", "etf": "XLK"})
    with pytest.raises(ConfigError, match="повторяются"):
        parse_config(raw)


def test_price_period_must_cover_events():
    raw = copy.deepcopy(SMALL_CONFIG)
    raw["sample"]["price_start"] = "2023-06-01"
    with pytest.raises(ConfigError):
        parse_config(raw)


def test_missing_key_message():
    raw = copy.deepcopy(SMALL_CONFIG)
    del raw["benchmark"]
    with pytest.raises(ConfigError, match="benchmark"):
        parse_config(raw)


def test_dotenv_does_not_override_env(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('# comment\nFOO_KEY="from_file"\nBAR_KEY=bar\n', encoding="utf-8")
    monkeypatch.setenv("FOO_KEY", "from_env")
    monkeypatch.delenv("BAR_KEY", raising=False)
    load_dotenv(env)
    import os

    assert os.environ["FOO_KEY"] == "from_env"
    assert os.environ["BAR_KEY"] == "bar"
    monkeypatch.setenv("EMPTY_KEY", "  ")
    assert get_secret("EMPTY_KEY") is None


def test_cik_override():
    raw = copy.deepcopy(SMALL_CONFIG)
    raw["companies"][0]["cik"] = 34088
    cfg = parse_config(raw)
    assert cfg.cik_overrides == {"AAA": 34088}
    assert load_config().cik_overrides == {"XOM": 34088}
