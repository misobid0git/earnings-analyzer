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


# ---- этап 2: окна и правила событий


def _raw(**windows):
    raw = copy.deepcopy(SMALL_CONFIG)
    raw["windows"].update(windows)
    return raw


@pytest.mark.parametrize("windows, msg", [
    ({"event_main": [1, 0]}, "начало"),
    ({"estimation": [-250, -1]}, "Оценочное окно"),
    ({"min_estimation_obs": 2}, "min_estimation_obs"),
    ({"main_if_time_unknown": "estimation"}, "main_if_time_unknown"),
])
def test_bad_windows_rejected(windows, msg):
    with pytest.raises(ConfigError, match=msg):
        parse_config(_raw(**windows))


def test_required_prices_window_is_mandatory():
    raw = _raw()
    del raw["windows"]["required_prices"]
    with pytest.raises(ConfigError, match="required_prices"):
        parse_config(raw)


def test_bad_conflict_rule_rejected():
    raw = _raw()
    raw["events"] = {"time_conflict_rule": "coin_flip"}
    with pytest.raises(ConfigError, match="time_conflict_rule"):
        parse_config(raw)


def test_real_config_has_stage2_keys():
    cfg = load_config()
    assert cfg.windows["required_prices"] == [-1, 20]
    assert cfg.events["time_conflict_rule"] == "sec_8k"
