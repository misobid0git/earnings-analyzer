"""Парсеры, кэш и правила времени отчёта — на синтетических фикстурах, без сети."""

import json
import shutil

import numpy as np
import pandas as pd
import pytest

from src import data
from src.data import (
    DataSourceError,
    RateLimitError,
    cached_get,
    classify_timestamp,
    fill_report_time_from_8k,
    normalize_report_time,
    parse_alphavantage_earnings,
    parse_companyfacts,
    parse_sec_ticker_map,
    parse_stooq_prices,
    parse_submissions_8k,
    parse_yfinance_earnings,
    parse_yfinance_prices,
)
from src.schemas import check_contract
from tests.conftest import FIXTURES


def load_json(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- время отчёта


@pytest.mark.parametrize(
    "time, expected",
    [("06:30", "pre-market"), ("09:29:59", "pre-market"), ("09:30", "intraday"), ("15:59:59", "intraday"),
     ("16:00", "post-market"), ("16:05", "post-market"), ("23:59", "post-market"), ("00:00", "unknown")],
)
def test_classify_timestamp_boundaries(time, expected):
    assert classify_timestamp(pd.Timestamp(f"2024-04-25 {time}")) == expected


def test_classify_timestamp_nat():
    assert classify_timestamp(pd.NaT) == "unknown"


@pytest.mark.parametrize(
    "raw, expected",
    [("post-market", "post-market"), ("Pre-Market", "pre-market"), ("BMO", "pre-market"), ("amc", "post-market"),
     ("", "unknown"), (None, "unknown"), (np.nan, "unknown"), ("something", "unknown")],
)
def test_normalize_report_time(raw, expected):
    assert normalize_report_time(raw) == expected


# --------------------------------------------------------------------------- Alpha Vantage


def test_parse_alphavantage():
    df = parse_alphavantage_earnings(load_json("av_earnings_TEST.json"), "TEST")
    check_contract(df, "earnings")
    assert len(df) == 4
    r = df.set_index("fiscal_date_ending")
    assert r.loc["2024-03-31", "report_time"] == "post-market"
    assert r.loc["2024-03-31", "report_time_source"] == "alphavantage"
    assert r.loc["2023-12-31", "report_time"] == "pre-market"
    # Поля reportTime нет → unknown, источник времени none (не выдумываем).
    assert r.loc["2023-09-30", "report_time"] == "unknown"
    assert r.loc["2023-09-30", "report_time_source"] == "none"
    # Строка "None" у Alpha Vantage → пропуск, а не 0.
    assert np.isnan(r.loc["2023-06-30", "eps_estimated"])
    assert r.loc["2024-03-31", "eps_surprise"] == pytest.approx(0.10)
    assert r.loc["2024-03-31", "report_date"] == pd.Timestamp("2024-04-25")


def test_alphavantage_rate_limit_is_detected():
    with pytest.raises(RateLimitError):
        data._check_alphavantage((FIXTURES / "av_rate_limit.json").read_text())
    with pytest.raises(DataSourceError):
        data._check_alphavantage('{"Error Message": "Invalid API call"}')
    data._check_alphavantage((FIXTURES / "av_earnings_TEST.json").read_text())


# --------------------------------------------------------------------------- yfinance / Stooq


def test_parse_yfinance_earnings():
    raw = pd.read_csv(FIXTURES / "yf_earnings_TEST.csv")
    df = parse_yfinance_earnings(raw, "TEST")
    check_contract(df, "earnings")
    assert len(df) == 3  # будущая дата без факта отброшена
    r = df.set_index("report_date")
    assert r.loc["2024-04-25", "report_time"] == "post-market"
    assert r.loc["2024-01-30", "report_time"] == "pre-market"  # 06:30 EST
    assert r.loc["2023-10-26", "report_time"] == "unknown"  # 00:00 = время не указано
    assert r.loc["2024-04-25", "eps_surprise"] == pytest.approx(0.10)
    assert df["fiscal_date_ending"].isna().all()


def test_parse_yfinance_prices():
    df = parse_yfinance_prices(pd.read_csv(FIXTURES / "yf_prices_TEST.csv"), "TEST")
    check_contract(df, "prices")
    assert list(df["date"].dt.strftime("%Y-%m-%d")) == ["2024-01-02", "2024-01-03", "2024-01-04"]
    assert df.loc[0, "close"] == 100.0 and df.loc[0, "adj_close"] == 98.5


def test_parse_yfinance_prices_bad_columns():
    with pytest.raises(DataSourceError):
        parse_yfinance_prices(pd.DataFrame({"Date": ["2024-01-02"], "Close": [1.0]}), "X")


def test_parse_stooq_prices():
    df = parse_stooq_prices((FIXTURES / "stooq_TEST.csv").read_text(), "TEST")
    check_contract(df, "prices")
    assert (df["close"] == df["adj_close"]).all()
    assert df["source"].unique().tolist() == ["stooq"]


# --------------------------------------------------------------------------- SEC


def test_parse_ticker_map():
    assert parse_sec_ticker_map(load_json("sec_company_tickers.json")) == {"TEST": 1234567, "OTHR": 7654321}


def test_parse_companyfacts():
    df = parse_companyfacts(load_json("sec_companyfacts_TEST.json"), "TEST")
    check_contract(df, "fundamentals")
    assert set(df["form"]) <= {"10-Q", "10-K"}  # 8-K отброшен
    assert set(df["concept"]) == {"revenue", "net_income", "eps_diluted"}  # Assets не нужен
    rev = df[df["concept"] == "revenue"]
    # Дубли одной цифры из разных отчётов сохраняются (выбор по filed — этап 3).
    assert len(rev[(rev["end"] == "2023-03-31") & (rev["fp"] == "Q1")]) == 2
    assert df.loc[df["concept"] == "net_income", "val"].iloc[0] == -2_000_000
    assert df.loc[df["concept"] == "eps_diluted", "unit"].iloc[0] == "USD/shares"


def test_parse_companyfacts_min_end():
    df = parse_companyfacts(load_json("sec_companyfacts_TEST.json"), "TEST", min_end="2020-01-01")
    assert df["end"].min() >= pd.Timestamp("2020-01-01")


def test_parse_submissions_8k():
    df = parse_submissions_8k([load_json("sec_submissions_TEST.json")["filings"]["recent"]], "TEST", 1234567)
    check_contract(df, "filings_8k")
    # Только 8-K с Item 2.02: 10-Q и 8-K с Item 5.02 отброшены.
    assert list(df["accession"]) == ["0001234567-23-000020", "0001234567-24-000001", "0001234567-24-000010"]
    assert list(df["report_time"]) == ["intraday", "pre-market", "post-market"]
    assert df["acceptance_datetime"].iloc[2] == pd.Timestamp("2024-04-25 16:05:12")


def test_item_202_not_matched_by_substring():
    page = {"accessionNumber": ["a"], "filingDate": ["2024-01-01"], "acceptanceDateTime": ["2024-01-01T17:00:00.000Z"],
            "form": ["8-K"], "items": ["12.02"]}
    assert parse_submissions_8k([page], "X", 1).empty


# --------------------------------------------------------------------------- 8-K → время отчёта


def test_fill_report_time_from_8k():
    earn = parse_alphavantage_earnings(load_json("av_earnings_TEST.json"), "TEST")
    filings = parse_submissions_8k([load_json("sec_submissions_TEST.json")["filings"]["recent"]], "TEST", 1234567)
    out = fill_report_time_from_8k(earn, filings).set_index("fiscal_date_ending")
    # Было unknown, 8-K в тот же день в 12:15 → intraday из SEC.
    assert out.loc["2023-09-30", "report_time"] == "intraday"
    assert out.loc["2023-09-30", "report_time_source"] == "sec_8k"
    # Уже известное время не перезаписывается.
    assert out.loc["2023-12-31", "report_time_source"] == "alphavantage"
    # 8-K в эту дату нет → остаётся unknown.
    assert out.loc["2023-06-30", "report_time"] == "unknown"


def test_fill_report_time_needs_same_day():
    earn = parse_alphavantage_earnings(load_json("av_earnings_TEST.json"), "TEST").iloc[[2]]
    filings = parse_submissions_8k([load_json("sec_submissions_TEST.json")["filings"]["recent"]], "TEST", 1234567)
    filings = filings.assign(acceptance_datetime=filings["acceptance_datetime"] + pd.Timedelta(days=1))
    out = fill_report_time_from_8k(earn, filings)
    assert out["report_time"].iloc[0] == "unknown"


# --------------------------------------------------------------------------- кэш


class FakeResponse:
    def __init__(self, text, status=200):
        self.text, self.status_code = text, status


class FakeSession:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), 0

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls += 1
        return self.responses.pop(0)


def test_cached_get_uses_cache(tmp_path):
    s = FakeSession([FakeResponse('{"a": 1}')])
    path = tmp_path / "x.json"
    assert cached_get("http://x", path, session=s) == '{"a": 1}'
    assert cached_get("http://x", path, session=s) == '{"a": 1}'
    assert s.calls == 1 and path.exists()


def test_cached_get_refresh(tmp_path):
    s = FakeSession([FakeResponse("1"), FakeResponse("2")])
    path = tmp_path / "x.txt"
    cached_get("http://x", path, session=s)
    assert cached_get("http://x", path, session=s, refresh=True) == "2"


def test_rate_limited_response_not_cached(tmp_path):
    text = (FIXTURES / "av_rate_limit.json").read_text()
    s = FakeSession([FakeResponse(text)])
    path = tmp_path / "av.json"
    with pytest.raises(RateLimitError):
        cached_get("http://x", path, session=s, check=data._check_alphavantage)
    assert not path.exists() and s.calls == 1  # лимит не повторяется


def test_http_error_retried_then_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(data.time, "sleep", lambda s: None)
    s = FakeSession([FakeResponse("", 500), FakeResponse("", 500)])
    with pytest.raises(DataSourceError):
        cached_get("http://x", tmp_path / "x", session=s, retries=2)
    assert s.calls == 2 and not (tmp_path / "x").exists()


# --------------------------------------------------------------------------- сборка из кэша (офлайн)


def test_download_all_offline_from_cache(tmp_path, monkeypatch):
    """download_all на заранее заполненном кэше: сеть не нужна, таблицы по контрактам."""
    import copy

    from src.config import parse_config
    from tests.conftest import SMALL_CONFIG

    raw_cfg = copy.deepcopy(SMALL_CONFIG)
    raw_cfg["sample"] = {"start_date": "2023-01-01", "end_date": "2024-06-30",
                         "price_start": "2022-01-01", "price_end": "2024-12-31"}
    raw_cfg["companies"] = [{"ticker": "TEST", "sector": "Technology", "etf": "XLK"}]
    cfg = parse_config(raw_cfg, root=tmp_path)
    raw = cfg.path("raw")
    (raw / "alphavantage").mkdir(parents=True)
    shutil.copy(FIXTURES / "av_earnings_TEST.json", raw / "alphavantage" / "EARNINGS_TEST.json")
    (raw / "yfinance" / "prices").mkdir(parents=True)
    for sym in ("TEST", "SPY", "XLK"):
        shutil.copy(FIXTURES / "yf_prices_TEST.csv", raw / "yfinance" / "prices" / f"{sym}.csv")
    for sub in ("sec", "sec/companyfacts", "sec/submissions"):
        (raw / sub).mkdir(parents=True, exist_ok=True)
    shutil.copy(FIXTURES / "sec_company_tickers.json", raw / "sec" / "company_tickers.json")
    shutil.copy(FIXTURES / "sec_companyfacts_TEST.json", raw / "sec" / "companyfacts" / "CIK0001234567.json")
    shutil.copy(FIXTURES / "sec_submissions_TEST.json", raw / "sec" / "submissions" / "CIK0001234567.json")
    monkeypatch.delenv("ALPHAVANTAGE_API_KEY", raising=False)
    monkeypatch.setattr(data, "get_secret", lambda name: None)

    class NoNetwork:
        def get(self, *a, **k):
            raise AssertionError("сеть не должна вызываться")

    tables = data.download_all(cfg, session=NoNetwork())
    for name, df in tables.items():
        check_contract(df, name)
        assert (cfg.path("processed") / f"{name}.csv").exists()
    e = tables["earnings"].set_index("fiscal_date_ending")
    assert len(e) == 4
    assert e.loc["2023-09-30", "report_time_source"] == "sec_8k"
    assert set(tables["prices"]["ticker"]) == {"TEST", "SPY", "XLK"}
    assert len(tables["filings_8k"]) == 3


@pytest.mark.parametrize(
    "utc, ny, expected",
    [
        ("2025-10-14T10:30:57.000Z", "2025-10-14 06:30:57", "pre-market"),   # летнее время, UTC−4
        ("2025-01-15T11:00:00.000Z", "2025-01-15 06:00:00", "pre-market"),   # зимнее время, UTC−5
        ("2025-01-30T21:05:00.000Z", "2025-01-30 16:05:00", "post-market"),
        ("2025-01-30T20:30:00.000Z", "2025-01-30 15:30:00", "intraday"),     # летом это было бы 16:30
        ("2025-07-30T20:30:00.000Z", "2025-07-30 16:30:00", "post-market"),
        ("2025-01-31T02:10:00.000Z", "2025-01-30 21:10:00", "post-market"),  # в UTC уже следующий день
    ],
)
def test_sec_acceptance_time_is_utc(utc, ny, expected):
    page = {"accessionNumber": ["a"], "filingDate": [ny[:10]], "acceptanceDateTime": [utc],
            "form": ["8-K"], "items": ["2.02"]}
    df = parse_submissions_8k([page], "X", 1)
    assert df["acceptance_datetime"].iloc[0] == pd.Timestamp(ny)
    assert df["report_time"].iloc[0] == expected


def test_alphavantage_burst_vs_daily_limit():
    with pytest.raises(data.BurstLimitError):
        data._check_alphavantage((FIXTURES / "av_burst_limit.json").read_text())
    try:
        data._check_alphavantage((FIXTURES / "av_rate_limit.json").read_text())
    except data.BurstLimitError:  # дневной лимит не должен приниматься за «слишком часто»
        pytest.fail("дневной лимит распознан как burst")
    except RateLimitError:
        pass


def test_alphavantage_burst_is_retried(tmp_path, monkeypatch):
    monkeypatch.setattr(data.time, "sleep", lambda s: None)
    monkeypatch.setattr(data, "AV_LIMITER", data.RateLimiter(1e9))
    burst = (FIXTURES / "av_burst_limit.json").read_text()
    ok = (FIXTURES / "av_earnings_TEST.json").read_text()
    s = FakeSession([FakeResponse(burst), FakeResponse(ok)])
    payload = data.fetch_alphavantage_earnings("TEST", "key", tmp_path, session=s)
    assert s.calls == 2 and len(payload["quarterlyEarnings"]) == 4
    assert (tmp_path / "alphavantage" / "EARNINGS_TEST.json").exists()


def test_alphavantage_daily_limit_not_retried(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "AV_LIMITER", data.RateLimiter(1e9))
    s = FakeSession([FakeResponse((FIXTURES / "av_rate_limit.json").read_text())])
    with pytest.raises(RateLimitError):
        data.fetch_alphavantage_earnings("TEST", "key", tmp_path, session=s)
    assert s.calls == 1


def test_load_sec_uses_cik_override(tmp_path, monkeypatch):
    """CIK из config.yaml важнее таблицы тикеров SEC (случай XOM)."""
    import copy

    from src.config import parse_config
    from tests.conftest import SMALL_CONFIG

    raw_cfg = copy.deepcopy(SMALL_CONFIG)
    raw_cfg["companies"] = [{"ticker": "OTHR", "sector": "Energy", "etf": "XLE", "cik": 1234567}]
    cfg = parse_config(raw_cfg, root=tmp_path)
    raw = cfg.path("raw")
    for sub in ("sec/companyfacts", "sec/submissions"):
        (raw / sub).mkdir(parents=True, exist_ok=True)
    # В таблице SEC у OTHR другой CIK (7654321), данных по нему в кэше нет.
    shutil.copy(FIXTURES / "sec_company_tickers.json", raw / "sec" / "company_tickers.json")
    shutil.copy(FIXTURES / "sec_companyfacts_TEST.json", raw / "sec" / "companyfacts" / "CIK0001234567.json")
    shutil.copy(FIXTURES / "sec_submissions_TEST.json", raw / "sec" / "submissions" / "CIK0001234567.json")
    monkeypatch.setattr(data, "get_secret", lambda name: None)
    facts, filings = data.load_sec(cfg, session=FakeSession([]))
    assert set(facts["cik"]) == {1234567} and not facts.empty
    assert set(filings["ticker"]) == {"OTHR"}


def test_api_key_never_in_error_message(tmp_path, monkeypatch):
    """Alpha Vantage повторяет ключ в сообщении о лимите — в исключение и лог он попасть не должен."""
    monkeypatch.setattr(data, "AV_LIMITER", data.RateLimiter(1e9))
    key = "SECRETKEY123"
    text = '{"Information": "We have detected your API key as SECRETKEY123 and our standard API rate limit is 25 requests per day."}'
    s = FakeSession([FakeResponse(text)])
    with pytest.raises(RateLimitError) as exc:
        data.fetch_alphavantage_earnings("TEST", key, tmp_path, session=s)
    assert key not in str(exc.value) and "***" in str(exc.value)
    assert data.redact("url?apikey=ABC123&x=1", None) == "url?apikey=***&x=1"
