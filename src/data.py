"""Загрузка данных: отчёты (Alpha Vantage, yfinance), цены (yfinance, Stooq),
отчётность и формы 8-K (SEC EDGAR).

Принципы:
* каждый сырой ответ API сохраняется в data/raw/ и при повторном запуске берётся
  из кэша; сеть нужна только при первом запуске или с флагом --refresh;
* ответ с ошибкой или превышением лимита в кэш не пишется;
* данные не выдумываются: пропуск остаётся пропуском и пишется в лог;
* функции parse_* чистые (вход — сырой ответ, выход — таблица по контракту из
  schemas.py), поэтому тестируются без сети на файлах из tests/fixtures/.
"""

from __future__ import annotations

import io
import json
import re
import logging
import time
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
import requests

from .config import Config, get_secret
from .schemas import REPORT_TIMES, conform, empty, write_table

log = logging.getLogger(__name__)

AV_URL = "https://www.alphavantage.co/query"
SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/{name}"
STOOQ_URL = "https://stooq.com/q/d/l/"

# SEC требует User-Agent с контактом. Задайте свой в .env: SEC_USER_AGENT="Имя email".
DEFAULT_SEC_USER_AGENT = "earnings-analyzer student-project (set SEC_USER_AGENT in .env)"

# Теги XBRL по понятиям, в порядке приоритета (выбор тега — этап 3, fundamentals.py).
XBRL_CONCEPTS: dict[str, list[str]] = {
    "revenue": [
        "Revenues",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "SalesRevenueNet",
        "RevenuesNetOfInterestExpense",
    ],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "eps_diluted": ["EarningsPerShareDiluted"],
}
XBRL_FORMS = {"10-Q", "10-K", "10-Q/A", "10-K/A"}


class DataSourceError(RuntimeError):
    """Источник вернул ошибку или неожиданный формат."""


class RateLimitError(DataSourceError):
    """Источник сообщил о превышении лимита запросов (дневной лимит: дальше в этот день не пробовать)."""


class BurstLimitError(RateLimitError):
    """Слишком частые запросы (Alpha Vantage: 1 запрос в секунду) — надо подождать и повторить."""


# --------------------------------------------------------------------------- HTTP и кэш


class RateLimiter:
    """Не больше max_per_sec запросов в секунду (для SEC)."""

    def __init__(self, max_per_sec: float):
        self.min_interval = 1.0 / max_per_sec
        self._last = 0.0

    def wait(self) -> None:
        delay = self._last + self.min_interval - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        self._last = time.monotonic()


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def cached_get(
    url: str,
    cache_path: Path,
    *,
    params: dict | None = None,
    headers: dict | None = None,
    refresh: bool = False,
    session=None,
    check: Callable[[str], None] | None = None,
    limiter: RateLimiter | None = None,
    retries: int = 3,
    timeout: float = 30.0,
) -> str:
    """GET с кэшем на диске. Возвращает текст ответа.

    check(text) может поднять DataSourceError — тогда ответ не кэшируется.
    RateLimitError не повторяется (бессмысленно), остальные ошибки сети —
    до `retries` раз с паузой 2, 4, 8 с.
    """
    if cache_path.exists() and not refresh:
        return cache_path.read_text(encoding="utf-8")
    session = session or requests.Session()
    last_err: Exception | None = None
    for attempt in range(retries):
        if limiter:
            limiter.wait()
        try:
            resp = session.get(url, params=params, headers=headers, timeout=timeout)
            if resp.status_code == 429:
                raise RateLimitError(f"HTTP 429 от {url}")
            if resp.status_code >= 400:
                raise DataSourceError(f"HTTP {resp.status_code} от {url}")
            text = resp.text
            if check:
                check(text)
            _write_atomic(cache_path, text)
            return text
        except RateLimitError:
            raise
        except (requests.RequestException, DataSourceError) as e:
            last_err = e
            if attempt + 1 < retries:
                time.sleep(2 ** (attempt + 1))
    raise DataSourceError(f"Не удалось загрузить {url}: {last_err}")


# --------------------------------------------------------------------------- время отчёта


def normalize_report_time(value) -> str:
    """Привести обозначение времени отчёта к одному из REPORT_TIMES."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "unknown"
    v = str(value).strip().lower().replace("_", "-").replace(" ", "-")
    if v in {"pre-market", "premarket", "bmo", "before-market-open", "before-open"}:
        return "pre-market"
    if v in {"post-market", "postmarket", "amc", "after-market-close", "after-close"}:
        return "post-market"
    if v in {"intraday", "during-market", "dmh", "market-hours"}:
        return "intraday"
    return "unknown"


def classify_timestamp(ts: pd.Timestamp, market_open: str = "09:30", market_close: str = "16:00") -> str:
    """Время (по Нью-Йорку) → pre-market / intraday / post-market.

    Ровно 00:00 считаем «время неизвестно»: так источники часто кодируют пустое время.
    """
    if ts is None or pd.isna(ts):
        return "unknown"
    t = ts.time()
    if t.hour == 0 and t.minute == 0 and t.second == 0:
        return "unknown"
    open_t = pd.Timestamp(f"2000-01-01 {market_open}").time()
    close_t = pd.Timestamp(f"2000-01-01 {market_close}").time()
    if t < open_t:
        return "pre-market"
    if t >= close_t:
        return "post-market"
    return "intraday"


# --------------------------------------------------------------------------- Alpha Vantage


def _check_alphavantage(text: str) -> None:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as e:
        raise DataSourceError(f"Alpha Vantage вернул не JSON: {text[:200]!r}") from e
    if "quarterlyEarnings" in payload:
        return
    if "Error Message" in payload:
        raise DataSourceError(f"Alpha Vantage: {payload['Error Message']}")
    msg = payload.get("Note") or payload.get("Information") or str(payload)[:200]
    low = msg.lower()
    # Два разных сообщения: «25 requests per day» (дневной лимит исчерпан) и
    # «1 request per second» / «spreading out» (слишком часто — подождать и повторить).
    if "per second" in low or "spreading out" in low or "burst" in low:
        raise BurstLimitError(f"Alpha Vantage: {msg}")
    raise RateLimitError(f"Alpha Vantage: {msg}")


# Бесплатный ключ Alpha Vantage: не чаще 1 запроса в секунду — держим запас.
AV_LIMITER = RateLimiter(max_per_sec=0.6)


def fetch_alphavantage_earnings(
    ticker: str, api_key: str, raw_dir: Path, refresh=False, session=None, burst_retries: int = 3
) -> dict:
    """EARNINGS для одного тикера. На «слишком часто» ждём и повторяем;
    на дневной лимит поднимаем RateLimitError (ответ не кэшируется)."""
    cache = raw_dir / "alphavantage" / f"EARNINGS_{ticker}.json"
    for attempt in range(burst_retries + 1):
        try:
            return _fetch_av_once(ticker, api_key, cache, refresh, session)
        except BurstLimitError as e:
            if attempt == burst_retries:
                raise type(e)(redact(str(e), api_key)) from None
            log.info("%s: Alpha Vantage просит реже — пауза %d с", ticker, 2 * (attempt + 1))
            time.sleep(2 * (attempt + 1))
        except DataSourceError as e:
            # Alpha Vantage повторяет ключ в тексте ошибки, а URL с ключом бывает в
            # ошибках requests: ключ не должен попасть в лог.
            raise type(e)(redact(str(e), api_key)) from None
    raise AssertionError("unreachable")  # pragma: no cover


def redact(text: str, secret: str | None) -> str:
    """Убрать секрет из текста (сообщения об ошибках, лог)."""
    if secret:
        text = text.replace(secret, "***")
    return re.sub(r"(apikey=|API key as )[A-Za-z0-9]+", r"\1***", text)


def _fetch_av_once(ticker, api_key, cache, refresh, session) -> dict:
    text = cached_get(
        AV_URL,
        cache,
        params={"function": "EARNINGS", "symbol": ticker, "apikey": api_key},
        refresh=refresh,
        session=session,
        check=_check_alphavantage,
        limiter=AV_LIMITER,
        retries=1,
    )
    return json.loads(text)


def _num(v) -> float:
    if v is None:
        return np.nan
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan  # "None", "" и т. п.


def parse_alphavantage_earnings(payload: dict, ticker: str) -> pd.DataFrame:
    """Ответ EARNINGS → таблица earnings.

    Поле reportTime берётся, если API его возвращает (в официальной документации и
    сторонних клиентах оно описано по-разному — проверяется на реальном ответе,
    см. `python -m src.main check-av`). Если поля нет — report_time = unknown, и время
    восстанавливается по форме 8-K (fill_report_time_from_8k).
    """
    rows = []
    for q in payload.get("quarterlyEarnings", []):
        rt_raw = q.get("reportTime")
        rt = normalize_report_time(rt_raw)
        rows.append(
            {
                "ticker": ticker,
                "fiscal_date_ending": q.get("fiscalDateEnding"),
                "report_date": q.get("reportedDate"),
                "report_time": rt,
                "report_time_source": "alphavantage" if rt != "unknown" else "none",
                "eps_reported": _num(q.get("reportedEPS")),
                "eps_estimated": _num(q.get("estimatedEPS")),
                "eps_surprise": _num(q.get("surprise")),
                "eps_surprise_pct": _num(q.get("surprisePercentage")),
                "source": "alphavantage",
            }
        )
    if not rows:
        return empty("earnings")
    return conform(pd.DataFrame(rows), "earnings")


# --------------------------------------------------------------------------- yfinance


def fetch_yfinance_earnings(ticker: str, raw_dir: Path, refresh=False, limit: int = 40) -> pd.DataFrame:
    cache = raw_dir / "yfinance" / "earnings" / f"{ticker}.csv"
    if cache.exists() and not refresh:
        return pd.read_csv(cache)
    import yfinance as yf  # импорт здесь: тесты и офлайн-режим без yfinance

    df = yf.Ticker(ticker).get_earnings_dates(limit=limit)
    if df is None or df.empty:
        raise DataSourceError(f"yfinance: нет дат отчётов для {ticker}")
    df = df.reset_index()
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    return pd.read_csv(cache)


def parse_yfinance_earnings(raw: pd.DataFrame, ticker: str, rt_cfg: dict | None = None) -> pd.DataFrame:
    """Таблица get_earnings_dates → earnings. Время отчёта — из времени в 'Earnings Date'.

    У yfinance нет конца квартала (fiscal_date_ending = пусто) и есть будущие даты
    без факта — они отбрасываются.
    """
    rt_cfg = rt_cfg or {}
    tz = rt_cfg.get("timezone", "America/New_York")
    date_col = next((c for c in raw.columns if "earnings date" in c.lower()), None)
    if date_col is None:
        raise DataSourceError(f"yfinance: нет колонки 'Earnings Date' ({list(raw.columns)})")
    ts = pd.to_datetime(raw[date_col], utc=True).dt.tz_convert(tz).dt.tz_localize(None)

    def col(name):
        c = next((c for c in raw.columns if c.lower().startswith(name)), None)
        return pd.to_numeric(raw[c], errors="coerce") if c else pd.Series(np.nan, index=raw.index)

    eps_rep, eps_est, surp_pct = col("reported eps"), col("eps estimate"), col("surprise")
    rt = [classify_timestamp(t, rt_cfg.get("market_open", "09:30"), rt_cfg.get("market_close", "16:00")) for t in ts]
    df = pd.DataFrame(
        {
            "ticker": ticker,
            "fiscal_date_ending": pd.NaT,
            "report_date": ts.dt.normalize(),
            "report_time": rt,
            "report_time_source": ["yfinance" if r != "unknown" else "none" for r in rt],
            "eps_reported": eps_rep,
            "eps_estimated": eps_est,
            "eps_surprise": eps_rep - eps_est,
            "eps_surprise_pct": surp_pct,
            "source": "yfinance",
        }
    )
    df = df[df["eps_reported"].notna()]
    return conform(df.sort_values("report_date", ascending=False), "earnings")


# --------------------------------------------------------------------------- цены


def fetch_yfinance_prices(symbol: str, start, end, raw_dir: Path, refresh=False) -> pd.DataFrame:
    cache = raw_dir / "yfinance" / "prices" / f"{symbol}.csv"
    if cache.exists() and not refresh:
        return pd.read_csv(cache)
    import yfinance as yf

    # end у yfinance не включается — добавляем день.
    df = yf.download(
        symbol,
        start=pd.Timestamp(start).strftime("%Y-%m-%d"),
        end=(pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
        auto_adjust=False,
        actions=False,
        progress=False,
        multi_level_index=False,
    )
    if df is None or df.empty:
        raise DataSourceError(f"yfinance: нет цен для {symbol}")
    df = df.reset_index()
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    return pd.read_csv(cache)


def parse_yfinance_prices(raw: pd.DataFrame, symbol: str) -> pd.DataFrame:
    need = {"Date", "Close", "Adj Close", "Volume"}
    if not need.issubset(raw.columns):
        raise DataSourceError(f"yfinance: неожиданные колонки {list(raw.columns)}")
    df = pd.DataFrame(
        {
            # Дата торгового дня; часовой пояс (если есть) отбрасываем.
            "date": pd.to_datetime(raw["Date"].astype(str).str[:10]),
            "ticker": symbol,
            "close": raw["Close"],
            "adj_close": raw["Adj Close"],
            "volume": raw["Volume"],
            "source": "yfinance",
        }
    )
    return conform(df, "prices")


def fetch_stooq_prices(symbol: str, raw_dir: Path, refresh=False, session=None) -> str:
    cache = raw_dir / "stooq" / f"{symbol}.csv"

    def check(text: str) -> None:
        if not text.lstrip().lower().startswith("date"):
            raise DataSourceError(f"Stooq: неожиданный ответ {text[:120]!r}")

    return cached_get(
        STOOQ_URL, cache, params={"s": f"{symbol.lower()}.us", "i": "d"}, refresh=refresh, session=session, check=check
    )


def parse_stooq_prices(text: str, symbol: str) -> pd.DataFrame:
    """CSV Stooq (Date,Open,High,Low,Close,Volume). Stooq отдаёт цены, уже
    скорректированные на сплиты и дивиденды, поэтому close = adj_close."""
    raw = pd.read_csv(io.StringIO(text))
    df = pd.DataFrame(
        {
            "date": raw["Date"],
            "ticker": symbol,
            "close": raw["Close"],
            "adj_close": raw["Close"],
            "volume": raw.get("Volume", np.nan),
            "source": "stooq",
        }
    )
    return conform(df, "prices")


# --------------------------------------------------------------------------- SEC EDGAR


def _sec_headers() -> dict:
    return {"User-Agent": get_secret("SEC_USER_AGENT") or DEFAULT_SEC_USER_AGENT, "Accept-Encoding": "gzip, deflate"}


def _check_json(text: str) -> None:
    try:
        json.loads(text)
    except json.JSONDecodeError as e:
        raise DataSourceError(f"SEC вернул не JSON: {text[:200]!r}") from e


def fetch_sec_ticker_map(raw_dir: Path, refresh=False, session=None, limiter=None) -> dict[str, int]:
    text = cached_get(
        SEC_TICKERS_URL, raw_dir / "sec" / "company_tickers.json", headers=_sec_headers(),
        refresh=refresh, session=session, check=_check_json, limiter=limiter,
    )
    return parse_sec_ticker_map(json.loads(text))


def parse_sec_ticker_map(payload: dict) -> dict[str, int]:
    return {str(v["ticker"]).upper(): int(v["cik_str"]) for v in payload.values()}


def fetch_sec_companyfacts(cik: int, raw_dir: Path, refresh=False, session=None, limiter=None) -> dict:
    text = cached_get(
        SEC_FACTS_URL.format(cik=cik), raw_dir / "sec" / "companyfacts" / f"CIK{cik:010d}.json",
        headers=_sec_headers(), refresh=refresh, session=session, check=_check_json, limiter=limiter,
    )
    return json.loads(text)


def parse_companyfacts(payload: dict, ticker: str, min_end=None) -> pd.DataFrame:
    """companyfacts → длинная таблица фактов по понятиям из XBRL_CONCEPTS.

    Берутся только формы 10-Q/10-K (и поправки). Дубли (одна цифра в нескольких
    отчётах) сохраняются: выбор первого раскрытия по filed — этап 3.
    """
    cik = int(payload["cik"])
    gaap = payload.get("facts", {}).get("us-gaap", {})
    rows = []
    for concept, tags in XBRL_CONCEPTS.items():
        for tag in tags:
            for unit, facts in gaap.get(tag, {}).get("units", {}).items():
                for f in facts:
                    if f.get("form") not in XBRL_FORMS:
                        continue
                    rows.append(
                        {
                            "ticker": ticker, "cik": cik, "concept": concept, "tag": tag, "unit": unit,
                            "start": f.get("start"), "end": f.get("end"), "val": f.get("val"),
                            "fy": f.get("fy"), "fp": f.get("fp"), "form": f.get("form"),
                            "filed": f.get("filed"), "accn": f.get("accn"),
                        }
                    )
    if not rows:
        log.warning("%s: в companyfacts нет ни одного тега из XBRL_CONCEPTS", ticker)
        return empty("fundamentals")
    df = conform(pd.DataFrame(rows), "fundamentals")
    if min_end is not None:
        df = df[df["end"] >= pd.Timestamp(min_end)]
    return df.sort_values(["concept", "tag", "end", "filed"]).reset_index(drop=True)


def fetch_sec_submissions(cik: int, raw_dir: Path, refresh=False, session=None, limiter=None, since=None) -> list[dict]:
    """Основной файл submissions + дополнительные страницы истории, если в «recent»
    не хватает лет (у банков тысячи форм в год)."""
    name = f"CIK{cik:010d}.json"
    main = json.loads(
        cached_get(
            SEC_SUBMISSIONS_URL.format(name=name), raw_dir / "sec" / "submissions" / name,
            headers=_sec_headers(), refresh=refresh, session=session, check=_check_json, limiter=limiter,
        )
    )
    pages = [main["filings"]["recent"]]
    for f in main["filings"].get("files", []):
        if since is not None and pd.Timestamp(f.get("filingTo", "2100-01-01")) < pd.Timestamp(since):
            continue
        pages.append(
            json.loads(
                cached_get(
                    SEC_SUBMISSIONS_URL.format(name=f["name"]), raw_dir / "sec" / "submissions" / f["name"],
                    headers=_sec_headers(), refresh=refresh, session=session, check=_check_json, limiter=limiter,
                )
            )
        )
    return pages


def parse_submissions_8k(pages: Iterable[dict], ticker: str, cik: int, rt_cfg: dict | None = None) -> pd.DataFrame:
    """Страницы submissions → формы 8-K с Item 2.02 и временем приёма.

    acceptanceDateTime в JSON SEC — время UTC (суффикс 'Z'). Оно переводится в
    America/New_York (с учётом летнего времени) и хранится без часового пояса.
    Проверено на реальных данных: после перевода время совпадает с yfinance
    в 99,8% из 539 пар; если считать его нью-йоркским — только в 14,7% (PROJECT.md).
    """
    rt_cfg = rt_cfg or {}
    tz = rt_cfg.get("timezone", "America/New_York")
    rows = []
    for page in pages:
        n = len(page.get("form", []))
        for i in range(n):
            if page["form"][i] not in ("8-K", "8-K/A"):
                continue
            items = str(page.get("items", [""] * n)[i] or "")
            if "2.02" not in items.split(","):
                continue
            ts = pd.Timestamp(page["acceptanceDateTime"][i])
            ts = (ts.tz_localize("UTC") if ts.tzinfo is None else ts).tz_convert(tz).tz_localize(None)
            rows.append(
                {
                    "ticker": ticker, "cik": cik, "accession": page["accessionNumber"][i],
                    "filing_date": page["filingDate"][i], "acceptance_datetime": ts, "items": items,
                    "report_time": classify_timestamp(
                        ts, rt_cfg.get("market_open", "09:30"), rt_cfg.get("market_close", "16:00")
                    ),
                }
            )
    if not rows:
        return empty("filings_8k")
    df = conform(pd.DataFrame(rows), "filings_8k")
    return df.drop_duplicates("accession").sort_values("acceptance_datetime").reset_index(drop=True)


def fill_report_time_from_8k(earnings: pd.DataFrame, filings: pd.DataFrame) -> pd.DataFrame:
    """Заполнить неизвестное время отчёта по 8-K Item 2.02, поданной в дату отчёта.

    Используется только 8-K того же календарного дня (по дате приёма в Нью-Йорке):
    при расхождении дат событие уходит на ручную проверку (validate.py), а не
    исправляется молча.
    """
    out = earnings.copy()
    if filings.empty or out.empty:
        return out
    f = filings.assign(acc_date=filings["acceptance_datetime"].dt.normalize())
    f = f.sort_values("acceptance_datetime").drop_duplicates(["ticker", "acc_date"], keep="first")
    m = out.reset_index().merge(
        f[["ticker", "acc_date", "report_time"]].rename(columns={"acc_date": "report_date", "report_time": "rt_8k"}),
        on=["ticker", "report_date"], how="left",
    ).set_index("index")
    fill = (out["report_time"] == "unknown") & m["rt_8k"].notna() & (m["rt_8k"] != "unknown")
    out.loc[fill, "report_time"] = m.loc[fill, "rt_8k"]
    out.loc[fill, "report_time_source"] = "sec_8k"
    log.info("Время отчёта восстановлено по 8-K для %d событий", int(fill.sum()))
    return out


# --------------------------------------------------------------------------- сборка


def _filter_period(earn: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    return earn[(earn["report_date"] >= cfg.start_date) & (earn["report_date"] <= cfg.end_date)]


def load_earnings(cfg: Config, refresh=False, session=None) -> pd.DataFrame:
    raw_dir = cfg.path("raw")
    api_key = get_secret("ALPHAVANTAGE_API_KEY")
    if not api_key and "alphavantage" in cfg.sources["earnings"]:
        log.warning("ALPHAVANTAGE_API_KEY не задан: консенсус EPS будет только из yfinance (резерв)")
    av_blocked = False
    frames = []
    for t in cfg.tickers:
        got = None
        for src in cfg.sources["earnings"]:
            try:
                if src == "alphavantage":
                    cache_exists = (raw_dir / "alphavantage" / f"EARNINGS_{t}.json").exists()
                    if not api_key and not cache_exists:
                        continue
                    if av_blocked and not cache_exists:
                        continue
                    got = parse_alphavantage_earnings(
                        fetch_alphavantage_earnings(t, api_key or "", raw_dir, refresh, session), t
                    )
                elif src == "yfinance":
                    got = parse_yfinance_earnings(fetch_yfinance_earnings(t, raw_dir, refresh), t, cfg.report_time)
                if got is not None and not got.empty:
                    break
            except BurstLimitError as e:
                log.warning("%s: %s — повторы не помогли, тикер из резерва", t, e)
            except RateLimitError as e:
                log.warning("%s: %s — дневной лимит исчерпан; остальные тикеры из резерва, "
                            "повторный запуск download завтра докачает их из Alpha Vantage", t, e)
                av_blocked = True
            except Exception as e:  # noqa: BLE001 — один тикер не должен ронять загрузку
                log.warning("%s: источник %s не сработал: %s", t, src, e)
        if got is None or got.empty:
            log.error("%s: отчёты не загружены ни из одного источника", t)
            continue
        frames.append(_filter_period(got, cfg))
    return conform(pd.concat(frames), "earnings") if frames else empty("earnings")


def load_prices(cfg: Config, refresh=False, session=None) -> pd.DataFrame:
    raw_dir = cfg.path("raw")
    frames = []
    for sym in cfg.price_symbols:
        got = None
        for src in cfg.sources["prices"]:
            try:
                if src == "yfinance":
                    got = parse_yfinance_prices(
                        fetch_yfinance_prices(sym, cfg.price_start, cfg.price_end, raw_dir, refresh), sym
                    )
                elif src == "stooq":
                    got = parse_stooq_prices(fetch_stooq_prices(sym, raw_dir, refresh, session), sym)
                if got is not None and not got.empty:
                    break
            except Exception as e:  # noqa: BLE001
                log.warning("%s: цены из %s не загружены: %s", sym, src, e)
        if got is None or got.empty:
            log.error("%s: цены не загружены ни из одного источника", sym)
            continue
        got = got[(got["date"] >= cfg.price_start) & (got["date"] <= cfg.price_end)]
        frames.append(got)
    return conform(pd.concat(frames), "prices") if frames else empty("prices")


def load_sec(cfg: Config, refresh=False, session=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_dir = cfg.path("raw")
    limiter = RateLimiter(cfg.sources.get("sec_rate_limit_per_sec", 8))
    cik_map = fetch_sec_ticker_map(raw_dir, refresh, session, limiter)
    for t, cik in cfg.cik_overrides.items():
        if cik_map.get(t) not in (None, cik):
            log.info("%s: CIK из config.yaml (%d) вместо CIK из таблицы SEC (%d)", t, cik, cik_map[t])
        cik_map[t] = cik
    min_end = cfg.start_date - pd.Timedelta(days=550)  # база для роста г/г
    facts, filings = [], []
    for t in cfg.tickers:
        cik = cik_map.get(t)
        if cik is None:
            log.error("%s: CIK не найден в company_tickers.json", t)
            continue
        try:
            facts.append(parse_companyfacts(fetch_sec_companyfacts(cik, raw_dir, refresh, session, limiter), t, min_end))
            pages = fetch_sec_submissions(cik, raw_dir, refresh, session, limiter, since=min_end)
            filings.append(parse_submissions_8k(pages, t, cik, cfg.report_time))
        except Exception as e:  # noqa: BLE001
            log.error("%s: данные SEC не загружены: %s", t, e)
    f = conform(pd.concat(facts), "fundamentals") if facts else empty("fundamentals")
    k = conform(pd.concat(filings), "filings_8k") if filings else empty("filings_8k")
    k = k[k["filing_date"] >= min_end].reset_index(drop=True)
    return f, k


def download_all(cfg: Config, refresh=False, session=None) -> dict[str, pd.DataFrame]:
    """Загрузить всё, собрать таблицы по контрактам и записать в data/processed/."""
    earnings = load_earnings(cfg, refresh, session)
    prices = load_prices(cfg, refresh, session)
    try:
        fundamentals, filings = load_sec(cfg, refresh, session)
    except Exception as e:  # noqa: BLE001
        log.error("SEC EDGAR недоступен: %s", e)
        fundamentals, filings = empty("fundamentals"), empty("filings_8k")
    earnings = fill_report_time_from_8k(earnings, filings)
    tables = {"earnings": earnings, "prices": prices, "fundamentals": fundamentals, "filings_8k": filings}
    out = cfg.path("processed")
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        write_table(df, out / f"{name}.csv", name)
        log.info("%s: %d строк → %s", name, len(df), out / f"{name}.csv")
    return tables


def report_time_coverage(earnings: pd.DataFrame) -> pd.DataFrame:
    """Сколько событий с известным временем и из какого источника."""
    return (
        earnings.groupby(["source", "report_time_source", "report_time"]).size().rename("n").reset_index()
        if not earnings.empty
        else pd.DataFrame(columns=["source", "report_time_source", "report_time", "n"])
    )


__all__ = [
    "REPORT_TIMES", "DataSourceError", "RateLimitError", "BurstLimitError", "cached_get", "classify_timestamp",
    "normalize_report_time", "parse_alphavantage_earnings", "parse_yfinance_earnings",
    "parse_yfinance_prices", "parse_stooq_prices", "parse_companyfacts", "parse_submissions_8k",
    "parse_sec_ticker_map", "fill_report_time_from_8k", "download_all",
]
