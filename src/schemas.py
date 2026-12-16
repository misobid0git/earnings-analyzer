"""Контракты данных: колонки и типы каждой таблицы, которой обмениваются модули.

Каждый модуль отдаёт таблицу ровно с этими колонками в этом порядке.
Типы: str, date (datetime64 без времени), datetime (datetime64 с временем, NY),
float, int, bool.
"""

from __future__ import annotations

import pandas as pd

REPORT_TIMES = ("pre-market", "intraday", "post-market", "unknown")

CONTRACTS: dict[str, dict[str, str]] = {
    # Квартальные отчёты: даты, EPS факт и консенсус, время публикации.
    "earnings": {
        "ticker": "str",
        "fiscal_date_ending": "date",
        "report_date": "date",
        "report_time": "str",          # одно из REPORT_TIMES
        "report_time_source": "str",   # alphavantage | yfinance | sec_8k | none
        "eps_reported": "float",
        "eps_estimated": "float",
        "eps_surprise": "float",
        "eps_surprise_pct": "float",
        "source": "str",               # alphavantage | yfinance
    },
    # Дневные цены акций, бенчмарка и отраслевых ETF.
    "prices": {
        "date": "date",
        "ticker": "str",
        "close": "float",
        "adj_close": "float",          # с учётом дивидендов и сплитов
        "volume": "float",
        "source": "str",               # yfinance | stooq
    },
    # Сырые факты XBRL из SEC companyfacts (длинный формат; кварталы считаются на этапе 3).
    "fundamentals": {
        "ticker": "str",
        "cik": "int",
        "concept": "str",              # revenue | net_income | eps_diluted
        "tag": "str",                  # исходный тег us-gaap
        "unit": "str",
        "start": "date",               # пусто для мгновенных величин
        "end": "date",
        "val": "float",
        "fy": "float",
        "fp": "str",
        "form": "str",
        "filed": "date",
        "accn": "str",
    },
    # Формы 8-K с Item 2.02 (Results of Operations) — сверка даты и времени отчёта.
    "filings_8k": {
        "ticker": "str",
        "cik": "int",
        "accession": "str",
        "filing_date": "date",
        "acceptance_datetime": "datetime",   # время приёма SEC, переведено из UTC в America/New_York, без tz
        "items": "str",
        "report_time": "str",
    },
    # Итог проверок данных.
    "data_quality_report": {
        "check": "str",
        "table": "str",
        "severity": "str",             # error | warning | info
        "ticker": "str",
        "key": "str",
        "detail": "str",
    },
}


class ContractError(ValueError):
    """Таблица не соответствует контракту."""


def empty(table: str) -> pd.DataFrame:
    return conform(pd.DataFrame({c: [] for c in CONTRACTS[table]}), table)


def conform(df: pd.DataFrame, table: str) -> pd.DataFrame:
    """Привести таблицу к контракту: порядок колонок и типы. Лишние колонки отбрасываются."""
    spec = CONTRACTS[table]
    missing = [c for c in spec if c not in df.columns]
    if missing:
        raise ContractError(f"{table}: нет колонок {missing}")
    out = df.loc[:, list(spec)].copy()
    for col, kind in spec.items():
        s = out[col]
        if kind == "str":
            out[col] = s.astype("object").where(s.notna(), None)
            out[col] = out[col].map(lambda v: None if v is None else str(v)).astype("object")
        elif kind == "date":
            out[col] = pd.to_datetime(s, errors="coerce").dt.normalize().astype("datetime64[ns]")
        elif kind == "datetime":
            out[col] = pd.to_datetime(s, errors="coerce").astype("datetime64[ns]")
        elif kind == "float":
            out[col] = pd.to_numeric(s, errors="coerce").astype("float64")
        elif kind == "int":
            out[col] = pd.to_numeric(s, errors="raise").astype("int64")
        elif kind == "bool":
            out[col] = s.astype(bool)
        else:  # pragma: no cover
            raise ContractError(f"Неизвестный тип {kind}")
    return out.reset_index(drop=True)


def check_contract(df: pd.DataFrame, table: str) -> None:
    """Проверить, что таблица уже в формате контракта (без приведения)."""
    spec = CONTRACTS[table]
    if list(df.columns) != list(spec):
        raise ContractError(f"{table}: колонки {list(df.columns)}, ожидалось {list(spec)}")
    for col, kind in spec.items():
        dt = df[col].dtype
        ok = {
            "str": dt == object or pd.api.types.is_string_dtype(dt),
            "date": pd.api.types.is_datetime64_dtype(dt),
            "datetime": pd.api.types.is_datetime64_dtype(dt),
            "float": pd.api.types.is_float_dtype(dt),
            "int": pd.api.types.is_integer_dtype(dt),
            "bool": pd.api.types.is_bool_dtype(dt),
        }[kind]
        if not ok:
            raise ContractError(f"{table}.{col}: тип {dt}, ожидался {kind}")


def read_table(path, table: str) -> pd.DataFrame:
    """Прочитать CSV и привести к контракту."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    return conform(df, table)


def write_table(df: pd.DataFrame, path, table: str) -> None:
    check_contract(df, table)
    out = df.copy()
    for col, kind in CONTRACTS[table].items():
        if kind == "date":
            out[col] = out[col].dt.strftime("%Y-%m-%d")
        elif kind == "datetime":
            out[col] = out[col].dt.strftime("%Y-%m-%d %H:%M:%S")
    out.to_csv(path, index=False, float_format="%.10g", lineterminator="\n")
