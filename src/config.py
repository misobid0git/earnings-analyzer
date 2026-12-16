"""Загрузка и проверка config.yaml, чтение секретов из окружения / .env."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent


class ConfigError(ValueError):
    """Ошибка в config.yaml."""


@dataclass(frozen=True)
class Company:
    ticker: str
    sector: str
    etf: str
    cik: int | None = None   # явный CIK SEC, если таблица тикеров SEC даёт не тот (смена эмитента)


@dataclass(frozen=True)
class Config:
    start_date: pd.Timestamp
    end_date: pd.Timestamp
    price_start: pd.Timestamp
    price_end: pd.Timestamp
    benchmark: str
    companies: tuple[Company, ...]
    windows: dict
    validation: dict
    report_time: dict
    sources: dict
    paths: dict
    root: Path = field(default=ROOT)

    @property
    def tickers(self) -> list[str]:
        return [c.ticker for c in self.companies]

    @property
    def cik_overrides(self) -> dict[str, int]:
        return {c.ticker: c.cik for c in self.companies if c.cik is not None}

    @property
    def etfs(self) -> list[str]:
        return sorted({c.etf for c in self.companies})

    @property
    def price_symbols(self) -> list[str]:
        """Все символы, для которых нужны цены: акции, бенчмарк, отраслевые ETF."""
        return self.tickers + [self.benchmark] + [e for e in self.etfs if e != self.benchmark]

    def path(self, key: str) -> Path:
        p = Path(self.paths[key])
        return p if p.is_absolute() else self.root / p


def load_config(path: str | Path = ROOT / "config.yaml", root: Path | None = None) -> Config:
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return parse_config(raw, root=root or path.resolve().parent)


def parse_config(raw: dict, root: Path = ROOT) -> Config:
    try:
        sample = raw["sample"]
        companies = tuple(
            Company(
                ticker=str(c["ticker"]).upper(),
                sector=str(c["sector"]),
                etf=str(c["etf"]).upper(),
                cik=int(c["cik"]) if c.get("cik") is not None else None,
            )
            for c in raw["companies"]
        )
        cfg = Config(
            start_date=pd.Timestamp(sample["start_date"]),
            end_date=pd.Timestamp(sample["end_date"]),
            price_start=pd.Timestamp(sample["price_start"]),
            price_end=pd.Timestamp(sample["price_end"]),
            benchmark=str(raw["benchmark"]).upper(),
            companies=companies,
            windows=dict(raw["windows"]),
            validation=dict(raw["validation"]),
            report_time=dict(raw["report_time"]),
            sources=dict(raw["sources"]),
            paths=dict(raw["paths"]),
            root=Path(root),
        )
    except KeyError as e:
        raise ConfigError(f"В config.yaml нет обязательного ключа: {e}") from e

    tickers = cfg.tickers
    if len(tickers) != len(set(tickers)):
        dup = sorted({t for t in tickers if tickers.count(t) > 1})
        raise ConfigError(f"Тикеры повторяются в config.yaml: {dup}")
    if not cfg.start_date < cfg.end_date:
        raise ConfigError("sample.start_date должен быть раньше end_date")
    if not (cfg.price_start < cfg.start_date and cfg.price_end > cfg.end_date):
        raise ConfigError("Период цен должен с запасом покрывать период событий")
    if not companies:
        raise ConfigError("Список companies пуст")
    return cfg


def load_dotenv(path: Path = ROOT / ".env") -> None:
    """Минимальный загрузчик .env (KEY=VALUE), не перезаписывает уже заданные переменные."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def get_secret(name: str) -> str | None:
    """Секрет из переменной окружения (после загрузки .env). Никогда не логируется."""
    load_dotenv()
    value = os.environ.get(name, "").strip()
    return value or None
