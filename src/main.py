"""Точка входа: python -m src.main <команда>.

Команды этапа 1:
  download [--refresh]     загрузить данные (кэш в data/raw/) → data/processed/*.csv
  validate [--source S]    проверить данные (S = processed | snapshot) → data_quality_report.csv
  snapshot                 проверить и заморозить data/processed/ → data/snapshot/ (в git)
  check-av TICKER          показать, какие поля реально отдаёт Alpha Vantage EARNINGS

Команды этапа 2:
  event-study [--source S] день 0, market model, AR/CAR, тесты значимости → output/*.csv
                           (S = snapshot по умолчанию | processed)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .config import ROOT, get_secret, load_config
from .schemas import read_table, write_table

log = logging.getLogger("earnings_analyzer")

TABLES = ("earnings", "prices", "fundamentals", "filings_8k")


def setup_logging(output_dir: Path, verbose: bool) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fmt = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
    handlers = [logging.StreamHandler(sys.stderr), logging.FileHandler(output_dir / "run.log", encoding="utf-8")]
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO, format=fmt, handlers=handlers, force=True)
    for noisy in ("urllib3", "yfinance", "peewee"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _load_tables(cfg, source: str) -> dict:
    if source == "snapshot":
        from .snapshot import load_snapshot

        return load_snapshot(cfg.path("snapshot"))
    d = cfg.path("processed")
    missing = [t for t in TABLES if not (d / f"{t}.csv").exists()]
    if missing:
        raise SystemExit(f"Нет таблиц {missing} в {d}. Сначала: python -m src.main download")
    return {t: read_table(d / f"{t}.csv", t) for t in TABLES}


def cmd_download(cfg, args) -> int:
    from .data import download_all, report_time_coverage

    tables = download_all(cfg, refresh=args.refresh)
    print(report_time_coverage(tables["earnings"]).to_string(index=False))
    return 0


def cmd_validate(cfg, args) -> int:
    from .validate import DataValidationError, assert_ok, run_all, summarize

    tables = _load_tables(cfg, args.source)
    report = run_all(tables, cfg)
    out = cfg.path("output") / "data_quality_report.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_table(report, out, "data_quality_report")
    print(summarize(report))
    print(f"Отчёт: {out}")
    try:
        assert_ok(report)
    except DataValidationError as e:
        print(e, file=sys.stderr)
        return 1
    return 0


def cmd_snapshot(cfg, args) -> int:
    from .snapshot import make_snapshot
    from .validate import DataValidationError, assert_ok, run_all

    tables = _load_tables(cfg, "processed")
    report = run_all(tables, cfg)
    try:
        assert_ok(report)
    except DataValidationError as e:
        print(e, file=sys.stderr)
        print("Снимок не создан: сначала исправьте ошибки данных.", file=sys.stderr)
        return 1
    manifest = make_snapshot(tables, cfg.path("snapshot"), note=args.note)
    write_table(report, cfg.path("snapshot") / "data_quality_report.csv", "data_quality_report")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


def cmd_check_av(cfg, args) -> int:
    """Скачать (или взять из кэша) EARNINGS для одного тикера и показать поля."""
    from .data import fetch_alphavantage_earnings

    key = get_secret("ALPHAVANTAGE_API_KEY")
    cache = cfg.path("raw") / "alphavantage" / f"EARNINGS_{args.ticker.upper()}.json"
    if not key and not cache.exists():
        print("Нужен ALPHAVANTAGE_API_KEY в .env (см. README).", file=sys.stderr)
        return 2
    payload = fetch_alphavantage_earnings(args.ticker.upper(), key or "", cfg.path("raw"))
    q = payload.get("quarterlyEarnings", [])
    fields = sorted({k for row in q for k in row})
    print(f"Кварталов: {len(q)}; поля: {fields}")
    print("reportTime есть" if "reportTime" in fields else "reportTime НЕТ — время берётся из 8-K (SEC)")
    if q:
        print(json.dumps(q[0], indent=2))
    return 0


def run_event_study(tables: dict, cfg) -> dict:
    """Проверка данных → события → AR/CAR → тесты. Без прохождения проверок расчёт не идёт."""
    from .events import build_events
    from .metrics import event_study
    from .stats import car_tests
    from .validate import assert_ok, run_all

    assert_ok(run_all(tables, cfg))
    events = build_events(tables["earnings"], tables["filings_8k"], tables["prices"], cfg)
    res = event_study(events, tables["prices"], cfg)
    res["car_tests"] = car_tests(res["car"], res["events"])
    return res


def cmd_event_study(cfg, args) -> int:
    from .metrics import exclusion_summary
    from .stats import format_tests
    from .validate import DataValidationError

    tables = _load_tables(cfg, args.source)
    try:
        res = run_event_study(tables, cfg)
    except DataValidationError as e:
        print(e, file=sys.stderr)
        return 1
    out = cfg.path("output")
    out.mkdir(parents=True, exist_ok=True)
    for name in ("events", "estimation", "abnormal_returns", "car", "car_tests"):
        write_table(res[name], out / f"{name}.csv", name)
    print("События:")
    print(exclusion_summary(res["events"]).to_string(index=False))
    conf = res["events"][res["events"]["time_check_8k"] == "conflict"]
    if len(conf):
        print(f"Время отчёта расходилось с 8-K: {len(conf)} ({', '.join(conf['event_id'])})")
    print()
    print(format_tests(res["car_tests"]))
    print(f"\nТаблицы: {out}/events.csv, estimation.csv, abnormal_returns.csv, car.csv, car_tests.csv")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m src.main", description="Earnings Analyzer")
    p.add_argument("--config", default=str(ROOT / "config.yaml"))
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("download", help="загрузить данные из API (с кэшем)")
    d.add_argument("--refresh", action="store_true", help="игнорировать кэш data/raw/")
    d.set_defaults(func=cmd_download)

    v = sub.add_parser("validate", help="проверить данные")
    v.add_argument("--source", choices=["processed", "snapshot"], default="processed")
    v.set_defaults(func=cmd_validate)

    s = sub.add_parser("snapshot", help="заморозить проверенные данные в data/snapshot/")
    s.add_argument("--note", default="", help="комментарий в manifest.json")
    s.set_defaults(func=cmd_snapshot)

    c = sub.add_parser("check-av", help="какие поля отдаёт Alpha Vantage EARNINGS")
    c.add_argument("ticker")
    c.set_defaults(func=cmd_check_av)

    es = sub.add_parser("event-study", help="день 0, AR/CAR и тесты значимости")
    es.add_argument("--source", choices=["snapshot", "processed"], default="snapshot")
    es.set_defaults(func=cmd_event_study)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    setup_logging(cfg.path("output"), args.verbose)
    return args.func(cfg, args)


if __name__ == "__main__":
    raise SystemExit(main())
