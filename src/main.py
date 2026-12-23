"""Точка входа: python -m src.main <команда>.

Команды этапа 1:
  download [--refresh]     загрузить данные (кэш в data/raw/) → data/processed/*.csv
  validate [--source S]    проверить данные (S = processed | snapshot) → data_quality_report.csv
  snapshot                 проверить и заморозить data/processed/ → data/snapshot/ (в git)
  check-av TICKER          показать, какие поля реально отдаёт Alpha Vantage EARNINGS

Команды этапа 2:
  event-study [--source S] день 0, market model, AR/CAR, тесты значимости → output/*.csv
                           (S = snapshot по умолчанию | processed)

Команды этапа 3:
  report [--source S]      event study + сюрприз и рост (XBRL) + группы + регрессия →
                           output/report.md, figures/, cases/ (карточки «парадоксов»), *.csv
                           + этап 4: placebo, перестановочный тест, устойчивость (placebo.csv,
                           permutation.csv, robustness.csv; --skip-checks — без этапа 4)
  case TICKER DATE         карточка одного события (DATE — дата отчёта, ГГГГ-ММ-ДД)

Ручная сверка (ТЗ 5.2, docs/manual_check.md):
  manual-check make [--force]   20 случайных событий → data/manual_check.csv (шаблон для заполнения)
  manual-check make --xlsx F    то же + книга Excel по 5 событий на участника
  manual-check report [--file F] сверить заполненный файл → output/manual_check_result.csv

Этап 4:
  headline [--write]       ключевые числа результата; --write сохраняет их в tests/expected/headline.json
                           (регрессионные тесты сверяют с этим файлом)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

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


def align_earnings_dates(tables: dict, cfg) -> None:
    """Даты отчётов, расходящиеся с 8-K на ≤ validation.max_date_mismatch_days, — из 8-K (на месте, в tables).
    Дальше все модули (события, характеристики, проверки) видят одну и ту же дату."""
    from .events import align_report_dates_to_8k

    tables["earnings"] = align_report_dates_to_8k(
        tables["earnings"], tables["filings_8k"], int(cfg.validation["max_date_mismatch_days"]),
        cfg.events.get("time_conflict_rule", "sec_8k"))


def run_event_study(tables: dict, cfg) -> dict:
    """Проверка данных → события → AR/CAR → тесты. Без прохождения проверок расчёт не идёт."""
    from .events import build_events
    from .metrics import event_study
    from .stats import car_tests
    from .validate import assert_ok, run_all

    assert_ok(run_all(tables, cfg))
    align_earnings_dates(tables, cfg)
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


def run_analysis(tables: dict, cfg) -> dict:
    """Этап 3 целиком: event study → характеристики → группы → тесты → регрессия → «парадоксы»."""
    from .fundamentals import build_features, surprise_checks
    from .reporting import analysis_table, group_table, paradox_events
    from .stats import car_paths, consensus_accuracy, group_tests, run_regressions

    res = run_event_study(tables, cfg)
    a = cfg.analysis
    from .eps_audit import eps_audit, price_action_jumps, quality_rows, ticker_summary
    from .events import confounding_8k

    feats = build_features(res["events"], tables["earnings"], tables["fundamentals"], tables["prices"], cfg)
    table = analysis_table(feats, res["events"], res["car"], res["abnormal_returns"], cfg)
    audit = eps_audit(feats, tables["fundamentals"], cfg)
    conf = confounding_8k(res["events"], tables["filings_8k"], a.get("confounding_items", []),
                          tuple(a.get("confounding_window_days", (-1, 3))))
    table = (table.merge(audit[["event_id", "basis_flag"]], on="event_id", how="left")
             .merge(conf, on="event_id", how="left"))
    table["basis_flag"] = table["basis_flag"].fillna(False).astype(bool)
    table["confounded_8k"] = table["confounded_8k"].fillna(False).astype(bool)
    audit_t = ticker_summary(audit, cfg)
    groups = group_table(table, int(a["surprise_groups"]))
    days = tuple(int(x) for x in a["path_days"])
    res.update({
        "features": feats,
        "earnings_sources": sorted(tables["earnings"]["source"].unique()),
        "surprise_checks": pd.concat([surprise_checks(feats, cfg), quality_rows(audit, audit_t)], ignore_index=True),
        "eps_audit": audit,
        "eps_audit_tickers": audit_t,
        "price_actions": price_action_jumps(tables["prices"], cfg),
        "confounding": conf,
        "table": table,
        "groups": groups,
        "group_tests": group_tests(res["car"], groups, res["events"]),
        "car_paths": car_paths(res["abnormal_returns"], groups, days, res["events"]),
        "regression": run_regressions(table, tuple(float(x) for x in a["winsorize"]), bool(a["quarter_fe"])),
        "paradox": paradox_events(table, cfg),
        "consensus_accuracy": consensus_accuracy(table, {c.ticker: c.sector for c in cfg.companies}),
    })
    return res


def cmd_report(cfg, args) -> int:
    from .reporting import (build_report, plot_bootstrap, plot_car_by_group, plot_permutation, plot_placebo,
                            plot_surp_vs_car, regression_md, write_cases)
    from .robustness import run_robustness
    from .validate import DataValidationError

    tables = _load_tables(cfg, args.source)
    try:
        res = run_analysis(tables, cfg)
    except DataValidationError as e:
        print(e, file=sys.stderr)
        return 1
    rob = None if args.skip_checks else run_robustness(res, tables, cfg)
    out = cfg.path("output")
    out.mkdir(parents=True, exist_ok=True)
    for name in ("events", "estimation", "abnormal_returns", "car", "car_tests",
                 "features", "group_tests", "car_paths", "regression", "consensus_accuracy"):
        write_table(res[name], out / f"{name}.csv", name)
    write_table(res["surprise_checks"], out / "surprise_checks.csv", "data_quality_report")
    write_table(res["eps_audit"], out / "eps_audit.csv", "eps_audit")
    res["eps_audit_tickers"].to_csv(out / "eps_audit_tickers.csv", index=False)
    res["price_actions"].to_csv(out / "price_actions.csv", index=False)
    model = cfg.analysis["model"]
    winsor = tuple(float(x) for x in cfg.analysis["winsorize"])
    plot_car_by_group(res["car_paths"], model, out / "figures" / "car_by_group.png")
    plot_surp_vs_car(res["table"], res["groups"], out / "figures" / "surp_vs_car.png", winsor)
    cases = write_cases(res["table"], res["abnormal_returns"], res["paradox"]["event_id"], out / "cases", cfg)
    if rob is not None:
        for name in ("placebo", "permutation", "robustness", "bootstrap", "excess_surprise"):
            write_table(rob[name], out / f"{name}.csv", name)
        plot_placebo(rob["placebo_car"], rob["placebo_events"], res["car"], res["events"], model,
                     out / "figures" / "placebo_vs_events.png")
        b1 = rob["permutation"].set_index("statistic").loc["b1_full"]
        plot_permutation(rob["perm_b1"], float(b1["real"]), float(b1["p_value"]), out / "figures" / "permutation_b1.png")
        plot_bootstrap(rob["boot_draws"], rob["bootstrap"], out / "figures" / "bootstrap.png")
    from .provenance import provenance

    res["provenance"] = provenance(cfg)
    (out / "run_manifest.json").write_text(json.dumps(res["provenance"], indent=2, ensure_ascii=False) + "\n",
                                           encoding="utf-8")
    report = build_report(res, cfg, out, rob)
    print(regression_md(res["regression"]))
    if rob is not None:
        from .reporting import placebo_md, robustness_md

        print("\nPlacebo:\n" + placebo_md(rob["placebo"]))
        print(f"Критерий placebo (ТЗ 7): {'выполнен' if rob['placebo_passed'] else 'НЕ выполнен'}")
        print("\nУстойчивость:\n" + robustness_md(rob["robustness"]))
    print(f"\nКарточек «парадоксов»: {len(cases)} (output/cases/)")
    print(f"Отчёт: {report}")
    if args.publish:
        from .publish import PublishError, publish_results

        if args.skip_checks:
            print("--publish нельзя с --skip-checks: итог должен включать проверки метода", file=sys.stderr)
            return 1
        try:
            copied = publish_results(out, cfg.path("results"), args.source)
        except PublishError as e:
            print(e, file=sys.stderr)
            return 1
        print(f"Опубликовано в {cfg.path('results')}: {len(copied)} файлов. Закоммитьте папку.")
    return 0


def cmd_case(cfg, args) -> int:
    from .reporting import write_cases
    from .validate import DataValidationError

    tables = _load_tables(cfg, args.source)
    try:
        res = run_analysis(tables, cfg)
    except DataValidationError as e:
        print(e, file=sys.stderr)
        return 1
    eid = f"{args.ticker.upper()}_{args.date}"
    try:
        (path,) = write_cases(res["table"], res["abnormal_returns"], [eid], cfg.path("output") / "cases", cfg)
    except KeyError as e:
        print(e.args[0], file=sys.stderr)
        return 2
    print(path.read_text(encoding="utf-8"))
    print(f"Карточка: {path}")
    return 0


def cmd_headline(cfg, args) -> int:
    from .headline import EXPECTED, compute_headline, write_expected
    from .robustness import run_robustness
    from .validate import DataValidationError

    tables = _load_tables(cfg, "snapshot")
    try:
        res = run_analysis(tables, cfg)
    except DataValidationError as e:
        print(e, file=sys.stderr)
        return 1
    h = compute_headline(res, run_robustness(res, tables, cfg), cfg)
    print(json.dumps(h, indent=2, ensure_ascii=False))
    if args.write:
        write_expected(h)
        print(f"Записано: {EXPECTED}. Проверьте diff перед коммитом: каждое изменение числа надо объяснить.")
    return 0


def cmd_manual_check(cfg, args) -> int:
    from .events import build_events
    from .manual_check import (ManualCheckError, check_filled, is_filled, make_template, read_filled,
                               summarize, write_template, write_template_xlsx)

    path = cfg.path("manual_check")
    if args.action == "make":
        if path.exists() and not args.force:
            try:
                started = int(is_filled(read_filled(path)).sum())
            except ManualCheckError:
                started = -1
            if started != 0:
                print(f"{path} уже заполняется (строк с данными: {started if started > 0 else '?'}). "
                      "Перезаписать: manual-check make --force", file=sys.stderr)
                return 1
        tables = _load_tables(cfg, args.source)
        align_earnings_dates(tables, cfg)
        events = build_events(tables["earnings"], tables["filings_8k"], tables["prices"], cfg)
        t = make_template(events, tables["earnings"], tables["filings_8k"], cfg)
        write_template(t, path)
        if args.xlsx:
            write_template_xlsx(t, Path(args.xlsx), int(cfg.manual_check["per_person"]))
            print(f"Книга Excel: {args.xlsx}")
        print(t[["event_id", "report_time", "eps_reported", "eps_estimated", "earnings_source"]].to_string(index=False))
        print(f"\nШаблон: {path} ({len(t)} событий). Как заполнять: docs/manual_check.md")
        return 0
    if args.file:
        path = Path(args.file)
    try:
        res = check_filled(read_filled(path), cfg)
    except ManualCheckError as e:
        print(e, file=sys.stderr)
        return 1
    out = cfg.path("output") / "manual_check_result.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_table(res, out, "manual_check_result")
    print(summarize(res))
    print(f"\nТаблица: {out}")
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

    r = sub.add_parser("report", help="этап 3: сюрприз, группы, регрессия, отчёт и карточки")
    r.add_argument("--source", choices=["snapshot", "processed"], default="snapshot")
    r.add_argument("--skip-checks", action="store_true", help="без этапа 4 (placebo, перестановки, устойчивость)")
    r.add_argument("--publish", action="store_true",
                   help="скопировать итог в docs/results/ (в git); только со снимка и с чистого дерева git")
    r.set_defaults(func=cmd_report)

    h = sub.add_parser("headline", help="ключевые числа результата (для регрессионных тестов)")
    h.add_argument("--write", action="store_true", help="сохранить в tests/expected/headline.json")
    h.set_defaults(func=cmd_headline)

    c = sub.add_parser("case", help="карточка одного события, например: case NVDA 2024-08-28")
    c.add_argument("ticker")
    c.add_argument("date", help="дата отчёта ГГГГ-ММ-ДД")
    c.add_argument("--source", choices=["snapshot", "processed"], default="snapshot")
    c.set_defaults(func=cmd_case)

    m = sub.add_parser("manual-check", help="ручная сверка 20 событий с пресс-релизами (ТЗ 5.2)")
    m.add_argument("action", choices=["make", "report"], help="make — шаблон, report — сверить заполненный")
    m.add_argument("--force", action="store_true", help="make: перезаписать уже начатый файл")
    m.add_argument("--xlsx", help="make: ещё и книга Excel по листам на участника (путь к .xlsx)")
    m.add_argument("--file", help="report: заполненный файл .csv или .xlsx (по умолчанию data/manual_check.csv)")
    m.add_argument("--source", choices=["snapshot", "processed"], default="snapshot")
    m.set_defaults(func=cmd_manual_check)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    setup_logging(cfg.path("output"), args.verbose)
    return args.func(cfg, args)


if __name__ == "__main__":
    raise SystemExit(main())
