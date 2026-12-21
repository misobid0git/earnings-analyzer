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
    # Таблица событий (этап 2, events.py): день 0 и статус события.
    "events": {
        "event_id": "str",             # TICKER_YYYY-MM-DD (дата отчёта)
        "ticker": "str",
        "fiscal_date_ending": "date",
        "report_date": "date",
        "report_time": "str",          # итоговое время после сверки с 8-K
        "report_time_source": "str",   # alphavantage | yfinance | sec_8k | none
        "time_check_8k": "str",        # match | conflict | no_8k | unknown
        "day0": "date",                # первый торговый день, когда рынок мог отреагировать
        "main_start": "int",           # основное окно события: [0;+1], при неизвестном времени [-1;+1]
        "main_end": "int",
        "status": "str",               # ok | excluded
        "exclusion_reason": "str",     # пусто, если ok
    },
    # Оценка модели нормальной доходности на оценочном окне (этап 2, metrics.py).
    "estimation": {
        "event_id": "str",
        "ticker": "str",
        "model": "str",                # market_model | market_adjusted
        "alpha": "float",
        "beta": "float",
        "sigma": "float",              # ст. отклонение остатков (market model: SSE/(T-2))
        "n_obs": "int",
        "r2": "float",
        "est_first": "date",
        "est_last": "date",
        "mkt_mean": "float",           # средняя доходность рынка на оценочном окне
        "mkt_ss": "float",             # сумма квадратов отклонений доходности рынка
    },
    # Аномальные доходности по дням (этап 2, metrics.py).
    "abnormal_returns": {
        "event_id": "str",
        "ticker": "str",
        "model": "str",
        "rel_day": "int",              # торговый день относительно дня 0
        "date": "date",
        "ret": "float",
        "mkt_ret": "float",
        "expected_ret": "float",
        "ar": "float",
    },
    # Накопленные аномальные доходности по окнам (этап 2, metrics.py).
    "car": {
        "event_id": "str",
        "ticker": "str",
        "model": "str",
        "window": "str",               # имя окна из config.yaml (event_main, ...) или main
        "start": "int",
        "end": "int",
        "car": "float",
        "car_sd": "float",             # ст. отклонение ошибки прогноза CAR (для BMP)
        "scar": "float",               # стандартизованный CAR = car / car_sd
        "n_days": "int",               # дней с данными в окне
    },
    # Тесты значимости среднего CAR (этап 2, stats.py).
    "car_tests": {
        "model": "str",
        "window": "str",
        "start": "int",
        "end": "int",
        "n": "int",
        "mean": "float",
        "median": "float",
        "sd": "float",
        "t_stat": "float",
        "p_t": "float",
        "share_pos": "float",
        "p_sign": "float",
        "p_wilcoxon": "float",
        "bmp_t": "float",
        "p_bmp": "float",
    },
    # Характеристики отчёта по событиям (этап 3, fundamentals.py, ТЗ 2.4).
    "features": {
        "event_id": "str",
        "ticker": "str",
        "report_date": "date",
        "day0": "date",
        "period_end": "date",          # конец отчётного квартала (по XBRL)
        "period_source": "str",        # fiscal_date_ending | inferred | none
        "eps_reported": "float",
        "eps_estimated": "float",
        "eps_prev_year": "float",      # EPS того же квартала год назад (тот же источник), для SUE
        "eps_surprise_pct": "float",   # surprisePercentage источника, только для карточек
        "price_m2": "float",           # цена закрытия в день −2
        "surp": "float",               # (EPS − консенсус) / P(−2)
        "sue": "float",                # (EPS_q − EPS_{q−4}) / P(−2)
        "surprise": "float",           # SURP, без консенсуса — SUE
        "surprise_source": "str",      # consensus | sue | none
        "consensus_excluded": "str",   # причина исключения консенсуса (config.yaml) или пусто
        "beat_miss": "str",            # beat | meet | miss | none (по консенсусу)
        "rev": "float",
        "rev_prev": "float",           # выручка того же квартала год назад
        "rev_tag": "str",
        "ni": "float",
        "ni_prev": "float",
        "ni_tag": "str",
        "rev_filed": "date",           # когда SEC впервые получила цифру (point-in-time, п. 1 замечаний)
        "rev_prev_filed": "date",      # ≤ report_date: рынок видел q−4 в день отчёта
        "ni_filed": "date",
        "ni_prev_filed": "date",
        "rev_growth": "float",
        "ni_growth": "float",
        "ni_growth_flag": "str",       # ok | small_base | missing
        "margin": "float",
        "margin_prev": "float",
        "margin_change": "float",      # в долях (0.01 = 1 п.п.)
    },
    # Сверка EPS источника с GAAP EPS из XBRL (п. 2–4 замечаний, eps_audit.py).
    "eps_audit": {
        "event_id": "str",
        "ticker": "str",
        "report_date": "date",
        "eps_reported": "float",       # после поправки масштаба (surprise.eps_scale)
        "eps_estimated": "float",
        "gaap_eps": "float",           # GAAP diluted EPS из XBRL, как опубликовано
        "split_factor": "float",       # во сколько раз выросло число акций после отчёта (сплиты)
        "gaap_eps_adj": "float",       # gaap_eps / split_factor — в текущем числе акций, как у источника
        "gaap_derived_q4": "bool",     # Q4 = год − три квартала (приближённо)
        "ratio_to_gaap": "float",      # eps_reported / gaap_eps_adj (|GAAP| ≥ 0,05)
        "reported_is_gaap": "bool",    # источник отдал GAAP EPS (совпадение до eps_check.gaap_match_abs)
        "far_from_consensus": "bool",  # |EPS − консенсус| > eps_check.basis_gap_share · |консенсус|
        "basis_flag": "bool",          # reported_is_gaap и far_from_consensus: база GAAP/adjusted под вопросом
        "consensus_excluded": "str",
    },
    # Тесты среднего CAR по группам событий (этап 3, stats.py).
    "group_tests": {
        "grouping": "str",             # surprise_tercile | beat_miss
        "group": "str",                # low | mid | high | high_minus_low | beat | miss | beat_minus_miss ...
        "model": "str",
        "window": "str",
        "n": "int",
        "mean": "float",
        "median": "float",
        "sd": "float",
        "t_stat": "float",
        "p_t": "float",
        "share_pos": "float",
        "p_sign": "float",
        "p_wilcoxon": "float",
        "bmp_t": "float",
        "p_bmp": "float",
    },
    # Средний накопленный AR по дням для групп (этап 3, кривые CAR).
    "car_paths": {
        "grouping": "str",
        "group": "str",
        "model": "str",
        "rel_day": "int",
        "n": "int",
        "mean_car": "float",           # средний Σ AR от первого дня кривой до rel_day
        "se": "float",
    },
    # Регрессии CAR на характеристики отчёта (этап 3, stats.py, ТЗ 2.6).
    "regression": {
        "spec": "str",                 # fe_only | surp | growth | full
        "term": "str",
        "coef": "float",
        "se": "float",                 # кластеризована по неделе отчёта
        "t_stat": "float",
        "p_value": "float",
        "n": "int",
        "n_clusters": "int",
        "r2": "float",
        "r2_adj": "float",
    },
    # Placebo: CAR основного окна на случайных датах без отчётов против настоящих событий (этап 4, ТЗ 5.3).
    "placebo": {
        "sample": "str",               # placebo | events
        "model": "str",                # market_model | market_adjusted | sector_model
        "n": "int",
        "mean": "float",
        "sd": "float",
        "t_stat": "float",
        "p_t": "float",
        "share_sig": "float",          # доля |SCAR| > 1,96 (без эффекта ≈ 5%)
        "mean_abs": "float",           # средний |CAR|
    },
    # Перестановочный тест (этап 4, ТЗ 5.3).
    "permutation": {
        "statistic": "str",            # b1_full | high_minus_low
        "real": "float",
        "perm_mean": "float",
        "perm_sd": "float",
        "perm_q025": "float",
        "perm_q975": "float",
        "n_perm": "int",
        "n_extreme": "int",            # перестановок с |stat*| ≥ |stat|
        "p_value": "float",            # (1 + n_extreme) / (1 + n_perm)
    },
    # Точность консенсуса аналитиков (замечание преподавателя, декабрь 2026; stats.consensus_accuracy).
    "consensus_accuracy": {
        "level": "str",                # all | sector | ticker
        "key": "str",                  # all / название сектора / тикер
        "n": "int",                    # событий с консенсусом
        "share_beat": "float",
        "share_miss": "float",
        "median_surprise_pct": "float",
        "mean_surp": "float",          # средний SURP, доля цены (смещение консенсуса)
        "mean_abs_surp": "float",      # средний |SURP| (неточность консенсуса)
        "t_bias": "float",
        "p_bias": "float",
    },
    # Сюрприз сверх обычного для компании (excess.excess_analysis).
    "excess_surprise": {
        "analysis": "str",             # terciles | regression
        "spec": "str",                 # surp | surp_excess (трети); surp | excess | decomposition (регрессия)
        "term": "str",                 # high_minus_low | surp | surp_excess | surp_typical
        "coef": "float",               # разница CAR третей или коэффициент
        "t_stat": "float",             # Уэлч (трети) или кластеры по неделе (регрессия)
        "p_value": "float",
        "ci_low": "float",             # 95% ДИ, бутстрап компаний целиком
        "ci_high": "float",
        "r2": "float",
        "n": "int",
    },
    # Бутстрап (замечание преподавателя, декабрь 2026): ДИ трёх главных чисел.
    "bootstrap": {
        "statistic": "str",            # mean_car | high_minus_low | b1_full
        "scheme": "str",               # event (события независимо) | firm (компании целиком)
        "real": "float",
        "boot_mean": "float",
        "boot_se": "float",            # ст. отклонение бутстрап-распределения = бутстрап-ошибка
        "ci_low": "float",             # 2,5% перцентиль
        "ci_high": "float",            # 97,5% перцентиль
        "n_boot": "int",
        "p_value": "float",            # 2·min(доля ≤ 0, доля ≥ 0), с поправкой (1 + k) / (1 + n)
        "significant": "bool",         # 0 вне 95% ДИ
    },
    # Проверки устойчивости: разница третей и b₁ в вариантах расчёта (этап 4, ТЗ 5.3).
    "robustness": {
        "variant": "str",
        "model": "str",
        "window": "str",               # main | event_wide
        "surprise": "str",             # surprise (SURP, без консенсуса SUE) | sue
        "sample": "str",               # all | consensus_only | … | no_basis_flag | no_confounded_8k
        "winsor": "bool",
        "cluster": "str",              # кластеры ошибок: week | firm | firm_week (п. 9 замечаний)
        "n_events": "int",
        "mean_high": "float",
        "mean_low": "float",
        "diff": "float",               # верхняя − нижняя треть
        "t_diff": "float",
        "p_diff": "float",
        "n_reg": "int",
        "b1": "float",                 # коэффициент при сюрпризе, полная регрессия
        "t_b1": "float",
        "p_b1": "float",
        "robust": "bool",              # знак и значимость (5%) обоих выводов как в основном расчёте
    },
    # Ручная сверка с пресс-релизами (ТЗ 5.2, manual_check.py): шаблон и заполненный файл.
    # Колонки pr_*, checked_by, comment заполняет человек; остальное — программа.
    "manual_check": {
        "event_id": "str",
        "ticker": "str",
        "fiscal_date_ending": "date",
        "report_date": "date",            # дата отчёта в данных проекта
        "report_time": "str",             # итоговое время после сверки с 8-K
        "report_time_source": "str",
        "day0": "date",
        "eps_reported": "float",          # EPS источника (обычно скорректированный, non-GAAP)
        "eps_estimated": "float",         # консенсус источника
        "earnings_source": "str",         # alphavantage | yfinance
        "sec_8k_accepted": "datetime",    # время приёма 8-K Item 2.02 в SEC (Нью-Йорк)
        "sec_8k_url": "str",              # страница 8-K в EDGAR, пресс-релиз — Exhibit 99.1
        "edgar_8k_list_url": "str",       # все 8-K компании (если ссылки выше нет)
        "pr_report_date": "date",         # дата из пресс-релиза
        "pr_report_time": "str",          # pre-market | intraday | post-market
        "pr_eps_adjusted": "float",       # скорректированный (adjusted / non-GAAP) EPS из пресс-релиза
        "pr_eps_gaap": "float",           # GAAP diluted EPS из пресс-релиза
        "pr_consensus": "float",          # консенсус из новостей, если нашли
        "pr_consensus_source": "str",
        "pr_url": "str",                  # ссылка на пресс-релиз
        "checked_by": "str",
        "comment": "str",
    },
    # Итог сверки: что совпало (manual_check.py).
    "manual_check_result": {
        "event_id": "str",
        "filled": "bool",
        "date_match": "str",              # yes | no | not_filled
        "time_match": "str",              # yes | no | source_unknown | not_filled
        "eps_match": "str",               # yes | no | gaap_only | no_source_value | not_filled
        "eps_basis": "str",               # adjusted | gaap | пусто
        "eps_diff": "float",              # EPS пресс-релиза − EPS источника
        "consensus_match": "str",         # yes | no | no_source_value | not_filled
        "consensus_diff": "float",
        "problems": "str",                # через запятую: date, time, eps, consensus
        "comment": "str",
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
