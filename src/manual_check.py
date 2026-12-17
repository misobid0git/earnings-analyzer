"""Ручная сверка случайных событий с пресс-релизами (ТЗ 5.2).

Два шага:
  1. make_template — воспроизводимая случайная выборка событий и шаблон CSV:
     что знает программа (дата, время, EPS, консенсус, ссылка на 8-K в SEC) и пустые
     колонки pr_*, которые человек заполняет по пресс-релизу компании.
  2. check_filled — читает заполненный файл и сравнивает: дата, время до/после торгов,
     EPS (скорректированный или GAAP), консенсус. Решение «совпало / нет» принимает
     программа по правилам ниже, а не человек на глаз.

Выборка устойчива к изменению данных: событие попадает в выборку по хешу
sha256(seed:event_id), поэтому замена данных одной компании не меняет события
других компаний в выборке.
"""

from __future__ import annotations

import hashlib
from datetime import datetime
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .data import normalize_report_time
from .schemas import CONTRACTS, conform

# Колонки, которые заполняет человек (всё остальное в шаблоне заполнила программа).
FILL_COLUMNS = [c for c in CONTRACTS["manual_check"] if c.startswith("pr_")] + ["checked_by", "comment"]

TIME_ALIASES = {
    "до открытия": "pre-market", "до торгов": "pre-market", "утро": "pre-market",
    "после закрытия": "post-market", "после торгов": "post-market", "вечер": "post-market",
    "во время торгов": "intraday", "днём": "intraday", "днем": "intraday",
}


class ManualCheckError(ValueError):
    """Заполненный файл сверки нельзя прочитать."""


# --------------------------------------------------------------------------- шаблон


def sample_events(events: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """n событий со статусом ok: наименьшие sha256(f"{seed}:{event_id}")."""
    ok = events[events["status"] == "ok"].copy()
    if len(ok) < n:
        raise ManualCheckError(f"Событий со статусом ok {len(ok)}, а для сверки нужно {n}")
    ok["_rank"] = [hashlib.sha256(f"{seed}:{e}".encode()).hexdigest() for e in ok["event_id"]]
    return ok.sort_values("_rank").head(n).drop(columns="_rank").sort_values(["ticker", "report_date"])


def sec_8k_url(cik: int, accession: str) -> str:
    """Страница формы 8-K в EDGAR (там же пресс-релиз, Exhibit 99.1)."""
    return f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}/{accession}-index.htm"


def edgar_8k_list_url(cik: int) -> str:
    return f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={int(cik)}&type=8-K&dateb=&owner=include&count=40"


def _match_8k(row, filings: pd.DataFrame, max_days: int) -> pd.Series | None:
    """8-K Item 2.02 той же компании, ближайшая к дате отчёта (не дальше max_days)."""
    f = filings[(filings["ticker"] == row["ticker"]) & filings["items"].fillna("").str.contains("2.02", regex=False)]
    if f.empty:
        return None
    gap = (f["acceptance_datetime"].dt.normalize() - row["report_date"]).abs().dt.days
    if gap.min() > max_days:
        return None
    return f.loc[gap.idxmin()]


def make_template(events: pd.DataFrame, earnings: pd.DataFrame, filings: pd.DataFrame, cfg) -> pd.DataFrame:
    mc = cfg.manual_check
    picked = sample_events(events, int(mc["n_events"]), int(mc["seed"]))
    earn = earnings[["ticker", "report_date", "eps_reported", "eps_estimated", "source"]].rename(
        columns={"source": "earnings_source"})
    t = picked.merge(earn, on=["ticker", "report_date"], how="left", validate="one_to_one")
    ciks = filings.drop_duplicates("ticker").set_index("ticker")["cik"]
    max_days = int(cfg.validation.get("max_date_mismatch_days", 1))
    acc, url, lst = [], [], []
    for _, r in t.iterrows():
        f = _match_8k(r, filings, max_days)
        acc.append(f["acceptance_datetime"] if f is not None else pd.NaT)
        url.append(sec_8k_url(f["cik"], f["accession"]) if f is not None else None)
        lst.append(edgar_8k_list_url(ciks[r["ticker"]]) if r["ticker"] in ciks.index else None)
    t["sec_8k_accepted"] = acc
    t["sec_8k_url"] = url
    t["edgar_8k_list_url"] = lst
    for c in FILL_COLUMNS:
        t[c] = None
    return conform(t, "manual_check")


def write_template(df: pd.DataFrame, path: Path) -> None:
    """CSV в UTF-8 с BOM: Excel и Numbers сразу показывают кириллицу в комментариях."""
    out = df.copy()
    for col, kind in CONTRACTS["manual_check"].items():
        if kind == "date":
            out[col] = out[col].dt.strftime("%Y-%m-%d")
        elif kind == "datetime":
            out[col] = out[col].dt.strftime("%Y-%m-%d %H:%M:%S")
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, float_format="%.10g", lineterminator="\n", encoding="utf-8-sig")


def is_filled(df: pd.DataFrame) -> pd.Series:
    """Строка начата, если заполнена хоть одна колонка pr_*."""
    cols = [c for c in FILL_COLUMNS if c.startswith("pr_")]
    return df[cols].notna().any(axis=1)


# --------------------------------------------------------------------------- чтение заполненного файла


def parse_date(v) -> pd.Timestamp:
    """ГГГГ-ММ-ДД; ДД.ММ.ГГГГ (русский Excel); ММ/ДД/ГГГГ (английский Excel)."""
    if v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() == "":
        return pd.NaT
    if v is pd.NaT:
        return pd.NaT
    if isinstance(v, (pd.Timestamp, datetime)):            # Excel сам распознал дату
        return pd.Timestamp(v).normalize()
    s = str(v).strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2} 00:00:00", s):       # дата из xlsx, прочитанная как текст
        s = s[:10]
    for pattern, fmt in ((r"\d{4}-\d{1,2}-\d{1,2}", "%Y-%m-%d"), (r"\d{1,2}\.\d{1,2}\.\d{4}", "%d.%m.%Y"),
                         (r"\d{1,2}/\d{1,2}/\d{4}", "%m/%d/%Y"), (r"\d{1,2}/\d{1,2}/\d{2}", "%m/%d/%y")):
        if re.fullmatch(pattern, s):
            return pd.to_datetime(s, format=fmt)
    raise ManualCheckError(f"Дата {s!r} не распознана: пишите ГГГГ-ММ-ДД")


def parse_number(v) -> float:
    """Число с точкой или запятой; «-», «нет», «н/д» = пусто."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    s = str(v).strip().replace("$", "").replace("\u2212", "-").replace(" ", "")
    if s.lower() in {"", "-", "—", "нет", "н/д", "na", "n/a"}:
        return np.nan
    s = s.replace(",", ".")
    if s.startswith("(") and s.endswith(")"):   # (0.12) = −0.12 в отчётности
        s = "-" + s[1:-1]
    try:
        return float(s)
    except ValueError:
        raise ManualCheckError(f"Число {v!r} не распознано") from None


def parse_time(v) -> str | None:
    if v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() == "":
        return None
    s = str(v).strip().lower()
    if s in TIME_ALIASES:
        return TIME_ALIASES[s]
    t = normalize_report_time(s)
    if t == "unknown":
        raise ManualCheckError(f"Время {v!r} не распознано: pre-market | intraday | post-market")
    return t


def _read_xlsx(path: Path) -> pd.DataFrame:
    """Все листы книги с колонкой event_id (лист «Инструкция» пропускается)."""
    sheets = pd.read_excel(path, sheet_name=None, dtype=object)
    parts = [df.dropna(how="all") for df in sheets.values() if "event_id" in df.columns]
    if not parts:
        raise ManualCheckError(f"В {path.name} нет листов с колонкой event_id")
    raw = pd.concat(parts, ignore_index=True)
    raw = raw[raw["event_id"].notna()].reset_index(drop=True)
    for c in raw.columns:   # всё в текст, как из CSV; даты Excel остаются датами
        raw[c] = [None if (x is None or (isinstance(x, float) and np.isnan(x))) else
                  (x if isinstance(x, (datetime, pd.Timestamp)) and c == "pr_report_date" else str(x))
                  for x in raw[c]]
    return raw


def write_template_xlsx(df: pd.DataFrame, path: Path, per_person: int) -> None:
    """Книга Excel: лист «Инструкция» и листы «Участник 1…N» по per_person событий.
    Жёлтые колонки заполняет человек; manual-check report читает книгу обратно."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    cols = list(CONTRACTS["manual_check"])
    fill_yellow = PatternFill("solid", fgColor="FFF2CC")
    fill_grey = PatternFill("solid", fgColor="EDEDED")
    wb = Workbook()
    ins = wb.active
    ins.title = "Инструкция"
    for line in INSTRUCTION_LINES:
        ins.append([line])
    ins["A1"].font = Font(bold=True, size=14)
    ins.column_dimensions["A"].width = 120
    n_sheets = (len(df) + per_person - 1) // per_person
    for k in range(n_sheets):
        part = df.iloc[k * per_person:(k + 1) * per_person]
        ws = wb.create_sheet(f"Участник {k + 1}")
        ws.append(cols)
        for _, r in part.iterrows():
            row = []
            for c in cols:
                v = r[c]
                if v is None or (not isinstance(v, str) and pd.isna(v)):
                    row.append(None)
                elif CONTRACTS["manual_check"][c] == "date":
                    row.append(v.strftime("%Y-%m-%d"))
                elif CONTRACTS["manual_check"][c] == "datetime":
                    row.append(v.strftime("%Y-%m-%d %H:%M:%S"))
                else:
                    row.append(v)
            ws.append(row)
        for j, c in enumerate(cols, start=1):
            head = ws.cell(row=1, column=j)
            head.font = Font(bold=True)
            head.alignment = Alignment(wrap_text=True, vertical="top")
            human = c in FILL_COLUMNS
            head.fill = fill_yellow if human else fill_grey
            letter = head.column_letter
            ws.column_dimensions[letter].width = 16 if human else 13
            for i in range(2, len(part) + 2):
                cell = ws.cell(row=i, column=j)
                if human:
                    cell.fill = fill_yellow
                    cell.number_format = "@"          # текст: Excel не переделает дату и число
                if c in ("sec_8k_url", "edgar_8k_list_url") and cell.value:
                    cell.hyperlink = cell.value
                    cell.font = Font(color="0563C1", underline="single")
        ws.column_dimensions["A"].width = 18
        dv = DataValidation(type="list", formula1='"pre-market,intraday,post-market"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"{ws.cell(row=2, column=cols.index('pr_report_time') + 1).column_letter}2:"
               f"{ws.cell(row=2, column=cols.index('pr_report_time') + 1).column_letter}{len(part) + 1}")
        ws.freeze_panes = "B2"
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


INSTRUCTION_LINES = [
    "Ручная сверка 20 событий с пресс-релизами (ТЗ 5.2)",
    "",
    "1. Возьмите свой лист «Участник N» (по 5 событий). Серые колонки заполнила программа, жёлтые заполняете вы.",
    "2. Пресс-релиз: ссылка в sec_8k_url → документ Exhibit 99.1. Нет ссылки — edgar_8k_list_url, ищите 8-K с Item 2.02 около report_date.",
    "3. pr_report_date — дата пресс-релиза, ГГГГ-ММ-ДД (например 2024-08-28).",
    "4. pr_report_time — pre-market (до 9:30 Нью-Йорк), intraday или post-market (16:00 и позже). Подсказка: время звонка с аналитиками.",
    "5. pr_eps_adjusted — скорректированный EPS (adjusted / non-GAAP / excluding items), если есть; pr_eps_gaap — GAAP diluted EPS.",
    "6. pr_consensus — консенсус EPS из новости (Reuters, CNBC), по желанию; pr_consensus_source — откуда.",
    "7. pr_url — ссылка на пресс-релиз; checked_by — фамилия; comment — всё необычное (сплит, другая новость в тот же день).",
    "8. Не нашли — оставьте пусто. Не угадывайте.",
    "",
    "Итог: сохраните книгу и запустите  python -m src.main manual-check report --file путь/к/книге.xlsx",
    "Программа сама решит, что совпало (EPS ± 1 цент, консенсус ± 2 цента) и выведет список расхождений.",
    "У WMT до сплита 3:1 (февраль 2024) расхождение ожидаемо: запишите числа из релиза как есть.",
    "Подробно: docs/manual_check.md в репозитории.",
]


def read_filled(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise ManualCheckError(f"Нет файла {path}. Сначала: python -m src.main manual-check make")
    raw = _read_xlsx(path) if path.suffix.lower() == ".xlsx" else pd.read_csv(
        path, dtype=str, keep_default_na=False, na_values=[""], encoding="utf-8-sig")
    errors = []
    for col in ("pr_report_date",):
        vals = []
        for i, v in raw[col].items():
            try:
                vals.append(parse_date(v))
            except ManualCheckError as e:
                errors.append(f"строка {i + 2}, {col}: {e}")
                vals.append(pd.NaT)
        raw[col] = vals
    for col in ("pr_eps_adjusted", "pr_eps_gaap", "pr_consensus"):
        vals = []
        for i, v in raw[col].items():
            try:
                vals.append(parse_number(v))
            except ManualCheckError as e:
                errors.append(f"строка {i + 2}, {col}: {e}")
                vals.append(np.nan)
        raw[col] = vals
    times = []
    for i, v in raw["pr_report_time"].items():
        try:
            times.append(parse_time(v))
        except ManualCheckError as e:
            errors.append(f"строка {i + 2}, pr_report_time: {e}")
            times.append(None)
    raw["pr_report_time"] = times
    if errors:
        raise ManualCheckError("Ошибки в заполненном файле:\n  " + "\n  ".join(errors))
    return conform(raw, "manual_check")


# --------------------------------------------------------------------------- сверка


def _eps_verdict(r, tol: float) -> tuple[str, str]:
    """(eps_match, eps_basis). Сравниваем EPS источника с пресс-релизом:
    сначала скорректированный (так считает консенсус), потом GAAP."""
    src = r["eps_reported"]
    adj, gaap = r["pr_eps_adjusted"], r["pr_eps_gaap"]
    if pd.isna(adj) and pd.isna(gaap):
        return "not_filled", ""
    if pd.isna(src):
        return "no_source_value", ""
    if pd.notna(adj) and abs(adj - src) <= tol + 1e-9:
        return "yes", "adjusted"
    if pd.notna(gaap) and abs(gaap - src) <= tol + 1e-9:
        # Совпало с GAAP: если консенсус — скорректированный EPS, сюрприз сравнивает разные величины.
        return ("yes" if pd.isna(adj) or abs(adj - gaap) <= tol + 1e-9 else "gaap_only"), "gaap"
    return "no", ""


def check_filled(df: pd.DataFrame, cfg) -> pd.DataFrame:
    tol = float(cfg.manual_check["eps_tolerance"])
    ctol = float(cfg.manual_check["consensus_tolerance"])
    rows = []
    for _, r in df.iterrows():
        filled = bool(is_filled(r.to_frame().T).iloc[0])
        if pd.isna(r["pr_report_date"]):
            date_match = "not_filled"
        else:
            date_match = "yes" if r["pr_report_date"] == r["report_date"] else "no"
        if pd.isna(r["pr_report_time"]):
            time_match = "not_filled"
        elif r["report_time"] == "unknown":
            time_match = "source_unknown"
        else:
            time_match = "yes" if r["pr_report_time"] == r["report_time"] else "no"
        eps_match, eps_basis = _eps_verdict(r, tol)
        if pd.isna(r["pr_consensus"]):
            cons_match = "not_filled"
        elif pd.isna(r["eps_estimated"]):
            cons_match = "no_source_value"
        else:
            cons_match = "yes" if abs(r["pr_consensus"] - r["eps_estimated"]) <= ctol + 1e-9 else "no"
        checks = [date_match, time_match, eps_match, cons_match]
        problems = [n for n, v in zip(("date", "time", "eps", "consensus"), checks) if v in ("no", "gaap_only")]
        rows.append({
            "event_id": r["event_id"], "filled": filled,
            "date_match": date_match, "time_match": time_match,
            "eps_match": eps_match, "eps_basis": eps_basis,
            "eps_diff": (r["pr_eps_adjusted"] if eps_basis != "gaap" and pd.notna(r["pr_eps_adjusted"])
                         else r["pr_eps_gaap"]) - r["eps_reported"],
            "consensus_match": cons_match,
            "consensus_diff": r["pr_consensus"] - r["eps_estimated"],
            "problems": ",".join(problems),
            "comment": r["comment"],
        })
    return conform(pd.DataFrame(rows, columns=list(CONTRACTS["manual_check_result"])), "manual_check_result")


def summarize(res: pd.DataFrame) -> str:
    n, done = len(res), int(res["filled"].sum())
    lines = [f"Сверка с пресс-релизами: заполнено {done} из {n} событий"]
    for col, name in (("date_match", "дата"), ("time_match", "время"), ("eps_match", "EPS"),
                      ("consensus_match", "консенсус")):
        vc = res[col].value_counts()
        checked = n - int(vc.get("not_filled", 0))
        lines.append(f"  {name:<10} проверено {checked:>2}, совпало {int(vc.get('yes', 0)):>2}"
                     + "".join(f", {k}: {int(v)}" for k, v in vc.items() if k not in ("yes", "not_filled")))
    bad = res[res["problems"] != ""]
    if len(bad):
        lines.append("Расхождения:")
        for _, r in bad.iterrows():
            extra = f" — {r['comment']}" if pd.notna(r["comment"]) and r["comment"] else ""
            lines.append(f"  {r['event_id']}: {r['problems']}{extra}")
    elif done:
        lines.append("Расхождений нет.")
    return "\n".join(lines)
