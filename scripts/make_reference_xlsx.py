"""Эталонное событие для ручной проверки в Excel (ТЗ 5.1, «Ручной эталон»).

Скрипт берёт из снимка цены одной акции и SPY вокруг одного события и пишет книгу
Excel, в которой α, β, σ, AR и CAR считаются **формулами Excel** (INTERCEPT, SLOPE,
STEYX, SUM), а не кодом проекта. Код проекта в книгу не попадает: в ней только
даты, цены и номера дней относительно дня 0.

Номера дней (rel_day) — по торговому календарю SPY: день 0 = 29.08.2024 (отчёт
NVDA 28.08.2024 после закрытия). Окна — из config.yaml.

Запуск:
    python scripts/make_reference_xlsx.py            # пишет книгу без посчитанных значений
    soffice --headless --convert-to xlsx --outdir tests/fixtures/reference_event \
        tests/fixtures/reference_event/NVDA_2024-08-28.xlsx   # пересчёт формул LibreOffice
(или откройте файл в Excel и сохраните). Тест tests/test_reference_event.py читает
значения, посчитанные Excel/LibreOffice, и сравнивает с программой.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.snapshot import load_snapshot  # noqa: E402

TICKER = "NVDA"
DAY0 = pd.Timestamp("2024-08-29")
OUT = ROOT / "tests" / "fixtures" / "reference_event" / f"{TICKER}_2024-08-28.xlsx"


def main() -> None:
    cfg = load_config()
    w = cfg.windows
    e0, e1 = w["estimation"]
    names = ["event_main", "event_wide", "pre_event", "drift"]
    lo = min(w[n][0] for n in names)
    hi = max(w[n][1] for n in names)

    p = load_snapshot(cfg.path("snapshot"))["prices"]
    spy = p[p["ticker"] == cfg.benchmark].set_index("date")["adj_close"].sort_index()
    stock = p[p["ticker"] == TICKER].set_index("date")["adj_close"]
    cal = spy.index
    pos0 = cal.get_loc(DAY0)
    first, last = pos0 + e0 - 1, pos0 + hi   # день e0-1 нужен как база для первой доходности
    days = cal[first:last + 1]

    wb = Workbook()
    ws = wb.active
    ws.title = "data"
    ws.append(["rel_day", "date", f"{TICKER}_adj_close", "SPY_adj_close", "R_stock", "R_spy",
               "AR_market_model", "AR_market_adjusted"])
    for c in ws[1]:
        c.font = Font(bold=True)
    row_of = {}
    for k, d in enumerate(days):
        r = k + 2
        rel = (first + k) - pos0
        row_of[rel] = r
        ws.cell(r, 1, rel)
        ws.cell(r, 2, d.to_pydatetime()).number_format = "yyyy-mm-dd"
        ws.cell(r, 3, float(stock[d]))
        ws.cell(r, 4, float(spy[d]))
        if k > 0:
            ws.cell(r, 5, f"=C{r}/C{r-1}-1")
            ws.cell(r, 6, f"=D{r}/D{r-1}-1")
        if k > 0:
            ws.cell(r, 8, f"=E{r}-F{r}")   # AR market-adjusted (на оценочном окне — для sigma)
        if rel >= lo:
            ws.cell(r, 7, f"=E{r}-(calc!$B$2+calc!$B$3*F{r})")

    a, b = row_of[e0], row_of[e1]
    ys, xs = f"data!E{a}:E{b}", f"data!F{a}:F{b}"
    c = wb.create_sheet("calc")
    c.append(["Параметр", "Значение", "Формула / смысл"])
    for cell in c[1]:
        cell.font = Font(bold=True)
    rows = [
        ("alpha", f"=INTERCEPT({ys},{xs})", f"оценочное окно [{e0}; {e1}]"),
        ("beta", f"=SLOPE({ys},{xs})", ""),
        ("sigma", f"=STEYX({ys},{xs})", "ст. ошибка остатков, SSE/(T-2)"),
        ("n_obs", f"=COUNT({ys})", ""),
        ("r2", f"=RSQ({ys},{xs})", ""),
        ("mkt_mean", f"=AVERAGE({xs})", ""),
        ("mkt_ss", f"=DEVSQ({xs})", ""),
        ("sigma_market_adjusted", f"=STDEV(data!H{a}:H{b})", "ст. откл. (R - Rm), ddof=1"),
    ]
    for name, f, note in rows:
        c.append([name, f, note])
    for name in names:
        s, t = w[name]
        ra, rb = row_of[s], row_of[t]
        L = t - s + 1
        c.append([f"CAR_market_model_{name}", f"=SUM(data!G{ra}:G{rb})", f"[{s}; {t}]"])
        c.append([f"SD_market_model_{name}",
                  f"=B4*SQRT({L}+{L}^2/B5+(SUM(data!F{ra}:F{rb})-{L}*B7)^2/B8)", "ст. откл. ошибки прогноза CAR"])
        c.append([f"CAR_market_adjusted_{name}", f"=SUM(data!H{ra}:H{rb})", f"[{s}; {t}]"])
    for r in (row_of[0], row_of[1]):
        rel = ws.cell(r, 1).value
        c.append([f"AR_market_model_day{rel}", f"=data!G{r}", ""])
    c.column_dimensions["A"].width = 32
    c.column_dimensions["B"].width = 18
    OUT.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUT)
    print(f"Книга: {OUT} ({len(days)} строк цен)")


if __name__ == "__main__":
    main()
