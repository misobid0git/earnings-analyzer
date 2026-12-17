"""Проверка EPS источника консенсуса (п. 2–4 замечаний рецензента).

Alpha Vantage отдаёт «уличный» EPS (обычно adjusted, без разовых статей) и консенсус в той же
базе, с поправкой на все сплиты. SEC XBRL даёт GAAP diluted EPS как опубликовано. Сравнение
двух источников по каждому событию ловит три вида ошибок:

* **масштаб** (п. 2, 4): медиана EPS источника / GAAP EPS по компании далеко от 1 — например,
  у Honeywell Alpha Vantage отдаёт EPS и консенсус ровно в 2 раза больше пресс-релизов;
  у сплитов (NVDA, WMT) XBRL сначала приводится к текущему числу акций (`corporate_actions.splits`);
* **база GAAP / adjusted** (п. 3): источник отдал GAAP EPS (совпадает с XBRL до 2 центов),
  а консенсус далеко — вероятно, консенсус считался без разовых статей и сюрприз завышен;
* **масштаб консенсуса** отдельно от факта — ловится существующей проверкой large_surprise.

Модуль только находит и описывает. Исправления (множитель масштаба, исключение консенсуса)
делаются в config.yaml и записываются в PROJECT.md — как и раньше с WMT.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config
from .fundamentals import first_disclosure
from .schemas import conform, empty


def split_factor(ticker: str, date: pd.Timestamp, splits: list[dict]) -> float:
    """Во сколько раз число акций выросло после date (произведение коэффициентов позднейших сплитов)."""
    f = 1.0
    for s in splits or []:
        if str(s["ticker"]).upper() == ticker and pd.Timestamp(s["date"]) > date:
            f *= float(s["ratio"])
    return f


def xbrl_quarter_eps(fundamentals: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Квартальный GAAP diluted EPS (первое раскрытие). Q4 = год − три квартала (приближённо:
    EPS не строго аддитивен из-за среднего числа акций, ошибка обычно в пределах цента-двух)."""
    cols = ["ticker", "end", "gaap_eps", "derived"]
    f = fundamentals[(fundamentals["concept"] == "eps_diluted") & fundamentals["start"].notna()]
    if f.empty:
        return pd.DataFrame({"ticker": pd.Series(dtype=str), "end": pd.Series(dtype="datetime64[ns]"),
                             "gaap_eps": pd.Series(dtype=float), "derived": pd.Series(dtype=bool)})
    f = first_disclosure(f).copy()
    f["days"] = (f["end"] - f["start"]).dt.days
    qlo, qhi = (int(x) for x in cfg.features["quarter_days"])
    ylo, yhi = (int(x) for x in cfg.features["annual_days"])
    q = f[f["days"].between(qlo, qhi)].sort_values("filed").drop_duplicates(["ticker", "end"])
    y = f[f["days"].between(ylo, yhi)].sort_values("filed").drop_duplicates(["ticker", "end"])
    rows = [{"ticker": r.ticker, "end": r.end, "gaap_eps": r.val, "derived": False} for r in q.itertuples()]
    have = set(zip(q["ticker"], q["end"]))
    for yr in y.itertuples():
        if (yr.ticker, yr.end) in have:
            continue
        inside = q[(q["ticker"] == yr.ticker) & (q["start"] >= yr.start - pd.Timedelta(days=7)) & (q["end"] < yr.end)]
        if len(inside) == 3:
            rows.append({"ticker": yr.ticker, "end": yr.end, "gaap_eps": yr.val - float(inside["val"].sum()),
                         "derived": True})
    out = pd.DataFrame(rows, columns=cols)
    out["end"] = pd.to_datetime(out["end"]).astype("datetime64[ns]")
    out["gaap_eps"] = out["gaap_eps"].astype(float)
    return out


def eps_audit(features: pd.DataFrame, fundamentals: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """По событию: EPS источника, консенсус, GAAP EPS (XBRL, в текущем числе акций) и флаги."""
    if features.empty:
        return empty("eps_audit")
    chk = cfg.surprise.get("eps_check", {}) or {}
    match_abs = float(chk.get("gaap_match_abs", 0.02))
    match_abs_q4 = float(chk.get("gaap_match_abs_q4", match_abs))
    gap_share = float(chk.get("basis_gap_share", 0.5))
    tol = int(cfg.features["quarter_end_tolerance_days"])
    splits = (cfg.corporate_actions or {}).get("splits", [])
    xe = xbrl_quarter_eps(fundamentals, cfg)
    rows = []
    for r in features.itertuples(index=False):
        g = np.nan
        derived = False
        if pd.notna(r.period_end):
            c = xe[xe["ticker"] == r.ticker]
            d = (c["end"] - r.period_end).dt.days.abs()
            if len(d) and d.min() <= tol:
                k = d.idxmin()
                g, derived = float(c.loc[k, "gaap_eps"]), bool(c.loc[k, "derived"])
        sf = split_factor(r.ticker, r.report_date, splits)
        g_adj = g / sf if pd.notna(g) else np.nan
        ratio = r.eps_reported / g_adj if pd.notna(g_adj) and abs(g_adj) >= 0.05 else np.nan
        is_gaap = bool(pd.notna(g_adj) and pd.notna(r.eps_reported) and abs(r.eps_reported - g_adj) <= (match_abs_q4 if derived else match_abs))
        far = bool(pd.notna(r.eps_estimated) and pd.notna(r.eps_reported) and abs(r.eps_estimated) > 0
                   and abs(r.eps_reported - r.eps_estimated) > gap_share * abs(r.eps_estimated))
        # «база»: источник отдал GAAP, консенсус далеко, а adjusted-EPS компании, видимо, отличается от GAAP
        basis = is_gaap and far
        rows.append({"event_id": r.event_id, "ticker": r.ticker, "report_date": r.report_date,
                     "eps_reported": r.eps_reported, "eps_estimated": r.eps_estimated,
                     "gaap_eps": g, "split_factor": sf, "gaap_eps_adj": g_adj, "gaap_derived_q4": derived,
                     "ratio_to_gaap": ratio, "reported_is_gaap": is_gaap, "far_from_consensus": far,
                     "basis_flag": basis, "consensus_excluded": r.consensus_excluded or ""})
    return conform(pd.DataFrame(rows), "eps_audit")


def ticker_summary(audit: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """По компании: медиана EPS источника / GAAP, доля событий, где источник отдал GAAP, флаг масштаба."""
    lo, hi = (float(x) for x in (cfg.surprise.get("eps_check", {}) or {}).get("ticker_ratio_range", [0.67, 1.5]))
    rows = []
    for t, g in audit.groupby("ticker", sort=True):
        med = float(g["ratio_to_gaap"].median()) if g["ratio_to_gaap"].notna().any() else np.nan
        rows.append({"ticker": t, "n_events": len(g), "n_with_gaap": int(g["ratio_to_gaap"].notna().sum()),
                     "median_ratio": med, "share_reported_is_gaap": float(g["reported_is_gaap"].mean()),
                     "n_basis_flag": int(g["basis_flag"].sum()),
                     "scale_ok": bool(np.isnan(med) or lo <= med <= hi)})
    return pd.DataFrame(rows)


def quality_rows(audit: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    """Находки в формате data_quality_report: масштаб — warning, база GAAP/adjusted — info."""
    rows = [{"check": "eps_scale", "table": "earnings", "severity": "warning", "ticker": r.ticker, "key": r.ticker,
             "detail": f"медиана EPS источника / GAAP EPS = {r.median_ratio:.2f} — проверить масштаб по пресс-релизу"}
            for r in summary[~summary["scale_ok"]].itertuples()]
    rows += [{"check": "eps_basis", "table": "earnings", "severity": "info", "ticker": r.ticker, "key": r.event_id,
              "detail": (f"EPS {r.eps_reported:g} = GAAP ({r.gaap_eps_adj:.2f}), консенсус {r.eps_estimated:g}: "
                         "вероятно, консенсус без разовых статей — сюрприз может быть завышен")}
             for r in audit[audit["basis_flag"]].itertuples()]
    return conform(pd.DataFrame(rows), "data_quality_report") if rows else empty("data_quality_report")


def price_action_jumps(prices: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Доходность по adj_close в дни сплитов и выделений (`corporate_actions`). Если цены не
    скорректированы, здесь будет «скачок» −75% (сплит 4:1) или −5…−10% (выделение)."""
    ca = cfg.corporate_actions or {}
    max_abs = float(ca.get("max_abs_return_on_date", 0.10))
    acts = [{**s, "kind": "split"} for s in ca.get("splits", [])] + [{**s, "kind": "spinoff"} for s in ca.get("spinoffs", [])]
    rows = []
    for a in acts:
        t, d = str(a["ticker"]).upper(), pd.Timestamp(a["date"])
        p = prices[prices["ticker"] == t].sort_values("date").set_index("date")["adj_close"]
        if d not in p.index:
            rows.append({"ticker": t, "date": d, "kind": a["kind"], "ret": np.nan, "ok": False})
            continue
        i = p.index.get_loc(d)
        ret = float(p.iloc[i] / p.iloc[i - 1] - 1) if i > 0 else np.nan
        rows.append({"ticker": t, "date": d, "kind": a["kind"], "ret": ret, "ok": bool(abs(ret) < max_abs)})
    return pd.DataFrame(rows, columns=["ticker", "date", "kind", "ret", "ok"])
