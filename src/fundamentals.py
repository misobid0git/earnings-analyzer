"""Характеристики отчёта (этап 3, ТЗ 2.4 и 3.1).

Вход — сырые факты XBRL (`fundamentals`), таблицы `earnings`, `events`, `prices`.
Выход — таблица `features` (контракт в schemas.py): по одной строке на событие.

Квартальные выручка и прибыль (ТЗ 3.1):
* один и тот же факт повторяется в нескольких отчётах — берётся первое раскрытие
  по дате `filed` (данные, которые рынок видел, а не пересчитанные позже);
* квартал = факт длительностью `features.quarter_days` (≈ 90 дней);
* Q4 в 10-K нет: Q4 = год − (Q1 + Q2 + Q3) того же тега, с проверкой, что
  оставшийся период длится ≈ 90 дней;
* тег: для пары «квартал q и квартал q−4» берётся первый тег из списка приоритетов
  `data.XBRL_CONCEPTS`, у которого есть оба квартала — так рост не считается между
  разными тегами. Какой тег взят, пишется в таблицу (`rev_tag`, `ni_tag`).

Показатели (ТЗ 2.4), все год к году:
  g_rev = Rev_q / Rev_{q−4} − 1
  g_ni  = (NI_q − NI_{q−4}) / |NI_{q−4}|  — пропуск (флаг small_base), если
          |NI_{q−4}| < features.ni_base_min_share · Rev_{q−4}
  Δm    = NI_q / Rev_q − NI_{q−4} / Rev_{q−4}
  SURP  = (EPS факт − консенсус) / P(−2)
  SUE   = (EPS_q − EPS_{q−4}) / P(−2)   (сезонное случайное блуждание, EPS из того же источника)
P(−2) — цена закрытия (`close`, без поправки на дивиденды) за `surprise.price_day`
торговых дня до дня 0. Итоговая мера сюрприза `surprise` = SURP, а если консенсуса нет
или он исключён в config.yaml (`surprise.exclude_consensus`), — SUE.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .config import Config
from .data import XBRL_CONCEPTS
from .events import trading_calendar
from .schemas import conform, empty

log = logging.getLogger(__name__)

FLOW_CONCEPTS = ("revenue", "net_income")   # потоковые величины: их можно складывать по кварталам


class FeatureError(ValueError):
    """Характеристики нельзя посчитать (нарушен контракт входа и т. п.)."""


# --------------------------------------------------------------------------- кварталы из XBRL


def first_disclosure(facts: pd.DataFrame) -> pd.DataFrame:
    """Оставить по каждому (ticker, concept, tag, start, end) только первое раскрытие по filed."""
    f = facts.sort_values(["filed", "accn"], kind="mergesort")
    return f.drop_duplicates(["ticker", "concept", "tag", "start", "end"], keep="first").reset_index(drop=True)


def quarterly_facts(facts: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Квартальные значения выручки и прибыли: прямые кварталы + Q4 из годовых данных.

    Колонки: ticker, concept, tag, start, end, val, filed, derived (True для Q4 = год − 3 квартала).
    """
    cols = ["ticker", "concept", "tag", "start", "end", "val", "filed", "derived"]
    f = facts[facts["concept"].isin(FLOW_CONCEPTS) & facts["start"].notna()].copy()
    if f.empty:
        return pd.DataFrame(columns=cols)
    f = first_disclosure(f)
    f["days"] = (f["end"] - f["start"]).dt.days
    qlo, qhi = (int(x) for x in cfg.features["quarter_days"])
    ylo, yhi = (int(x) for x in cfg.features["annual_days"])
    q = f[f["days"].between(qlo, qhi)]
    y = f[f["days"].between(ylo, yhi)]

    derived = []
    for (t, c, tag), years in y.groupby(["ticker", "concept", "tag"]):
        qs = q[(q["ticker"] == t) & (q["concept"] == c) & (q["tag"] == tag)]
        have_ends = set(qs["end"])
        for yr in years.itertuples(index=False):
            if yr.end in have_ends:
                continue   # Q4 уже раскрыт отдельно
            inside = qs[(qs["start"] >= yr.start - pd.Timedelta(days=7)) & (qs["end"] < yr.end)]
            inside = inside.sort_values("end").drop_duplicates("end")
            if len(inside) != 3:
                continue   # нет трёх кварталов этого года — Q4 не вывести
            q4_start = inside["end"].max() + pd.Timedelta(days=1)
            if not qlo <= (yr.end - q4_start).days <= qhi:
                log.warning("%s %s %s: Q4 до %s длится %d дн. — не используется", t, c, tag, yr.end.date(),
                            (yr.end - q4_start).days)
                continue
            derived.append({"ticker": t, "concept": c, "tag": tag, "start": q4_start, "end": yr.end,
                            "val": yr.val - float(inside["val"].sum()),
                            "filed": max(yr.filed, inside["filed"].max()), "derived": True})
    parts = [q.assign(derived=False)[cols]] + ([pd.DataFrame(derived, columns=cols)] if derived else [])
    out = pd.concat(parts, ignore_index=True)
    for c in ("start", "end", "filed"):
        out[c] = pd.to_datetime(out[c]).astype("datetime64[ns]")
    out["val"] = out["val"].astype(float)
    out["derived"] = out["derived"].astype(bool)
    return out.sort_values(["ticker", "concept", "tag", "end"]).reset_index(drop=True)


def _lookup(qf: pd.DataFrame, end: pd.Timestamp, tol: int,
            filed_max: pd.Timestamp | None = None) -> dict[str, tuple[float, pd.Timestamp]]:
    """{tag: (val, filed)} для квартала, оканчивающегося в пределах ±tol дней от end (ближайший).

    filed_max — point-in-time: факты, впервые раскрытые позже этой даты, не берутся
    (иначе в расчёт попали бы цифры, которых рынок в день отчёта не видел)."""
    if pd.isna(end) or qf.empty:
        return {}
    q = qf if filed_max is None or pd.isna(filed_max) else qf[qf["filed"] <= filed_max]
    if q.empty:
        return {}
    d = (q["end"] - end).dt.days.abs()
    m = q[d <= tol].assign(_d=d[d <= tol]).sort_values("_d")
    m = m.drop_duplicates("tag")
    return {tag: (val, filed) for tag, val, filed in m[["tag", "val", "filed"]].itertuples(index=False, name=None)}


def pick_pair(qf: pd.DataFrame, concept: str, end: pd.Timestamp, tol: int,
              report_date: pd.Timestamp | None = None, max_current_lag: int | None = None) -> dict:
    """Значения за квартал q и q−4 по первому тегу приоритета, у которого есть оба (п. 1 замечаний: без look-ahead).

    Если задана report_date:
    * q−4 — только факты, раскрытые не позже даты отчёта (рынок их уже видел; пересчитанные
      задним числом сравнительные данные из более поздних отчётов не берутся);
    * q — факты, раскрытые не позже report_date + max_current_lag дней: это 10-Q/10-K того же
      квартала, цифры которого совпадают с пресс-релизом. Значение, впервые раскрытое через год
      (сравнительные данные следующего года, часто пересчитанные), не берётся.
    Если тега с обоими кварталами нет — значение за q по первому найденному тегу, q−4 = NaN.
    Возвращает cur, prev, tag, cur_filed, prev_filed.
    """
    rd = None if report_date is None or pd.isna(report_date) else pd.Timestamp(report_date)
    cur_max = rd + pd.Timedelta(days=int(max_current_lag)) if rd is not None and max_current_lag is not None else None
    cur = _lookup(qf, end, tol, cur_max)
    prev = _lookup(qf, end - pd.DateOffset(years=1), tol, rd) if pd.notna(end) else {}
    tags = XBRL_CONCEPTS[concept]
    for tag in tags:
        if tag in cur and tag in prev:
            return {"cur": cur[tag][0], "prev": prev[tag][0], "tag": tag,
                    "cur_filed": cur[tag][1], "prev_filed": prev[tag][1]}
    for tag in tags:
        if tag in cur:
            return {"cur": cur[tag][0], "prev": np.nan, "tag": tag, "cur_filed": cur[tag][1], "prev_filed": pd.NaT}
    return {"cur": np.nan, "prev": np.nan, "tag": None, "cur_filed": pd.NaT, "prev_filed": pd.NaT}


def growth_features(rev: float, rev_prev: float, ni: float, ni_prev: float, ni_base_min_share: float) -> dict:
    """Рост выручки и прибыли, изменение маржи (ТЗ 2.4). Пропуск остаётся пропуском."""
    ok_rev = pd.notna(rev) and pd.notna(rev_prev) and rev_prev > 0
    g_rev = rev / rev_prev - 1 if ok_rev else np.nan
    if pd.isna(ni) or pd.isna(ni_prev):
        g_ni, flag = np.nan, "missing"
    elif pd.notna(rev_prev) and abs(ni_prev) < ni_base_min_share * abs(rev_prev):
        g_ni, flag = np.nan, "small_base"
    elif ni_prev == 0:
        g_ni, flag = np.nan, "small_base"
    else:
        g_ni, flag = (ni - ni_prev) / abs(ni_prev), "ok"
    ok_m = all(pd.notna(v) for v in (rev, rev_prev, ni, ni_prev)) and rev > 0 and rev_prev > 0
    margin = ni / rev if pd.notna(ni) and pd.notna(rev) and rev > 0 else np.nan
    margin_prev = ni_prev / rev_prev if pd.notna(ni_prev) and pd.notna(rev_prev) and rev_prev > 0 else np.nan
    return {"rev_growth": g_rev, "ni_growth": g_ni, "ni_growth_flag": flag,
            "margin": margin, "margin_prev": margin_prev,
            "margin_change": margin - margin_prev if ok_m else np.nan}


# --------------------------------------------------------------------------- сюрприз


def consensus_excluded(ticker: str, report_date: pd.Timestamp, rules: list[dict]) -> str:
    """Причина, по которой консенсус события исключён в config.yaml, или пустая строка."""
    for r in rules or []:
        if str(r["ticker"]).upper() != ticker:
            continue
        lo = pd.Timestamp(r.get("from", "1900-01-01"))
        hi = pd.Timestamp(r.get("to", "2100-12-31"))
        if lo <= report_date <= hi:
            return str(r.get("reason", "исключено в config.yaml"))
    return ""


def apply_eps_scale(earnings: pd.DataFrame, rules: list[dict]) -> pd.DataFrame:
    """Исправить масштаб EPS источника по правилам config.yaml (`surprise.eps_scale`, п. 2 замечаний).

    Правило: ticker, factor, необязательные from/to (даты отчёта), reason. Умножаются
    eps_reported, eps_estimated, eps_surprise; surprisePercentage не меняется (это доля).
    Пример: Alpha Vantage отдаёт EPS и консенсус Honeywell ровно в 2 раза больше пресс-релизов.
    """
    if not rules or earnings.empty:
        return earnings
    e = earnings.copy()
    for r in rules:
        f = float(r["factor"])
        if not f > 0:
            raise FeatureError(f"eps_scale: factor должен быть > 0, а не {f}")
        m = e["ticker"] == str(r["ticker"]).upper()
        m &= e["report_date"] >= pd.Timestamp(r.get("from", "1900-01-01"))
        m &= e["report_date"] <= pd.Timestamp(r.get("to", "2100-12-31"))
        for col in ("eps_reported", "eps_estimated", "eps_surprise"):
            if col in e.columns:
                e.loc[m, col] = e.loc[m, col] * f
    return e


def surprise_measures(eps: float, eps_est: float, eps_prev_year: float, price: float,
                      consensus_ok: bool) -> dict:
    """SURP, SUE и итоговая мера сюрприза (SURP, а без консенсуса — SUE)."""
    good_px = pd.notna(price) and price > 0
    surp = (eps - eps_est) / price if good_px and consensus_ok and pd.notna(eps) and pd.notna(eps_est) else np.nan
    sue = (eps - eps_prev_year) / price if good_px and pd.notna(eps) and pd.notna(eps_prev_year) else np.nan
    if pd.notna(surp):
        return {"surp": surp, "sue": sue, "surprise": surp, "surprise_source": "consensus"}
    if pd.notna(sue):
        return {"surp": surp, "sue": sue, "surprise": sue, "surprise_source": "sue"}
    return {"surp": surp, "sue": sue, "surprise": np.nan, "surprise_source": "none"}


def _period_end(row, ticker_ends: np.ndarray, tol: int, max_lag: int) -> tuple[pd.Timestamp, str]:
    """Конец отчётного квартала события: по fiscal_date_ending (± tol дней к концу периода XBRL),
    а если его нет — последний конец квартала XBRL не позже чем за max_lag дней до отчёта."""
    if pd.notna(row.fiscal_date_ending):
        if len(ticker_ends):
            d = np.abs((ticker_ends - np.datetime64(row.fiscal_date_ending)) / np.timedelta64(1, "D"))
            k = int(np.argmin(d))
            if d[k] <= tol:
                return pd.Timestamp(ticker_ends[k]), "fiscal_date_ending"
        return pd.Timestamp(row.fiscal_date_ending), "fiscal_date_ending"
    if len(ticker_ends):
        lag = (np.datetime64(row.report_date) - ticker_ends) / np.timedelta64(1, "D")
        ok = (lag > 0) & (lag <= max_lag)
        if ok.any():
            return pd.Timestamp(ticker_ends[ok].max()), "inferred"
    return pd.NaT, "none"


def build_features(events: pd.DataFrame, earnings: pd.DataFrame, fundamentals: pd.DataFrame,
                   prices: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Таблица `features`: сюрприз и показатели роста для каждого события."""
    if events.empty:
        return empty("features")
    fc = cfg.features
    tol = int(fc["quarter_end_tolerance_days"])
    max_lag = int(cfg.validation["max_report_lag_days"])
    rules = cfg.surprise.get("exclude_consensus", [])
    price_day = int(cfg.surprise["price_day"])
    cur_lag = int(fc.get("max_current_filed_lag_days", 100))

    earnings = apply_eps_scale(earnings, cfg.surprise.get("eps_scale", []))
    qf_all = quarterly_facts(fundamentals, cfg)
    cal = trading_calendar(prices, cfg.benchmark)
    close = prices.pivot(index="date", columns="ticker", values="close").reindex(cal)

    e = events.merge(earnings[["ticker", "report_date", "eps_reported", "eps_estimated", "eps_surprise_pct"]],
                     on=["ticker", "report_date"], how="left", validate="one_to_one")

    rows = []
    for t, g in e.groupby("ticker", sort=True):
        qf = qf_all[qf_all["ticker"] == t]
        ends = np.sort(qf["end"].unique()).astype("datetime64[ns]")
        g = g.copy()
        pe = [_period_end(r, ends, tol, max_lag) for r in g.itertuples(index=False)]
        g["period_end"] = [p for p, _ in pe]
        g["period_source"] = [s for _, s in pe]
        # EPS того же квартала год назад — из того же источника (все отчёты earnings, не только события), для SUE
        et = earnings[earnings["ticker"] == t]
        pe_arr = np.array([_period_end(r, ends, tol, max_lag)[0] for r in et.itertuples(index=False)],
                          dtype="datetime64[ns]")
        eps_arr = et["eps_reported"].to_numpy(dtype=float)
        rev_by_c = {c: qf[qf["concept"] == c] for c in FLOW_CONCEPTS}
        for r in g.itertuples(index=False):
            eps_prev = np.nan
            if pd.notna(r.period_end):
                target = np.datetime64(r.period_end - pd.DateOffset(years=1))
                d = np.abs((pe_arr - target) / np.timedelta64(1, "D"))
                d = np.where(np.isnan(d), np.inf, d)
                if len(d) and d.min() <= tol:
                    eps_prev = eps_arr[int(np.argmin(d))]
            px = np.nan
            if pd.notna(r.day0) and t in close.columns:
                pos = int(cal.get_loc(r.day0)) - price_day
                if pos >= 0:
                    px = float(close[t].iloc[pos])
            excl = consensus_excluded(t, r.report_date, rules)
            s = surprise_measures(r.eps_reported, r.eps_estimated, eps_prev, px, consensus_ok=not excl)
            pr = pick_pair(rev_by_c["revenue"], "revenue", r.period_end, tol, r.report_date, cur_lag)
            pn = pick_pair(rev_by_c["net_income"], "net_income", r.period_end, tol, r.report_date, cur_lag)
            gf = growth_features(pr["cur"], pr["prev"], pn["cur"], pn["prev"], float(fc["ni_base_min_share"]))
            beat = np.nan if pd.isna(s["surp"]) else np.sign(r.eps_reported - r.eps_estimated)
            rows.append({
                "event_id": r.event_id, "ticker": t, "report_date": r.report_date, "day0": r.day0,
                "period_end": r.period_end, "period_source": r.period_source,
                "eps_reported": r.eps_reported, "eps_estimated": r.eps_estimated,
                "eps_prev_year": eps_prev, "eps_surprise_pct": r.eps_surprise_pct,
                "price_m2": px, **s, "consensus_excluded": excl,
                "beat_miss": {1.0: "beat", 0.0: "meet", -1.0: "miss"}.get(beat, "none"),
                "rev": pr["cur"], "rev_prev": pr["prev"], "rev_tag": pr["tag"],
                "ni": pn["cur"], "ni_prev": pn["prev"], "ni_tag": pn["tag"],
                "rev_filed": pr["cur_filed"], "rev_prev_filed": pr["prev_filed"],
                "ni_filed": pn["cur_filed"], "ni_prev_filed": pn["prev_filed"], **gf,
            })
    out = conform(pd.DataFrame(rows), "features").sort_values(["ticker", "report_date"]).reset_index(drop=True)
    _log_summary(out)
    return out


def _log_summary(f: pd.DataFrame) -> None:
    log.info("Сюрприз: %s", f["surprise_source"].value_counts().to_dict())
    log.info("Рост прибыли: %s", f["ni_growth_flag"].value_counts().to_dict())
    for col in ("rev_tag", "ni_tag"):
        used = f.groupby("ticker")[col].agg(lambda s: ",".join(sorted({str(v) for v in s.dropna()})))
        log.info("Теги XBRL (%s): %s", col, "; ".join(f"{t}={v}" for t, v in used.items()))
    miss = f[f["rev_growth"].isna() | f["margin_change"].isna()]
    if len(miss):
        log.warning("Нет роста выручки или маржи у %d событий: %s", len(miss), ", ".join(miss["event_id"].head(10)))


def surprise_checks(features: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Подозрительные консенсусы для ручной проверки (в формате data_quality_report).

    Только находит: |сюрприз| > surprise.check_abs_pct % от консенсуса. Решение (исключить
    консенсус) принимается вручную в config.yaml и записывается в PROJECT.md.
    """
    thr = float(cfg.surprise["check_abs_pct"])
    f = features[features["eps_surprise_pct"].abs() > thr]
    rows = [{"check": "large_surprise", "table": "earnings",
             "severity": "info" if r.consensus_excluded else "warning",
             "ticker": r.ticker, "key": r.event_id,
             "detail": (f"EPS {r.eps_reported:g} против консенсуса {r.eps_estimated:g} "
                        f"({r.eps_surprise_pct:+.1f}%)"
                        + (f"; консенсус исключён: {r.consensus_excluded}" if r.consensus_excluded else ""))}
            for r in f.itertuples(index=False)]
    return conform(pd.DataFrame(rows), "data_quality_report") if rows else empty("data_quality_report")
