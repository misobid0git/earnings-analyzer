"""Проверки метода (этап 4, ТЗ 5.3): placebo, перестановочный тест, устойчивость.

* `placebo_events` / `placebo` — случайные даты без отчётов (не ближе
  `robustness.placebo_min_distance` торговых дней к любому настоящему дню 0 компании);
  CAR считается тем же кодом (`metrics.event_study`). Ожидание: средний CAR ≈ 0,
  доля |SCAR| > 1,96 около 5%. Критерий успеха ТЗ 7: средний CAR[0; +1] незначим на
  уровне 5% и по модулю меньше `robustness.placebo_max_abs_mean`.
* `permutation_test` — сюрприз случайно переставляется между событиями
  `robustness.permutations` раз; реальные b₁ (полная регрессия) и разница CAR
  «верхняя − нижняя треть» сравниваются с распределением из перестановок.
* `bootstrap` — доверительные интервалы (95%, перцентильные) для среднего CAR[0; +1],
  разницы «верхняя − нижняя треть» и b₁ из повторных выборок с возвращением. Две схемы:
  «события» (каждое событие независимо) и «компании» (компания берётся целиком со всеми её
  отчётами: учитывает, что отчёты одной компании похожи). Свой генератор
  (`robustness.bootstrap_seed`), поэтому placebo и перестановки от него не зависят.
* `robustness_grid` — те же два вывода (разница третей и b₁) в вариантах: три модели ×
  два окна, без винзоризации, SUE вместо SURP, разные подвыборки. Вариант «устойчив»,
  если знак и значимость на 5% совпадают с основным расчётом.

Все случайные числа — из `numpy.random.default_rng(robustness.seed)`: результат
воспроизводится побайтно.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import stats as st

from .config import Config
from .events import trading_calendar
from .metrics import MODELS, ROBUSTNESS_MODELS
from .schemas import conform, empty
from .stats import SPECS, regression_sample, surprise_groups, t_test, welch_test

log = logging.getLogger(__name__)

ALL_MODELS = MODELS + ROBUSTNESS_MODELS   # market_model, market_adjusted, sector_model
ALPHA = 0.05   # уровень значимости ТЗ 7
Z_CRIT = float(st.norm.ppf(1 - ALPHA / 2))   # 1,96: |SCAR| выше — «значимое» событие


# --------------------------------------------------------------------------- placebo


def placebo_events(events: pd.DataFrame, calendar: pd.DatetimeIndex, cfg: Config,
                   rng: np.random.Generator) -> pd.DataFrame:
    """Случайные «события» в таблице формата events: для каждой компании
    draws × (число её событий) торговых дней периода выборки, не ближе min_distance
    торговых дней к любому её настоящему дню 0 (включая исключённые события).

    Даты выбираются без повторов; окно — event_main ([0; +1]), время «unknown» не ставится:
    у placebo нет времени отчёта, окно задаётся явно.
    """
    r = cfg.robustness
    draws = int(r["placebo_draws_per_event"])
    dist = int(r["placebo_min_distance"])
    a, b = (int(x) for x in cfg.windows["event_main"])
    in_sample = np.flatnonzero((calendar >= cfg.start_date) & (calendar <= cfg.end_date))
    rows = []
    for ticker in sorted(set(events["ticker"])):
        ev = events[events["ticker"] == ticker]
        real = calendar.get_indexer(pd.DatetimeIndex(ev["day0"].dropna()))
        real = real[real >= 0]
        if len(real):
            near = np.abs(in_sample[:, None] - real[None, :]).min(axis=1) < dist
            cand = in_sample[~near]
        else:
            cand = in_sample
        k = draws * len(ev)
        if len(cand) < k:
            raise ValueError(f"placebo {ticker}: кандидатов {len(cand)} меньше, чем нужно дат ({k})")
        pick = np.sort(rng.choice(cand, size=k, replace=False))
        for p in pick:
            d = calendar[p]
            rows.append({"event_id": f"{ticker}_P{d:%Y-%m-%d}", "ticker": ticker, "fiscal_date_ending": pd.NaT,
                         "report_date": d, "report_time": "unknown", "report_time_source": "none",
                         "time_check_8k": "unknown", "day0": d, "main_start": a, "main_end": b,
                         "status": "ok", "exclusion_reason": ""})
    return conform(pd.DataFrame(rows), "events")


def placebo_summary(car: pd.DataFrame, events: pd.DataFrame, sample: str) -> pd.DataFrame:
    """Средний CAR основного окна по моделям, t-тест и доля |SCAR| > 1,96 (ожидается ≈ 5%)."""
    ok = set(events.loc[events["status"] == "ok", "event_id"])
    c = car[(car["window"] == "main") & car["event_id"].isin(ok)]
    rows = []
    for model in [m for m in ALL_MODELS if m in set(c["model"])]:
        g = c[(c["model"] == model) & c["car"].notna()]
        t, p = t_test(g["car"])
        sig = (g["scar"].abs() > Z_CRIT).mean() if len(g) else np.nan
        rows.append({"sample": sample, "model": model, "n": len(g), "mean": float(g["car"].mean()),
                     "sd": float(g["car"].std(ddof=1)), "t_stat": t, "p_t": p, "share_sig": float(sig),
                     "mean_abs": float(g["car"].abs().mean())})
    return conform(pd.DataFrame(rows), "placebo") if rows else empty("placebo")


def placebo(events: pd.DataFrame, prices: pd.DataFrame, cfg: Config, real_car: pd.DataFrame,
            rng: np.random.Generator) -> dict:
    """Placebo-события, их CAR тремя моделями и сводка «placebo против настоящих событий»."""
    from .metrics import event_study

    cal = trading_calendar(prices, cfg.benchmark)
    pe = placebo_events(events, cal, cfg, rng)
    res = event_study(pe, prices, cfg, models=ALL_MODELS)
    summary = pd.concat([placebo_summary(res["car"], res["events"], "placebo"),
                         placebo_summary(real_car, events, "events")], ignore_index=True)
    return {"events": res["events"], "car": res["car"], "summary": summary}


def placebo_passed(summary: pd.DataFrame, cfg: Config) -> bool:
    """Критерий ТЗ 7 для основной модели: средний CAR placebo незначим и |средний| < порога."""
    r = summary[(summary["sample"] == "placebo") & (summary["model"] == cfg.analysis["model"])].iloc[0]
    return bool(r["p_t"] >= ALPHA and abs(r["mean"]) < float(cfg.robustness["placebo_max_abs_mean"]))


# --------------------------------------------------------------------------- перестановочный тест


def _design(d: pd.DataFrame, terms: list[str], quarter_fe: bool) -> np.ndarray:
    X = pd.concat([pd.Series(1.0, index=d.index, name="const"), d[terms]]
                  + ([pd.get_dummies(d["quarter"], prefix="fe", drop_first=True, dtype=float)] if quarter_fe else []),
                  axis=1)
    return X.to_numpy(dtype=float)


def _tercile_diff(car: np.ndarray, surprise: np.ndarray, n_groups: int) -> float:
    g = surprise_groups(pd.Series(surprise), n_groups).to_numpy()
    top, bottom = ("high", "low") if n_groups == 3 else (f"q{n_groups}", "q1")
    return float(np.nanmean(car[g == top]) - np.nanmean(car[g == bottom]))


def permutation_test(table: pd.DataFrame, cfg: Config, rng: np.random.Generator) -> dict:
    """Перестановочный тест (ТЗ 5.3) для b₁ полной регрессии и разницы «верхняя − нижняя треть».

    Перестановка сюрприза между событиями разрывает связь сюрприза с CAR, сохраняя
    распределения обеих величин, FE квартала и показатели роста. p = (1 + #{|stat*| ≥ |stat|}) / (1 + n).
    Регрессия — на той же выборке и с той же винзоризацией, что основная (stats.run_regressions);
    разница третей — по всем событиям с CAR и сюрпризом, как в group_tests.
    """
    a = cfg.analysis
    n = int(cfg.robustness["permutations"])
    winsor = tuple(float(x) for x in a["winsorize"])
    d = regression_sample(table, winsor)
    terms = SPECS["full"]
    j = 1 + terms.index("surprise")
    X = _design(d, terms, bool(a["quarter_fe"]))
    y = d["car"].to_numpy()
    s = d["surprise"].to_numpy()
    do_reg = len(d) > X.shape[1]          # иначе регрессия не определена (как в run_regressions)
    b_real = float(np.linalg.lstsq(X, y, rcond=None)[0][j]) if do_reg else np.nan

    g = table.dropna(subset=["car", "surprise"])
    gc, gs = g["car"].to_numpy(), g["surprise"].to_numpy()
    ng = int(a["surprise_groups"])
    do_diff = len(g) >= 2 * ng
    diff_real = _tercile_diff(gc, gs, ng) if do_diff else np.nan

    b_perm, diff_perm = np.full(n, np.nan), np.full(n, np.nan)
    for k in range(n):
        if do_reg:
            Xp = X.copy()
            Xp[:, j] = rng.permutation(s)
            b_perm[k] = np.linalg.lstsq(Xp, y, rcond=None)[0][j]
        if do_diff:
            diff_perm[k] = _tercile_diff(gc, rng.permutation(gs), ng)

    def row(stat, real, perm):
        if np.isnan(real):
            return {"statistic": stat, "real": np.nan, "perm_mean": np.nan, "perm_sd": np.nan, "perm_q025": np.nan,
                    "perm_q975": np.nan, "n_perm": n, "n_extreme": 0, "p_value": np.nan}
        ext = int((np.abs(perm) >= abs(real)).sum())
        return {"statistic": stat, "real": real, "perm_mean": float(perm.mean()), "perm_sd": float(perm.std(ddof=1)),
                "perm_q025": float(np.quantile(perm, 0.025)), "perm_q975": float(np.quantile(perm, 0.975)),
                "n_perm": n, "n_extreme": ext, "p_value": float((1 + ext) / (1 + n))}

    summary = conform(pd.DataFrame([row("b1_full", b_real, b_perm), row("high_minus_low", diff_real, diff_perm)]),
                      "permutation")
    return {"summary": summary, "b1": b_perm, "diff": diff_perm}


# --------------------------------------------------------------------------- бутстрап


BOOT_SCHEMES = ("event", "firm")
BOOT_STATS = ("mean_car", "high_minus_low", "b1_full")


def _boot_index(groups: np.ndarray, scheme: str, rng: np.random.Generator) -> np.ndarray:
    """Номера строк одной бутстрап-выборки. event — n строк с возвращением; firm — столько же
    компаний с возвращением, каждая со всеми своими строками (кластерный бутстрап)."""
    n = len(groups)
    if scheme == "event":
        return rng.integers(0, n, size=n)
    if scheme == "firm":
        firms = np.unique(groups)
        pick = rng.choice(firms, size=len(firms), replace=True)
        rows = {f: np.flatnonzero(groups == f) for f in firms}
        return np.concatenate([rows[f] for f in pick])
    raise ValueError(f"Неизвестная схема бутстрапа {scheme}")


def bootstrap(table: pd.DataFrame, cfg: Config, rng: np.random.Generator | None = None) -> dict:
    """Бутстрап (замечание преподавателя к placebo): распределение трёх главных чисел при повторных
    выборках с возвращением.

    * mean_car — средний CAR основного окна по всем событиям в расчёте;
    * high_minus_low — разница средних CAR «верхняя − нижняя треть сюрприза» (трети пересчитываются
      в каждой выборке, как в основном расчёте);
    * b1_full — b₁ полной регрессии (та же выборка, винзоризация и FE квартала, что в основной).

    ДИ — 2,5% и 97,5% перцентили. p — двусторонний: 2·min(доля stat* ≤ 0, доля stat* ≥ 0)
    с поправкой (1 + k) / (1 + n), не больше 1. «Значим», если 0 вне ДИ.
    """
    from .config import ConfigError

    r = cfg.robustness
    if missing := [k for k in ("bootstrap_seed", "bootstrap_draws") if k not in r]:
        raise ConfigError(f"В config.yaml нет ключей robustness: {missing}")
    n = int(r["bootstrap_draws"])
    rng = rng if rng is not None else np.random.default_rng(int(r["bootstrap_seed"]))
    a = cfg.analysis
    ng = int(a["surprise_groups"])

    m = table.dropna(subset=["car"])
    mc, mt = m["car"].to_numpy(), m["ticker"].to_numpy()
    g = table.dropna(subset=["car", "surprise"])
    gc, gs, gt = g["car"].to_numpy(), g["surprise"].to_numpy(), g["ticker"].to_numpy()
    d = regression_sample(table, tuple(float(x) for x in a["winsorize"]))
    terms = SPECS["full"]
    j = 1 + terms.index("surprise")
    X, y, dt = _design(d, terms, bool(a["quarter_fe"])), d["car"].to_numpy(), d["ticker"].to_numpy()
    do_reg = len(d) > X.shape[1]
    do_diff = len(g) >= 2 * ng

    def b1(idx=None):
        Xi, yi = (X, y) if idx is None else (X[idx], y[idx])
        return float(np.linalg.lstsq(Xi, yi, rcond=None)[0][j])

    real = {"mean_car": float(mc.mean()) if len(mc) else np.nan,
            "high_minus_low": _tercile_diff(gc, gs, ng) if do_diff else np.nan,
            "b1_full": b1() if do_reg else np.nan}
    draws = {}
    rows = []
    for scheme in BOOT_SCHEMES:
        out = {k: np.full(n, np.nan) for k in BOOT_STATS}
        for k in range(n):
            if len(mc):
                out["mean_car"][k] = mc[_boot_index(mt, scheme, rng)].mean()
            if do_diff:
                i = _boot_index(gt, scheme, rng)
                out["high_minus_low"][k] = _tercile_diff(gc[i], gs[i], ng)
            if do_reg:
                out["b1_full"][k] = b1(_boot_index(dt, scheme, rng))
        for stat in BOOT_STATS:
            x = out[stat][~np.isnan(out[stat])]
            draws[(stat, scheme)] = x
            if not len(x):
                rows.append({"statistic": stat, "scheme": scheme, "real": real[stat], "boot_mean": np.nan,
                             "boot_se": np.nan, "ci_low": np.nan, "ci_high": np.nan, "n_boot": 0,
                             "p_value": np.nan, "significant": False})
                continue
            lo, hi = np.quantile(x, [0.025, 0.975])
            k_tail = min(int((x <= 0).sum()), int((x >= 0).sum()))
            rows.append({"statistic": stat, "scheme": scheme, "real": real[stat], "boot_mean": float(x.mean()),
                         "boot_se": float(x.std(ddof=1)), "ci_low": float(lo), "ci_high": float(hi),
                         "n_boot": len(x), "p_value": float(min(1.0, 2 * (1 + k_tail) / (1 + len(x)))),
                         "significant": bool(lo > 0 or hi < 0)})
    return {"summary": conform(pd.DataFrame(rows), "bootstrap"), "draws": draws}


# --------------------------------------------------------------------------- устойчивость


def _variants(cfg: Config) -> list[dict]:
    """Основной расчёт, сетка «модель × окно» (ТЗ 5.3) и изменения по одному параметру."""
    base = {"model": cfg.analysis["model"], "window": "main", "surprise": "surprise", "sample": "all", "winsor": True}
    out = [{"variant": "base", **base}]
    for model in ALL_MODELS:
        for window in ("main", "event_wide"):
            if (model, window) != (base["model"], base["window"]):
                out.append({"variant": f"{model}/{window}", **base, "model": model, "window": window})
    out += [
        {"variant": "no_winsor", **base, "winsor": False},
        {"variant": "sue", **base, "surprise": "sue"},
        {"variant": "sue_sample", **base, "sample": "sue_available"},
        {"variant": "consensus_only", **base, "sample": "consensus_only"},
        {"variant": "alphavantage_only", **base, "sample": "alphavantage_only"},
        {"variant": "time_confirmed_8k", **base, "sample": "time_confirmed_8k"},
        {"variant": "no_confounded", **base, "sample": "no_confounded"},
        # Замечания рецензента (декабрь 2026): п. 3, 9, 11
        {"variant": "no_basis_flag", **base, "sample": "no_basis_flag"},
        {"variant": "no_confounded_8k", **base, "sample": "no_confounded_8k"},
        {"variant": "cluster_firm", **base, "cluster": "firm"},
        {"variant": "cluster_firm_week", **base, "cluster": "firm_week"},
    ]
    return out


SAMPLE_NAMES = {
    "all": "все события",
    "consensus_only": "только события с консенсусом (без SUE)",
    "alphavantage_only": "только консенсус Alpha Vantage (с 17.12.2026 это все события, совпадает с основным расчётом)",
    "time_confirmed_8k": "только время отчёта, подтверждённое 8-K",
    "sue_available": "SURP на тех же событиях, что SUE (есть EPS год назад)",
    "no_confounded": "без событий с другими новостями того же дня (analysis.case_notes)",
    "no_basis_flag": "без событий, где EPS источника = GAAP, а консенсус далеко (база GAAP/adjusted под вопросом)",
    "no_confounded_8k": "без событий с существенными пунктами 8-K рядом с отчётом и ручных пометок",
}
CLUSTER_NAMES = {"week": "неделя отчёта", "firm": "компания", "firm_week": "компания и неделя (двусторонняя)"}


def _sample_mask(t: pd.DataFrame, sample: str, cfg: Config) -> pd.Series:
    if sample == "all":
        return pd.Series(True, index=t.index)
    if sample == "consensus_only":
        return t["surprise_source"] == "consensus"
    if sample == "alphavantage_only":
        return t["earnings_source"] == "alphavantage"
    if sample == "sue_available":
        return t["sue"].notna()
    if sample == "time_confirmed_8k":
        return t["time_check_8k"] == "match"
    if sample == "no_confounded":
        return ~t["event_id"].isin(set((cfg.analysis.get("case_notes") or {}).keys()))
    def flag(col):   # колонки нет (старая таблица, синтетика) — флагов нет
        return t[col].fillna(False).astype(bool) if col in t.columns else pd.Series(False, index=t.index)

    if sample == "no_basis_flag":
        return ~flag("basis_flag")
    if sample == "no_confounded_8k":
        return ~flag("confounded_8k") & ~t["event_id"].isin(set((cfg.analysis.get("case_notes") or {}).keys()))
    raise ValueError(f"Неизвестная подвыборка {sample}")


def robustness_table(table: pd.DataFrame, car: pd.DataFrame, events: pd.DataFrame,
                     earnings: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Одна строка на событие: всё из analysis_table + CAR всех моделей и окон + источник консенсуса."""
    c = car.assign(col=lambda x: "car__" + x["model"] + "__" + x["window"])
    wide = c.pivot(index="event_id", columns="col", values="car")
    src = earnings.assign(event_id=earnings["ticker"] + "_" + earnings["report_date"].dt.strftime("%Y-%m-%d"))
    src = src[["event_id", "source"]].rename(columns={"source": "earnings_source"})
    out = (table.merge(wide, left_on="event_id", right_index=True, how="left")
           .merge(events[["event_id", "time_check_8k"]], on="event_id", how="left")
           .merge(src, on="event_id", how="left"))
    return out


def clustered_diff(g: pd.DataFrame, terc: pd.Series, hi: str, lo: str, clusters2=None) -> tuple[float, float, float]:
    """Разница средних CAR «верхняя − нижняя треть» с кластеризованной ошибкой (п. 9 замечаний):
    МНК CAR на константу и индикатор верхней трети по событиям двух крайних третей,
    кластеры — колонка g["cluster"] (и clusters2 для двусторонней)."""
    from .stats import ols_cluster

    m = terc.isin([hi, lo]).to_numpy()
    sub = g[m]
    X = np.column_stack([np.ones(len(sub)), (terc[m] == hi).to_numpy(dtype=float)])
    r = ols_cluster(sub["car"].to_numpy(), X, sub["cluster"].to_numpy(),
                    None if clusters2 is None else np.asarray(clusters2)[m])
    return float(r["coef"][1]), float(r["t"][1]), float(r["p"][1])


def robustness_grid(rt: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Разница CAR «верхняя − нижняя треть» и b₁ полной регрессии в каждом варианте."""
    from .stats import run_regressions

    a = cfg.analysis
    winsor = tuple(float(x) for x in a["winsorize"])
    ng = int(a["surprise_groups"])
    rows = []
    for v in _variants(cfg):
        d = rt[_sample_mask(rt, v["sample"], cfg)].copy()
        d["car"] = d[f"car__{v['model']}__{v['window']}"]
        d["surprise"] = d[v["surprise"]]
        g = d.dropna(subset=["car", "surprise"])
        terc = surprise_groups(g["surprise"], ng)
        hi, lo = ("high", "low") if ng == 3 else (f"q{ng}", "q1")
        mean_hi, mean_lo = g.loc[terc == hi, "car"].mean(), g.loc[terc == lo, "car"].mean()
        cl = v.get("cluster", "week")
        if cl == "week":
            diff, t_diff, p_diff = welch_test(g.loc[terc == hi, "car"], g.loc[terc == lo, "car"])
            cluster2 = None
        else:
            d["cluster"] = d["ticker"]
            if cl == "firm_week":
                d["cluster2"] = d["report_date"].dt.to_period("W-SUN").astype(str)
            cluster2 = "cluster2" if cl == "firm_week" else None
            diff, t_diff, p_diff = clustered_diff(g.assign(cluster=d.loc[g.index, "cluster"]), terc, hi, lo,
                                                  g["report_date"].dt.to_period("W-SUN").astype(str)
                                                  if cl == "firm_week" else None)
        reg = run_regressions(d, winsor if v["winsor"] else (0.0, 1.0), bool(a["quarter_fe"]), cluster2)
        b = reg[(reg["spec"] == "full") & (reg["term"] == "surprise")]
        b = b.iloc[0] if len(b) else pd.Series({"coef": np.nan, "t_stat": np.nan, "p_value": np.nan, "n": 0})
        rows.append({**v, "cluster": cl, "n_events": len(g), "mean_high": mean_hi, "mean_low": mean_lo, "diff": diff,
                     "t_diff": t_diff, "p_diff": p_diff, "n_reg": int(b["n"]), "b1": b["coef"],
                     "t_b1": b["t_stat"], "p_b1": b["p_value"]})
    out = pd.DataFrame(rows)
    base = out.iloc[0]

    def same(x, p, bx, bp):
        return bool(np.sign(x) == np.sign(bx) and (p < ALPHA) == (bp < ALPHA))

    out["robust"] = [same(r.diff, r.p_diff, base["diff"], base["p_diff"])
                     and same(r.b1, r.p_b1, base["b1"], base["p_b1"]) for r in out.itertuples()]
    return conform(out, "robustness")


def run_robustness(res: dict, tables: dict, cfg: Config) -> dict:
    """Этап 4 целиком поверх результата run_analysis: CAR отраслевой моделью, placebo,
    перестановки, сетка устойчивости. Один генератор случайных чисел на весь этап."""
    from .config import ConfigError
    from .metrics import event_study

    need = ("seed", "placebo_draws_per_event", "placebo_min_distance", "placebo_max_abs_mean", "permutations")
    if missing := [k for k in need if k not in cfg.robustness]:
        raise ConfigError(f"В config.yaml нет ключей robustness: {missing}")
    rng = np.random.default_rng(int(cfg.robustness["seed"]))
    ok = res["events"][res["events"]["status"] == "ok"]
    sector = event_study(ok, tables["prices"], cfg, models=("sector_model",))
    car_all = pd.concat([res["car"], sector["car"]], ignore_index=True)
    pl = placebo(res["events"], tables["prices"], cfg, car_all, rng)
    perm = permutation_test(res["table"], cfg, rng)
    rt = robustness_table(res["table"], car_all, res["events"], tables["earnings"], cfg)
    grid = robustness_grid(rt, cfg)
    boot = bootstrap(res["table"], cfg)   # свой генератор: числа placebo и перестановок не меняются
    from .excess import excess_analysis

    excess = excess_analysis(res["table"], cfg)   # свой генератор (bootstrap_seed + 1)
    log.info("Этап 4: placebo %d событий, перестановок %d, вариантов устойчивости %d (устойчивы %d)",
             int((pl["events"]["status"] == "ok").sum()), int(cfg.robustness["permutations"]),
             len(grid), int(grid["robust"].sum()))
    return {"car_all": car_all, "placebo_events": pl["events"], "placebo_car": pl["car"],
            "placebo": pl["summary"], "placebo_passed": placebo_passed(pl["summary"], cfg),
            "permutation": perm["summary"], "perm_b1": perm["b1"], "perm_diff": perm["diff"],
            "robustness": grid, "bootstrap": boot["summary"], "boot_draws": boot["draws"],
            "excess_surprise": excess,
            "table": res["table"]}
