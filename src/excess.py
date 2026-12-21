"""Сюрприз сверх обычного для компании (продолжение замечания про точность консенсуса, декабрь 2026).

Компании превышают консенсус в 84% отчётов, у каждой — свой «обычный запас». Если рынок это знает,
он должен реагировать не на весь SURP, а на его часть сверх обычного:

    typical_t = среднее SURP компании за последние до `max_prior` прошлых отчётов (не меньше `min_prior`),
    excess_t  = SURP_t − typical_t.

Обычный запас считается только по отчётам, вышедшим раньше текущего (без look-ahead) и только по
событиям, где сюрприз посчитан от консенсуса. Первые `min_prior` отчётов компании выпадают.

Сравнение — на одной выборке (события, где есть CAR, SURP и typical):
* трети по SURP и по excess: разница CAR «верхняя − нижняя»;
* регрессии CAR на SURP, на excess и на разложение SURP = typical + excess
  (FE квартала, кластеры по неделе, как в основной регрессии); если рынок «вычитает» обычный запас,
  коэффициент при typical ≈ 0, а при excess > 0;
* 95% ДИ — бутстрап компаний целиком (`robustness.bootstrap_*`); строка excess_minus_typical —
  разница коэффициентов разложения, p — по бутстрапу.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config, ConfigError
from .schemas import conform, empty
from .stats import ols_cluster, surprise_groups, welch_test, winsorize


def add_excess_surprise(table: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Колонки surp_typical, surp_excess, n_prior. Только прошлые отчёты с консенсусом той же компании."""
    e = cfg.surprise.get("excess")
    if not e:
        raise ConfigError("В config.yaml нет surprise.excess (min_prior, max_prior)")
    lo, hi = int(e["min_prior"]), int(e["max_prior"])
    t = table.copy()
    t["surp_typical"] = np.nan
    t["n_prior"] = 0
    for _, g in t.sort_values("report_date").groupby("ticker", sort=False):
        hist: list[float] = []
        for i, r in g.iterrows():
            past = hist[-hi:]
            t.loc[i, "n_prior"] = len(past)
            if len(past) >= lo:
                t.loc[i, "surp_typical"] = float(np.mean(past))
            if r["surprise_source"] == "consensus" and pd.notna(r["surp"]):
                hist.append(float(r["surp"]))   # доступно рынку после этого отчёта
    ok = (t["surprise_source"] == "consensus") & t["surp"].notna()
    t["surp_excess"] = np.where(ok, t["surp"] - t["surp_typical"], np.nan)
    return t


def _sample(t: pd.DataFrame, winsor) -> pd.DataFrame:
    d = t.dropna(subset=["car", "surp", "surp_typical", "surp_excess"]).copy()
    d = d[d["surprise_source"] == "consensus"]
    for c in ("car", "surp", "surp_typical"):
        d[c] = winsorize(d[c].to_numpy(), *winsor)
    # excess — после винзоризации SURP и typical: тождество SURP = typical + excess сохраняется,
    # и регрессия на разложение вкладывает в себя регрессию на SURP
    d["surp_excess"] = d["surp"] - d["surp_typical"]
    return d


SPECS = {"surp": ["surp"], "excess": ["surp_excess"], "decomposition": ["surp_typical", "surp_excess"]}


def _X(d: pd.DataFrame, terms: list[str], fe: pd.DataFrame | None) -> np.ndarray:
    parts = [pd.Series(1.0, index=d.index, name="const"), d[terms]] + ([fe] if fe is not None else [])
    return pd.concat(parts, axis=1).to_numpy(dtype=float)


def _diff(car, s, ng=3):
    g = surprise_groups(pd.Series(s), ng).to_numpy()
    return float(np.nanmean(car[g == "high"]) - np.nanmean(car[g == "low"]))


def excess_analysis(table: pd.DataFrame, cfg: Config, rng: np.random.Generator | None = None) -> pd.DataFrame:
    """Таблица сравнения SURP и сюрприза сверх обычного (контракт excess_surprise)."""
    a, r = cfg.analysis, cfg.robustness
    winsor = tuple(float(x) for x in a["winsorize"])
    t = add_excess_surprise(table, cfg)
    d = _sample(t, winsor)
    if len(d) < 30:
        return empty("excess_surprise")
    rng = rng if rng is not None else np.random.default_rng(int(r["bootstrap_seed"]) + 1)
    n_boot = int(r["bootstrap_draws"])
    fe = pd.get_dummies(d["quarter"], prefix="fe", drop_first=True, dtype=float) if a["quarter_fe"] else None
    y = d["car"].to_numpy()
    firms = d["ticker"].to_numpy()
    uniq = np.unique(firms)
    rows_of = {f: np.flatnonzero(firms == f) for f in uniq}
    boots = [np.concatenate([rows_of[f] for f in rng.choice(uniq, size=len(uniq), replace=True)])
             for _ in range(n_boot)]

    out = []
    for measure in ("surp", "surp_excess"):
        s = d[measure].to_numpy()
        g = surprise_groups(pd.Series(s), 3).to_numpy()
        diff, tt, p = welch_test(y[g == "high"], y[g == "low"])
        bd = np.array([_diff(y[i], s[i]) for i in boots])
        out.append({"analysis": "terciles", "spec": measure, "term": "high_minus_low", "coef": diff, "t_stat": tt,
                    "p_value": p, "ci_low": float(np.nanquantile(bd, 0.025)),
                    "ci_high": float(np.nanquantile(bd, 0.975)), "r2": np.nan, "n": len(d)})
    for spec, terms in SPECS.items():
        X = _X(d, terms, fe)
        res = ols_cluster(y, X, d["cluster"].to_numpy())
        bc = np.array([np.linalg.lstsq(X[i], y[i], rcond=None)[0][1:1 + len(terms)] for i in boots])
        for k, term in enumerate(terms):
            out.append({"analysis": "regression", "spec": spec, "term": term, "coef": float(res["coef"][1 + k]),
                        "t_stat": float(res["t"][1 + k]), "p_value": float(res["p"][1 + k]),
                        "ci_low": float(np.quantile(bc[:, k], 0.025)), "ci_high": float(np.quantile(bc[:, k], 0.975)),
                        "r2": float(res["r2"]), "n": int(res["n"])})
        if spec == "decomposition":   # одинаково ли рынок реагирует на обычный запас и на «сверх обычного»
            bd = bc[:, 1] - bc[:, 0]
            k_tail = min(int((bd <= 0).sum()), int((bd >= 0).sum()))
            out.append({"analysis": "regression", "spec": spec, "term": "excess_minus_typical",
                        "coef": float(res["coef"][2] - res["coef"][1]), "t_stat": np.nan,
                        "p_value": float(min(1.0, 2 * (1 + k_tail) / (1 + len(bd)))),
                        "ci_low": float(np.quantile(bd, 0.025)), "ci_high": float(np.quantile(bd, 0.975)),
                        "r2": float(res["r2"]), "n": int(res["n"])})
    return conform(pd.DataFrame(out), "excess_surprise")
