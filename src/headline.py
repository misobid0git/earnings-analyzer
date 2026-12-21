"""Ключевые числа результата (этап 4, ТЗ 5.1: регрессионные тесты).

`compute_headline` собирает в один словарь числа, которые попадают в отчёт и на защиту.
`tests/test_headline.py` сверяет их с `tests/expected/headline.json`: любое изменение кода,
конфига или снимка, которое сдвигает результат, роняет тест. Если изменение намеренное
(новый снимок данных, утверждённая командой правка метода), числа обновляются командой
`python -m src.main headline --write`, а причина пишется в PROJECT.md.

В файле хранятся и SHA-256 таблиц снимка: при новом снимке тест сразу говорит, что
числа надо пересчитать, а не показывает десятки непонятных расхождений.
"""

from __future__ import annotations

import json
from pathlib import Path

from .config import ROOT, Config

EXPECTED = ROOT / "tests" / "expected" / "headline.json"


def _snapshot_hashes(cfg: Config) -> dict:
    m = json.loads((cfg.path("snapshot") / "manifest.json").read_text(encoding="utf-8"))
    return {name: t["sha256"] for name, t in sorted(m["tables"].items())}


def compute_headline(res: dict, rob: dict, cfg: Config) -> dict:
    model = cfg.analysis["model"]
    ev = res["events"]
    ct = res["car_tests"].set_index(["model", "window"])
    gt = res["group_tests"]
    reg = res["regression"].set_index(["spec", "term"])
    pl = rob["placebo"].set_index(["sample", "model"])
    perm = rob["permutation"].set_index("statistic")
    grid = rob["robustness"].set_index("variant")
    par = res["paradox"]

    def grp(grouping, group, window="main", col="mean"):
        x = gt[(gt["grouping"] == grouping) & (gt["group"] == group) & (gt["model"] == model) & (gt["window"] == window)]
        return float(x[col].iloc[0])

    from .provenance import config_hash

    h = {
        "snapshot_sha256": _snapshot_hashes(cfg),
        "config_sha256": config_hash(cfg),
        "events_total": int(len(ev)),
        "events_ok": int((ev["status"] == "ok").sum()),
        "mean_car_main": float(ct.loc[(model, "main"), "mean"]),
        "mean_car_main_p": float(ct.loc[(model, "main"), "p_t"]),
        "tercile_low_car": grp("surprise_tercile", "low"),
        "tercile_mid_car": grp("surprise_tercile", "mid"),
        "tercile_high_car": grp("surprise_tercile", "high"),
        "high_minus_low": grp("surprise_tercile", "high_minus_low"),
        "high_minus_low_t": grp("surprise_tercile", "high_minus_low", col="t_stat"),
        "drift_high_minus_low": grp("surprise_tercile", "high_minus_low", window="drift"),
        "drift_high_minus_low_p": grp("surprise_tercile", "high_minus_low", window="drift", col="p_t"),
        "reg_n": int(reg.loc[("full", "surprise"), "n"]),
        "b1_full": float(reg.loc[("full", "surprise"), "coef"]),
        "b1_full_t": float(reg.loc[("full", "surprise"), "t_stat"]),
        "r2_fe_only": float(reg.loc[("fe_only", "const"), "r2"]),
        "r2_surp": float(reg.loc[("surp", "surprise"), "r2"]),
        "r2_growth": float(reg.loc[("growth", "const"), "r2"]),
        "r2_full": float(reg.loc[("full", "surprise"), "r2"]),
        "paradox_n": int(len(par)),
        "paradox_explained": int(((par["surprise"] < 0) | (par["margin_change"] < 0)).sum()),
        "placebo_n": int(pl.loc[("placebo", model), "n"]),
        "placebo_mean_car": float(pl.loc[("placebo", model), "mean"]),
        "placebo_p": float(pl.loc[("placebo", model), "p_t"]),
        "placebo_share_sig": float(pl.loc[("placebo", model), "share_sig"]),
        "placebo_passed": bool(rob["placebo_passed"]),
        "perm_b1_p": float(perm.loc["b1_full", "p_value"]),
        "perm_diff_p": float(perm.loc["high_minus_low", "p_value"]),
        "robust_variants": {v: bool(r["robust"]) for v, r in grid.iterrows()},
        "robust_b1": {v: float(r["b1"]) for v, r in grid.iterrows()},
    }
    if "run_up" in set(gt["window"]):   # широкие окна (замечание преподавателя)
        h["run_up_high_minus_low"] = grp("surprise_tercile", "high_minus_low", window="run_up")
        h["run_up_high_minus_low_p"] = grp("surprise_tercile", "high_minus_low", window="run_up", col="p_t")
        h["long_high_minus_low"] = grp("surprise_tercile", "high_minus_low", window="long")
        h["long_high_minus_low_t"] = grp("surprise_tercile", "high_minus_low", window="long", col="t_stat")
    if "bootstrap" in rob:
        b = rob["bootstrap"].set_index(["statistic", "scheme"])
        h["bootstrap_ci"] = {f"{s}/{k}": {"low": float(b.loc[(s, k), "ci_low"]), "high": float(b.loc[(s, k), "ci_high"])}
                             for s, k in b.index}
    if "excess_surprise" in rob and len(rob["excess_surprise"]):
        x = rob["excess_surprise"].set_index(["analysis", "spec", "term"])
        h["excess"] = {
            "n": int(x.loc[("regression", "surp", "surp"), "n"]),
            "terciles_surp": float(x.loc[("terciles", "surp", "high_minus_low"), "coef"]),
            "terciles_excess": float(x.loc[("terciles", "surp_excess", "high_minus_low"), "coef"]),
            "r2_surp": float(x.loc[("regression", "surp", "surp"), "r2"]),
            "r2_excess": float(x.loc[("regression", "excess", "surp_excess"), "r2"]),
            "b_typical": float(x.loc[("regression", "decomposition", "surp_typical"), "coef"]),
            "b_excess": float(x.loc[("regression", "decomposition", "surp_excess"), "coef"]),
            "diff_p": float(x.loc[("regression", "decomposition", "excess_minus_typical"), "p_value"]),
        }
    if "consensus_accuracy" in res:
        ca = res["consensus_accuracy"].set_index(["level", "key"])
        h["consensus_share_beat"] = float(ca.loc[("all", "all"), "share_beat"])
        h["consensus_bias_t"] = float(ca.loc[("all", "all"), "t_bias"])
    return h


def write_expected(h: dict, path: Path = EXPECTED) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(h, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_expected(path: Path = EXPECTED) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
