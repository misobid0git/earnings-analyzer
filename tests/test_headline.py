"""Регрессионные тесты (ТЗ 5.1): ключевые числа на снимке зафиксированы в tests/expected/headline.json.

Если тест упал:
* изменился снимок данных — тест скажет об этом первым; пересчитайте числа
  (`python -m src.main headline --write`), посмотрите diff и объясните изменения в PROJECT.md;
* снимок тот же, а числа сдвинулись — изменение кода или config.yaml поменяло результат.
  Это либо ошибка, либо осознанное решение команды; во втором случае — так же, через --write.
Ослаблять допуски, чтобы тест прошёл, нельзя (AGENTS.md).
"""

import math

import pytest

from src.config import load_config
from src.headline import _snapshot_hashes, compute_headline, read_expected
from src.main import run_analysis
from src.robustness import run_robustness
from src.snapshot import load_snapshot

REL = 1e-9   # числа детерминированы (seed в config.yaml); допуск только на округление float


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def expected():
    return read_expected()


@pytest.fixture(scope="module")
def actual(cfg):
    tables = load_snapshot(cfg.path("snapshot"))
    res = run_analysis(tables, cfg)
    return compute_headline(res, run_robustness(res, tables, cfg), cfg)


def test_snapshot_is_the_one_numbers_were_fixed_on(cfg, expected):
    assert _snapshot_hashes(cfg) == expected["snapshot_sha256"], (
        "Снимок data/snapshot/ изменился: пересчитайте ключевые числа (python -m src.main headline --write) "
        "и объясните изменения в PROJECT.md")


def test_numbers_were_fixed_on_this_config(cfg, expected):
    """п. 17 замечаний: числа в headline.json соответствуют текущему config.yaml."""
    from src.provenance import config_hash

    assert config_hash(cfg) == expected["config_sha256"], (
        "config.yaml изменился после фиксации чисел: пересчитайте (python -m src.main headline --write) "
        "и запишите причину в PROJECT.md")


def _flat(d, prefix=""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from _flat(v, f"{prefix}{k}.")
        else:
            yield f"{prefix}{k}", v


def test_headline_numbers(actual, expected):
    skip = ("snapshot_sha256", "config_sha256")
    exp = dict(_flat({k: v for k, v in expected.items() if k not in skip}))
    act = dict(_flat({k: v for k, v in actual.items() if k not in skip}))
    assert set(act) == set(exp), f"набор чисел изменился: {sorted(set(act) ^ set(exp))}"
    diff = []
    for k, e in exp.items():
        a = act[k]
        if isinstance(e, float):
            ok = math.isclose(a, e, rel_tol=REL, abs_tol=1e-15)
        else:
            ok = a == e
        if not ok:
            diff.append(f"{k}: было {e}, стало {a}")
    assert not diff, "Ключевые числа изменились:\n" + "\n".join(diff)


def test_headline_conclusions(actual):
    """Выводы, которые идут на защиту, в словах (дублируют числа, но читаются без JSON)."""
    a = actual
    assert a["events_ok"] == 600
    assert a["tercile_low_car"] < 0 < a["tercile_high_car"] and a["high_minus_low_t"] > 1.96       # RQ1
    assert a["b1_full"] > 0 and a["b1_full_t"] > 1.96 and a["r2_surp"] > a["r2_growth"]           # RQ2
    assert a["drift_high_minus_low_p"] > 0.05                                                      # RQ4: в основной модели дрейф незначим
    assert a["paradox_explained"] / a["paradox_n"] < 0.5                                         # RQ5 не подтверждён
    assert a["placebo_passed"] and abs(a["placebo_share_sig"] - 0.05) < 0.02                       # placebo (ТЗ 7)
    assert a["perm_b1_p"] < 0.01 and a["perm_diff_p"] < 0.01
    robust = a["robust_variants"]
    assert all(v for k, v in robust.items() if k != "sue") and not robust["sue"]
    # Замечания преподавателя (декабрь 2026)
    assert a["run_up_high_minus_low_p"] > 0.05                  # до отчёта цена не «знает» сюрприз
    assert a["long_high_minus_low_t"] > 1.96                    # в окне [−10; +20] разница сохраняется
    ci = a["bootstrap_ci"]
    for scheme in ("event", "firm"):                            # бутстрап: 0 вне 95% ДИ
        assert ci[f"high_minus_low/{scheme}"]["low"] > 0 and ci[f"b1_full/{scheme}"]["low"] > 0
        assert ci[f"mean_car/{scheme}"]["low"] < 0 < ci[f"mean_car/{scheme}"]["high"]
    assert a["consensus_share_beat"] > 0.5 and a["consensus_bias_t"] > 1.96   # консенсус занижен
    x = a["excess"]   # сюрприз сверх обычного не объясняет реакцию лучше полного SURP
    assert x["r2_excess"] < x["r2_surp"] and x["diff_p"] > 0.05
