"""Штамп версии результата (п. 17 замечаний): какой код, какие данные и какой config дали отчёт.

`provenance(cfg)` собирает: коммит git (и есть ли незакоммиченные изменения), версию кода,
SHA-256 таблиц снимка (из manifest.json), SHA-256 конфигурации, версии Python и пакетов, время.
Хэш конфигурации считается по разобранному YAML (ключи отсортированы), поэтому правка
комментариев в config.yaml его не меняет, а любое изменение параметра — меняет.
Штамп пишется в начало output/report.md и в output/run_manifest.json; хэш конфигурации
хранится и в tests/expected/headline.json — тест сообщит, если числа зафиксированы на другом конфиге.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone

from . import __version__
from .config import ROOT, Config


def config_hash(cfg: Config) -> str:
    """SHA-256 разобранного config.yaml (без пути проекта)."""
    blob = json.dumps(cfg.raw, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def snapshot_hashes(cfg: Config) -> dict:
    """SHA-256 таблиц из manifest.json снимка; нет снимка (расчёт на data/processed) — пусто."""
    path = cfg.path("snapshot") / "manifest.json"
    if not path.exists():
        return {}
    m = json.loads(path.read_text(encoding="utf-8"))
    return {name: t["sha256"] for name, t in sorted(m["tables"].items())}


def git_state(root=ROOT) -> dict:
    """Коммит и «грязность» рабочей копии; без git — unknown (расчёт от этого не зависит)."""
    def run(*args):
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=10, check=True).stdout

    try:
        commit = run("rev-parse", "HEAD").strip()
        dirty = bool(run("status", "--porcelain", "--untracked-files=no").strip())
    except (OSError, subprocess.SubprocessError):
        return {"commit": "unknown", "dirty": None}
    return {"commit": commit, "dirty": dirty}


def provenance(cfg: Config) -> dict:
    import numpy
    import pandas
    import scipy

    return {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "code_version": __version__,
        "git": git_state(cfg.root),
        "config_sha256": config_hash(cfg),
        "snapshot_sha256": snapshot_hashes(cfg),
        "python": platform.python_version(),
        "packages": {"pandas": pandas.__version__, "numpy": numpy.__version__, "scipy": scipy.__version__},
    }


def provenance_md(p: dict) -> list[str]:
    g = p["git"]
    commit = g["commit"][:12] + (" (есть незакоммиченные изменения)" if g.get("dirty") else "")
    snap = ", ".join(f"{k} {v[:12]}" for k, v in p["snapshot_sha256"].items()) or "нет (data/processed)"
    return ["> **Версия результата.** Код: v" + p["code_version"] + ", коммит " + commit
            + f". Конфигурация: sha256 {p['config_sha256'][:12]}. Снимок данных: {snap}. "
            + f"Python {p['python']}, pandas {p['packages']['pandas']}. Создан {p['created_utc']}. "
            + "Полный штамп — output/run_manifest.json.", ""]
