"""Замороженный снимок данных в data/snapshot/ (в git).

Снимок — это обработанные таблицы по контрактам + manifest.json с хешами SHA-256.
Тесты и демо работают только со снимком, без сети; при чтении хеши сверяются,
поэтому незаметно испортить снимок нельзя.
"""

from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import __version__
from .schemas import read_table, write_table

TABLES = ("earnings", "prices", "fundamentals", "filings_8k")


class SnapshotError(RuntimeError):
    """Снимок отсутствует или повреждён."""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_snapshot(tables: dict[str, pd.DataFrame], snap_dir: Path, note: str = "") -> dict:
    snap_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for name in TABLES:
        path = snap_dir / f"{name}.csv"
        write_table(tables[name], path, name)
        files[name] = {"file": path.name, "rows": int(len(tables[name])), "sha256": sha256(path)}
    manifest = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "code_version": __version__,
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "note": note,
        "tables": files,
    }
    (snap_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def load_snapshot(snap_dir: Path, verify: bool = True) -> dict[str, pd.DataFrame]:
    mpath = snap_dir / "manifest.json"
    if not mpath.exists():
        raise SnapshotError(f"Нет снимка: {mpath}. Сначала: python -m src.main download && python -m src.main snapshot")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    out = {}
    for name in TABLES:
        meta = manifest["tables"][name]
        path = snap_dir / meta["file"]
        if verify and sha256(path) != meta["sha256"]:
            raise SnapshotError(f"{path}: хеш не совпадает с manifest.json — файл изменён после снимка")
        out[name] = read_table(path, name)
    return out
