"""Публикация итогового отчёта в git (docs/results/): проверяющий видит результат на GitHub, ничего не запуская.

Копируется отчёт, графики, карточки событий, небольшие таблицы и штамп версии (run_manifest.json).
Большие таблицы (AR по дням, CAR, оценки моделей) не копируются: они воспроизводятся командой report.
Публикуется только результат со снимка и с чистого рабочего дерева git, чтобы штамп указывал на
коммит, из которого результат воспроизводится.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

PUBLISHED_TABLES = (
    "events.csv", "car_tests.csv", "group_tests.csv", "regression.csv", "placebo.csv", "permutation.csv",
    "robustness.csv", "bootstrap.csv", "consensus_accuracy.csv", "excess_surprise.csv", "surprise_checks.csv", "eps_audit_tickers.csv", "price_actions.csv",
)
PUBLISHED_FILES = ("report.md", "run_manifest.json", *PUBLISHED_TABLES)
PUBLISHED_DIRS = ("figures",)


class PublishError(RuntimeError):
    """Результат нельзя публиковать."""


def check_publishable(output_dir: Path, source: str) -> dict:
    if source != "snapshot":
        raise PublishError("Публикуется только результат со снимка (--source snapshot)")
    man_path = output_dir / "run_manifest.json"
    if not man_path.exists():
        raise PublishError(f"Нет {man_path}: сначала python -m src.main report")
    man = json.loads(man_path.read_text(encoding="utf-8"))
    git = man.get("git") or {}
    if not git.get("commit") or git.get("dirty", True):
        raise PublishError("Рабочее дерево git не чистое (или git недоступен): закоммитьте изменения и "
                           "пересчитайте report, иначе штамп не укажет на воспроизводимую версию")
    return man


def publish_results(output_dir: Path, dest: Path, source: str = "snapshot") -> list[Path]:
    """Скопировать опубликованные файлы output_dir → dest (dest очищается)."""
    check_publishable(output_dir, source)
    missing = [n for n in ("report.md", *PUBLISHED_DIRS) if not (output_dir / n).exists()]
    missing += [n for n in ("placebo.csv", "robustness.csv") if not (output_dir / n).exists()]
    if missing:
        raise PublishError(f"В {output_dir} нет {missing}: запустите report без --skip-checks")
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    copied = []
    for name in PUBLISHED_FILES:
        src = output_dir / name
        if src.exists():
            shutil.copy2(src, dest / name)
            copied.append(dest / name)
    for d in PUBLISHED_DIRS:
        shutil.copytree(output_dir / d, dest / d)
        copied.extend(sorted((dest / d).rglob("*")))
    # Карточки — только те, на которые ссылается отчёт (в output/cases/ могут лежать старые от команды case).
    report = (output_dir / "report.md").read_text(encoding="utf-8")
    cards = sorted(set(re.findall(r"\(cases/([A-Za-z0-9_.-]+\.md)\)", report)))
    (dest / "cases").mkdir()
    for c in cards:
        shutil.copy2(output_dir / "cases" / c, dest / "cases" / c)
        copied.append(dest / "cases" / c)
    (dest / "README.md").write_text(
        "# Итоговые результаты\n\n"
        "Копия `output/` после `python -m src.main report` со снимка данных: [report.md](report.md) — отчёт,\n"
        "`figures/` — графики, `cases/` — карточки событий, `*.csv` — небольшие таблицы,\n"
        "[run_manifest.json](run_manifest.json) — по какой версии кода, конфигурации и данных посчитано.\n"
        "Не редактировать руками: обновляется командой `python -m src.main report --publish`.\n",
        encoding="utf-8")
    return copied
