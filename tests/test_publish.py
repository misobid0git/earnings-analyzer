"""Публикация итогового отчёта в docs/results/."""

import json

import pytest

from src.publish import PublishError, publish_results


def _output(tmp_path, dirty=False):
    out = tmp_path / "output"
    (out / "figures").mkdir(parents=True)
    (out / "cases").mkdir()
    (out / "figures" / "car_by_group.png").write_bytes(b"png")
    (out / "cases" / "AAA_2023-01-25.md").write_text("карточка")
    (out / "cases" / "OLD_2020-01-01.md").write_text("старая карточка от команды case")
    (out / "report.md").write_text("# отчёт\n| [AAA_2023-01-25](cases/AAA_2023-01-25.md) |\n", encoding="utf-8")
    for name in ("placebo.csv", "robustness.csv", "regression.csv", "abnormal_returns.csv"):
        (out / name).write_text("a,b\n1,2\n")
    (out / "run_manifest.json").write_text(json.dumps({"git": {"commit": "abc", "dirty": dirty}}))
    return out


def test_publish_copies_report_small_tables_and_referenced_cards(tmp_path):
    out = _output(tmp_path)
    dest = tmp_path / "docs" / "results"
    (dest / "stale").mkdir(parents=True)
    publish_results(out, dest)
    assert (dest / "report.md").exists() and (dest / "run_manifest.json").exists()
    assert (dest / "figures" / "car_by_group.png").exists()
    assert (dest / "regression.csv").exists() and (dest / "README.md").exists()
    assert not (dest / "abnormal_returns.csv").exists()            # большие таблицы не публикуем
    assert [p.name for p in (dest / "cases").iterdir()] == ["AAA_2023-01-25.md"]
    assert not (dest / "stale").exists()                           # папка пересоздаётся


def test_publish_refuses_dirty_tree(tmp_path):
    with pytest.raises(PublishError, match="не чистое"):
        publish_results(_output(tmp_path, dirty=True), tmp_path / "res")


def test_publish_refuses_processed_source(tmp_path):
    with pytest.raises(PublishError, match="снимка"):
        publish_results(_output(tmp_path), tmp_path / "res", source="processed")


def test_publish_requires_checks(tmp_path):
    out = _output(tmp_path)
    (out / "placebo.csv").unlink()
    with pytest.raises(PublishError, match="skip-checks"):
        publish_results(out, tmp_path / "res")
