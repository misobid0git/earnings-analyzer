"""Снимок данных и командная строка (интеграция этапа 1)."""

import pandas as pd
import pytest
import yaml

from src.main import main
from src.schemas import read_table, write_table
from src.snapshot import SnapshotError, load_snapshot, make_snapshot
from tests.conftest import SMALL_CONFIG


def test_snapshot_roundtrip(tmp_path, clean_tables):
    manifest = make_snapshot(clean_tables, tmp_path / "snap")
    assert manifest["tables"]["prices"]["rows"] == len(clean_tables["prices"])
    back = load_snapshot(tmp_path / "snap")
    for name, df in clean_tables.items():
        pd.testing.assert_frame_equal(back[name], df, check_exact=False, rtol=1e-9)


def test_snapshot_tamper_detected(tmp_path, clean_tables):
    make_snapshot(clean_tables, tmp_path / "snap")
    path = tmp_path / "snap" / "earnings.csv"
    path.write_text(path.read_text().replace("alphavantage", "alphavantagX", 1))
    with pytest.raises(SnapshotError, match="хеш"):
        load_snapshot(tmp_path / "snap")


def test_missing_snapshot_message(tmp_path):
    with pytest.raises(SnapshotError, match="download"):
        load_snapshot(tmp_path / "nothing")


@pytest.fixture
def project(tmp_path, clean_tables):
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(SMALL_CONFIG, allow_unicode=True), encoding="utf-8")
    proc = tmp_path / "data" / "processed"
    proc.mkdir(parents=True)
    for name, df in clean_tables.items():
        write_table(df, proc / f"{name}.csv", name)
    return tmp_path


def test_cli_validate_snapshot_flow(project, capsys):
    cfg = str(project / "config.yaml")
    assert main(["--config", cfg, "validate"]) == 0
    assert (project / "output" / "data_quality_report.csv").exists()
    assert main(["--config", cfg, "snapshot", "--note", "test"]) == 0
    assert (project / "data" / "snapshot" / "manifest.json").exists()
    assert main(["--config", cfg, "validate", "--source", "snapshot"]) == 0
    assert "Проверки данных" in capsys.readouterr().out


def test_cli_snapshot_refuses_bad_data(project, capsys):
    path = project / "data" / "processed" / "prices.csv"
    p = read_table(path, "prices")
    p.loc[5, "adj_close"] = -1.0
    write_table(p, path, "prices")
    cfg = str(project / "config.yaml")
    assert main(["--config", cfg, "validate"]) == 1
    assert main(["--config", cfg, "snapshot"]) == 1
    assert not (project / "data" / "snapshot" / "manifest.json").exists()
    assert "Снимок не создан" in capsys.readouterr().err
