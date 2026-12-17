"""Ручная сверка с пресс-релизами (ТЗ 5.2): выборка, шаблон, чтение заполненного файла, вердикты."""

import pandas as pd
import pytest
import yaml

from src.events import build_events
from src.main import main
from src.manual_check import (ManualCheckError, check_filled, make_template, parse_date, parse_number,
                              parse_time, read_filled, sample_events, sec_8k_url, write_template)
from src.schemas import CONTRACTS, write_table
from tests.conftest import SMALL_CONFIG


def _events(n):
    return pd.DataFrame({"event_id": [f"T{i}_2023-01-0{1 + i % 9}" for i in range(n)],
                         "ticker": [f"T{i}" for i in range(n)],
                         "report_date": [pd.Timestamp(f"2023-01-0{1 + i % 9}") for i in range(n)],
                         "status": ["ok"] * (n - 1) + ["excluded"]})


def test_sample_reproducible_and_ok_only():
    ev = _events(40)
    a = sample_events(ev, 10, seed=1)["event_id"].tolist()
    assert a == sample_events(ev, 10, seed=1)["event_id"].tolist()
    assert a != sample_events(ev, 10, seed=2)["event_id"].tolist()
    assert ev["event_id"].iloc[-1] not in a           # excluded не попадает


def test_sample_stable_when_other_events_removed():
    """Выборка по хешу event_id: удаление события вне выборки её не меняет."""
    ev = _events(40)
    a = set(sample_events(ev, 10, seed=1)["event_id"])
    outside = next(e for e in ev["event_id"].iloc[:-1] if e not in a)
    b = set(sample_events(ev[ev["event_id"] != outside], 10, seed=1)["event_id"])
    assert a == b


def test_sample_too_few():
    with pytest.raises(ManualCheckError, match="нужно 50"):
        sample_events(_events(10), 50, seed=1)


def test_sec_8k_url():
    assert sec_8k_url(320193, "0000320193-22-000058") == (
        "https://www.sec.gov/Archives/edgar/data/320193/000032019322000058/0000320193-22-000058-index.htm")


@pytest.mark.parametrize("raw,expected", [
    ("2024-08-28", "2024-08-28"), ("28.08.2024", "2024-08-28"), ("8/28/2024", "2024-08-28"), ("8/28/24", "2024-08-28"),
])
def test_parse_date_formats(raw, expected):
    assert parse_date(raw) == pd.Timestamp(expected)


def test_parse_date_bad():
    with pytest.raises(ManualCheckError, match="ГГГГ-ММ-ДД"):
        parse_date("28 августа")


@pytest.mark.parametrize("raw,expected", [("1.52", 1.52), ("1,52", 1.52), ("$0.68", 0.68), ("(0.12)", -0.12),
                                          ("−2.06", -2.06)])
def test_parse_number(raw, expected):
    assert parse_number(raw) == pytest.approx(expected)


def test_parse_number_empty_and_bad():
    assert pd.isna(parse_number("н/д"))
    with pytest.raises(ManualCheckError):
        parse_number("abc")


@pytest.mark.parametrize("raw,expected", [("pre-market", "pre-market"), ("BMO", "pre-market"),
                                          ("после закрытия", "post-market"), ("AMC", "post-market"),
                                          ("intraday", "intraday"), ("", None)])
def test_parse_time(raw, expected):
    assert parse_time(raw) == expected


def test_parse_time_bad():
    with pytest.raises(ManualCheckError, match="pre-market"):
        parse_time("в обед")


@pytest.fixture
def template(small_cfg, clean_tables):
    t = clean_tables
    ev = build_events(t["earnings"], t["filings_8k"], t["prices"], small_cfg)
    return make_template(ev, t["earnings"], t["filings_8k"], small_cfg)


def test_template_contract_and_links(template):
    assert list(template.columns) == list(CONTRACTS["manual_check"])
    assert len(template) == 5
    assert template["sec_8k_url"].notna().all()       # в синтетике у каждого отчёта есть 8-K
    assert template["sec_8k_accepted"].notna().all()
    assert template["pr_eps_adjusted"].isna().all() and template["comment"].isna().all()


def _fill(path, template, rows):
    """Заполнить шаблон как человек: строки CSV, значения как текст."""
    write_template(template, path)
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    for i, values in rows.items():
        for k, v in values.items():
            df.loc[i, k] = v
    df.to_csv(path, index=False, encoding="utf-8-sig")


def test_roundtrip_and_verdicts(tmp_path, small_cfg, template):
    t = template
    r0, r1, r2, r3 = (t.loc[i] for i in range(4))
    path = tmp_path / "mc.csv"
    _fill(path, t, {
        # 0: всё совпало (дата в формате русского Excel, EPS с запятой)
        0: {"pr_report_date": r0["report_date"].strftime("%d.%m.%Y"), "pr_report_time": r0["report_time"],
            "pr_eps_adjusted": f"{r0['eps_reported']:.2f}".replace(".", ","),
            "pr_consensus": f"{r0['eps_estimated'] + 0.02:.2f}", "comment": "ок"},
        # 1: дата и время не совпали, EPS отличается на 5 центов
        1: {"pr_report_date": (r1["report_date"] + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
            "pr_report_time": "pre-market", "pr_eps_adjusted": f"{r1['eps_reported'] + 0.05:.2f}"},
        # 2: источник взял GAAP, а скорректированный другой → gaap_only
        2: {"pr_eps_adjusted": f"{r2['eps_reported'] + 0.30:.2f}", "pr_eps_gaap": f"{r2['eps_reported']:.2f}"},
        # 3: только GAAP заполнен и совпал → yes
        3: {"pr_eps_gaap": f"{r3['eps_reported']:.2f}"},
    })
    res = check_filled(read_filled(path), small_cfg).set_index("event_id")
    a, b, c, d, e = (res.loc[t.loc[i, "event_id"]] for i in range(5))
    assert (a["date_match"], a["time_match"], a["eps_match"], a["eps_basis"], a["consensus_match"]) == \
        ("yes", "yes", "yes", "adjusted", "yes")
    assert a["problems"] == "" and a["comment"] == "ок"
    assert (b["date_match"], b["time_match"], b["eps_match"]) == ("no", "no", "no")
    assert b["eps_diff"] == pytest.approx(0.05)
    assert b["problems"] == "date,time,eps"
    assert (c["eps_match"], c["eps_basis"], c["problems"]) == ("gaap_only", "gaap", "eps")
    assert (d["eps_match"], d["eps_basis"]) == ("yes", "gaap")
    assert not e["filled"] and e["eps_match"] == "not_filled" and e["problems"] == ""


def test_read_filled_reports_all_errors(tmp_path, template):
    path = tmp_path / "mc.csv"
    _fill(path, template, {0: {"pr_report_date": "вчера"}, 2: {"pr_eps_gaap": "много"}})
    with pytest.raises(ManualCheckError) as e:
        read_filled(path)
    assert "строка 2, pr_report_date" in str(e.value) and "строка 4, pr_eps_gaap" in str(e.value)


@pytest.fixture
def project(tmp_path, clean_tables):
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(SMALL_CONFIG, allow_unicode=True), encoding="utf-8")
    proc = tmp_path / "data" / "processed"
    proc.mkdir(parents=True)
    for name, df in clean_tables.items():
        write_table(df, proc / f"{name}.csv", name)
    return tmp_path


def test_cli_make_report_and_no_overwrite(project, capsys):
    cfg = str(project / "config.yaml")
    assert main(["--config", cfg, "manual-check", "make", "--source", "processed"]) == 0
    path = project / "data" / "manual_check.csv"
    first = path.read_bytes()
    assert first.startswith(b"\xef\xbb\xbf")                    # BOM для Excel
    assert main(["--config", cfg, "manual-check", "make", "--source", "processed"]) == 0   # пустой — можно
    assert path.read_bytes() == first                            # воспроизводимо
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    df.loc[0, "comment"] = "начали"
    df.loc[0, "pr_eps_gaap"] = "1.00"
    df.to_csv(path, index=False, encoding="utf-8-sig")
    assert main(["--config", cfg, "manual-check", "make", "--source", "processed"]) == 1   # не затираем работу
    assert "--force" in capsys.readouterr().err
    assert main(["--config", cfg, "manual-check", "report"]) == 0
    assert "заполнено 1 из 5" in capsys.readouterr().out
    assert (project / "output" / "manual_check_result.csv").exists()


def test_cli_report_without_file(project, capsys):
    assert main(["--config", str(project / "config.yaml"), "manual-check", "report"]) == 1
    assert "manual-check make" in capsys.readouterr().err


def test_xlsx_roundtrip_with_excel_types(tmp_path, small_cfg, template):
    """Книга Excel: листы по участникам; человек вводит дату как дату Excel и EPS как число."""
    from openpyxl import load_workbook

    from src.manual_check import write_template_xlsx

    path = tmp_path / "mc.xlsx"
    write_template_xlsx(template, path, per_person=2)
    wb = load_workbook(path)
    assert wb.sheetnames == ["Инструкция", "Участник 1", "Участник 2", "Участник 3"]
    ws = wb["Участник 1"]
    cols = [c.value for c in ws[1]]
    assert cols == list(CONTRACTS["manual_check"])
    r0 = template.loc[0]
    ws.cell(row=2, column=cols.index("pr_report_date") + 1).value = r0["report_date"].to_pydatetime()
    ws.cell(row=2, column=cols.index("pr_report_time") + 1).value = r0["report_time"]
    ws.cell(row=2, column=cols.index("pr_eps_adjusted") + 1).value = float(r0["eps_reported"])
    ws.cell(row=2, column=cols.index("comment") + 1).value = "сверено"
    wb.save(path)
    back = read_filled(path)
    assert back["event_id"].tolist() == template["event_id"].tolist()
    assert back["sec_8k_url"].tolist() == template["sec_8k_url"].tolist()
    res = check_filled(back, small_cfg).set_index("event_id").loc[r0["event_id"]]
    assert (res["date_match"], res["time_match"], res["eps_match"]) == ("yes", "yes", "yes")


def test_cli_make_xlsx_and_report_from_it(project, capsys):
    cfg = str(project / "config.yaml")
    xlsx = project / "mc.xlsx"
    assert main(["--config", cfg, "manual-check", "make", "--source", "processed", "--xlsx", str(xlsx)]) == 0
    assert xlsx.exists()
    assert main(["--config", cfg, "manual-check", "report", "--file", str(xlsx)]) == 0
    assert "заполнено 0 из 5" in capsys.readouterr().out
