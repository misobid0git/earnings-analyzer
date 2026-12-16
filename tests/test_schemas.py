import pandas as pd
import pytest

from src.schemas import CONTRACTS, ContractError, check_contract, conform, empty, read_table, write_table


@pytest.mark.parametrize("table", list(CONTRACTS))
def test_empty_tables_follow_contract(table):
    df = empty(table)
    check_contract(df, table)
    assert list(df.columns) == list(CONTRACTS[table])


def test_conform_drops_extra_and_orders():
    df = pd.DataFrame({"source": ["yfinance"], "extra": [1], "ticker": ["X"], "date": ["2024-01-02"],
                       "close": ["10.5"], "adj_close": [10.0], "volume": [None]})
    out = conform(df, "prices")
    assert list(out.columns) == list(CONTRACTS["prices"])
    assert out.loc[0, "close"] == 10.5 and pd.isna(out.loc[0, "volume"])


def test_missing_column_raises():
    with pytest.raises(ContractError, match="adj_close"):
        conform(pd.DataFrame({"date": [], "ticker": [], "close": [], "volume": [], "source": []}), "prices")


def test_check_contract_detects_wrong_type():
    df = empty("prices").astype({"close": "object"})
    with pytest.raises(ContractError):
        check_contract(df, "prices")


def test_roundtrip(tmp_path, clean_tables):
    for name, df in clean_tables.items():
        path = tmp_path / f"{name}.csv"
        write_table(df, path, name)
        back = read_table(path, name)
        pd.testing.assert_frame_equal(back, df, check_exact=False, rtol=1e-9)
