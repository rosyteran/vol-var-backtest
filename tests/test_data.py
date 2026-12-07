from pathlib import Path

import pytest

from volvar.data import load_prices

HEADER = "date,open,high,low,close,volume\n"


def write(tmp_path: Path, ticker: str, rows: list[str]) -> Path:
    (tmp_path / f"{ticker}.csv").write_text(HEADER + "\n".join(rows) + "\n")
    return tmp_path


def test_loads_sorted_unique_dates(tmp_path):
    raw = write(
        tmp_path,
        "SPY",
        [
            "2020-03-17,10,11,9,10.5,100",
            "2020-03-16,10,11,9,10.5,100",
            "2020-03-16,10,11,9,10.5,100",
        ],
    )
    df = load_prices(raw, "SPY")
    assert df.index.name == "date"
    assert df.index.is_monotonic_increasing and df.index.is_unique
    assert list(df.columns) == ["open", "high", "low", "close"]
    assert len(df) == 2


def test_rejects_high_below_close(tmp_path):
    raw = write(tmp_path, "SPY", ["2020-03-13,10,11,9,10.5,1", "2020-03-16,10,10,9,10.5,1"])
    with pytest.raises(ValueError, match="SPY.*2020-03-16"):
        load_prices(raw, "SPY")


def test_rejects_nonpositive_price(tmp_path):
    raw = write(tmp_path, "TLT", ["2020-03-16,10,11,0,10.5,1"])
    with pytest.raises(ValueError, match="TLT.*2020-03-16"):
        load_prices(raw, "TLT")


def test_rejects_missing_value(tmp_path):
    raw = write(tmp_path, "GLD", ["2020-03-16,10,,9,10.5,1"])
    with pytest.raises(ValueError, match="GLD.*2020-03-16"):
        load_prices(raw, "GLD")


def test_missing_file_says_run_fetch(tmp_path):
    with pytest.raises(FileNotFoundError, match="run `volvar fetch` first"):
        load_prices(tmp_path, "USO")
