import hashlib

import pandas as pd
import pytest

from volvar.fetch import normalize_download, write_checksums


def test_normalize_flattens_two_level_columns():
    idx = pd.DatetimeIndex(["2024-01-02", "2024-01-03"], name="Date")
    cols = pd.MultiIndex.from_product(
        [["Close", "High", "Low", "Open", "Volume"], ["USO"]], names=["Price", "Ticker"]
    )
    df = pd.DataFrame(1.0, index=idx, columns=cols)
    out = normalize_download(df, "USO")
    assert list(out.columns) == ["open", "high", "low", "close", "volume"]
    assert out.index.name == "date"


def test_normalize_repairs_float_noise_in_high_low():
    df = pd.DataFrame(
        {"Open": [9.0], "High": [11.0 - 1e-14], "Low": [9.0 + 2e-14], "Close": [11.0], "Volume": [1]},
        index=pd.DatetimeIndex(["2024-01-02"]),
    )
    out = normalize_download(df, "SPY")
    assert out.loc["2024-01-02", "high"] == 11.0
    assert out.loc["2024-01-02", "low"] == 9.0


def test_normalize_rejects_empty_download():
    with pytest.raises(ValueError, match="no rows for USO"):
        normalize_download(pd.DataFrame(), "USO")


def test_checksums_match_file_contents(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "results"
    raw.mkdir()
    (raw / "AAA.csv").write_bytes(b"date,close\n2024-01-02,1\n")
    (raw / "BBB.csv").write_bytes(b"date,close\n2024-01-02,2\n")
    (raw / "RETRIEVED.txt").write_text("2026-12-07\n")
    path = write_checksums(raw, out)
    assert path == out / "raw_checksums.csv"
    got = pd.read_csv(path).set_index("file")
    for name in ("AAA.csv", "BBB.csv"):
        assert got.loc[name, "sha256"] == hashlib.sha256((raw / name).read_bytes()).hexdigest()
        assert got.loc[name, "retrieved"] == "2026-12-07"
    assert "RETRIEVED.txt" not in got.index
