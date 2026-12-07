import hashlib
from datetime import date

import pandas as pd
import pytest

from volvar import fetch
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


def _one_row(**kw):
    row = {"Open": 9.0, "High": 11.0, "Low": 9.0, "Close": 11.0, "Volume": 1} | kw
    return normalize_download(pd.DataFrame(row, index=pd.DatetimeIndex(["2024-01-02"])), "SPY")


def test_normalize_repairs_float_noise_in_high_low():
    out = _one_row(High=11.0 - 1e-14, Low=9.0 + 2e-14)
    assert out["high"].iloc[0] == 11.0
    assert out["low"].iloc[0] == 9.0


def test_normalize_leaves_large_gaps_and_nan():
    assert _one_row(High=10.45)["high"].iloc[0] == 10.45  # 5% below close
    assert pd.isna(_one_row(High=float("nan"))["high"].iloc[0])
    assert pd.isna(_one_row(Low=float("nan"))["low"].iloc[0])


def test_fetch_all_excludes_today_and_writes_files(tmp_path, monkeypatch):
    calls = []

    def fake(ticker, **kw):
        calls.append(kw)
        return pd.DataFrame(
            {c: [1.0] for c in ["Open", "High", "Low", "Close", "Volume"]},
            index=pd.DatetimeIndex(["2024-01-02"]),
        )

    monkeypatch.setattr(fetch.yf, "download", fake)
    paths = fetch.fetch_all(tmp_path / "raw")
    assert {k["end"] for k in calls} == {date.today().isoformat()}
    assert sorted(p.name for p in paths) == ["GLD.csv", "SPY.csv", "TLT.csv", "USO.csv"]
    assert (tmp_path / "raw" / "RETRIEVED.txt").exists()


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
