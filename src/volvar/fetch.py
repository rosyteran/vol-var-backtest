"""Download adjusted daily prices from Yahoo and checksum the raw files."""

import hashlib
from datetime import date
from pathlib import Path

import pandas as pd
import yfinance as yf

from volvar.data import TICKERS

START = "2006-04-10"
END = "2026-12-05"  # exclusive: last trading day kept is 2026-12-04
TOL = 1e-9
COLUMNS = ["open", "high", "low", "close", "volume"]


def normalize_download(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if df.empty:
        raise ValueError(f"no rows for {ticker}")
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):  # yfinance may return (field, ticker) columns
        df.columns = df.columns.get_level_values(0)
    df.columns = [str(c).lower() for c in df.columns]
    df.index.name = "date"
    df = df[COLUMNS].copy()
    # Dividend adjustment leaves ~1e-14 float noise, e.g. high a hair under close.
    # Repair only gaps within TOL; larger ones stay so load_prices rejects them. NaN stays NaN.
    top, bot = df[["open", "close"]].max(axis=1), df[["open", "close"]].min(axis=1)
    df["high"] = df["high"].mask((df["high"] < top) & (top - df["high"] <= TOL * top), top)
    df["low"] = df["low"].mask((df["low"] > bot) & (df["low"] - bot <= TOL * bot), bot)
    return df


def fetch_all(raw: Path) -> list[Path]:
    raw.mkdir(parents=True, exist_ok=True)
    paths = []
    for ticker in TICKERS:
        df = yf.download(ticker, start=START, end=END, auto_adjust=True, progress=False, multi_level_index=False)
        path = raw / f"{ticker}.csv"
        normalize_download(df, ticker).to_csv(path)
        paths.append(path)
    (raw / "RETRIEVED.txt").write_text(date.today().isoformat() + "\n")
    return paths


def write_checksums(raw: Path, out: Path) -> Path:
    retrieved = (raw / "RETRIEVED.txt").read_text().strip()
    rows = [
        {"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "retrieved": retrieved}
        for p in sorted(raw.glob("*.csv"))
    ]
    out.mkdir(parents=True, exist_ok=True)
    path = out / "raw_checksums.csv"
    pd.DataFrame(rows, columns=["file", "sha256", "retrieved"]).to_csv(path, index=False)
    return path
