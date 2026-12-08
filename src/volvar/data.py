"""Load raw price CSVs and reject impossible rows."""

from pathlib import Path

import pandas as pd

TICKERS: tuple[str, ...] = ("SPY", "TLT", "GLD", "USO")
PRICES = ["open", "high", "low", "close"]


def load_prices(raw: Path, ticker: str) -> pd.DataFrame:
    path = raw / f"{ticker}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `volvar fetch` first")
    df = pd.read_csv(path, parse_dates=["date"], index_col="date")[PRICES].astype(float)
    df = df[~df.index.duplicated()].sort_index()

    checks = [
        ("missing value", df.isna().any(axis=1)),
        ("non-positive price", (df <= 0).any(axis=1)),
        ("high below open or close", df["high"] < df[["open", "close"]].max(axis=1)),
        ("low above open or close", df["low"] > df[["open", "close"]].min(axis=1)),
    ]
    for problem, bad in checks:
        if bad.any():
            first = bad.idxmax().date().isoformat()
            raise ValueError(f"{ticker}: {problem} on {first}")
    return df
