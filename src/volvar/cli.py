"""Command line: `uv run volvar fetch | build | all`."""

import argparse
from pathlib import Path

from volvar.build import build_all
from volvar.fetch import fetch_all

ROOT = Path.cwd()
RAW, RESULTS, CHARTS = ROOT / "data" / "raw", ROOT / "results", ROOT / "charts"


def main() -> None:
    parser = argparse.ArgumentParser(prog="volvar", description="Volatility-forecast VaR backtest study")
    parser.add_argument("step", choices=["fetch", "build", "all"], help="fetch raw data, build results and charts, or both")
    args = parser.parse_args()

    if args.step in ("fetch", "all"):
        print("Fetching raw data")
        fetch_all(RAW)
    if args.step in ("build", "all"):
        print("Building results and charts")
        for path in build_all(RAW, RESULTS, CHARTS):
            print(f"  {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
