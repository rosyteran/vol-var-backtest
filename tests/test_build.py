import numpy as np
import pandas as pd
import pytest

from volvar.build import build_all, clustering_table
from volvar.data import TICKERS
from volvar.realized import log_returns


def test_clustering_table_sign():
    returns = pd.Series([1.0, -1.0] * 50)
    table = clustering_table({"X": returns})
    lag1 = table[table["lag"] == 1].iloc[0]
    assert lag1["acf_returns"] == pytest.approx(-1.0, abs=1e-9)
    assert list(table.columns) == ["ticker", "lag", "acf_returns", "acf_squared_returns"]


def write_synthetic(raw, seed, periods=700, start="2020-01-01"):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=periods, name="date")
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, periods)))
    open_ = close * np.exp(rng.normal(0, 0.003, periods))
    high = np.maximum(open_, close) * np.exp(rng.uniform(0.001, 0.005, periods))
    low = np.minimum(open_, close) * np.exp(-rng.uniform(0.001, 0.005, periods))
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": 1}, index=dates)


def test_build_all_writes_every_output(tmp_path):
    raw, results, charts = tmp_path / "raw", tmp_path / "results", tmp_path / "charts"
    raw.mkdir()
    for i, ticker in enumerate(TICKERS):
        write_synthetic(raw, i).to_csv(raw / f"{ticker}.csv")
    (raw / "RETRIEVED.txt").write_text("2026-12-04\n")

    paths = build_all(raw, results, charts)

    assert len(paths) == 19 and all(p.exists() for p in paths)
    cols = {
        "forecasts.csv": ["date", "ticker", "model", "forecast"],
        "forecast_losses.csv": ["ticker", "model", "period", "n", "qlike", "mse"],
        "diebold_mariano.csv": ["ticker", "model", "vs", "dm_stat", "p_value", "p_holm", "family_size"],
    }
    cols["forecast_losses_sq_returns.csv"] = ["ticker", "model", "period", "n", "qlike_shifted", "mse"]
    cols["garch_params.csv"] = ["date", "ticker", "omega", "alpha", "beta", "nu", "converged"]
    cols["var_backtest.csv"] = ["ticker", "model", "dist", "level", "period", "n", "exceedances", "expected", "kupiec_p", "ind_p", "cc_p"]
    cols["traffic_light.csv"] = ["date", "ticker", "model", "dist", "exceedances", "zone"]
    cols["var_nu.csv"] = ["date", "ticker", "model", "nu"]
    for name, expected in cols.items():
        assert list(pd.read_csv(results / name).columns) == expected
    dm = pd.read_csv(results / "diebold_mariano.csv")
    assert len(dm) == 12 and set(dm["family_size"]) == {12} and set(dm["model"]) == {"rolling", "garch", "har"}
    assert set(pd.read_csv(results / "forecasts.csv")["model"]) == {"rolling", "ewma", "garch", "har"}
    assert len(pd.read_csv(results / "garch_params.csv")) == 4 * 10  # ceil(199/21) refits per ticker
    rv = pd.read_csv(results / "realized_variance.csv", index_col="date")
    assert rv.shape == (699, 4)
    var = pd.read_csv(results / "var_backtest.csv")
    assert set(var["model"]) == {"rolling", "ewma", "garch", "har", "hs"} and set(var["level"]) == {0.99, 0.95}
    assert set(var[var["model"] == "hs"]["dist"]) == {"empirical"}
    assert set(var[var["model"] != "hs"]["dist"]) == {"normal", "t"}
    assert set(var[var["ticker"] != "USO"]["period"]) == {"full"}
    full = var[var["period"] == "full"]
    assert (full["n"] == 199).all() and np.allclose(full["expected"], full["n"] * (1 - full["level"]))
    assert len(full) == 4 * 9 * 2  # tickers x (4 models x 2 dists + hs) x levels
    assert (full["exceedances"] <= full["n"]).all()
    nu = pd.read_csv(results / "var_nu.csv")
    assert set(nu["model"]) == {"rolling", "ewma", "garch", "har"} and nu["nu"].gt(2).all()
    assert len(nu) == len(pd.read_csv(results / "garch_params.csv")) * 4  # one nu per refit, per model


def test_build_all_splits_uso_and_writes_traffic_light(tmp_path):
    raw, results = tmp_path / "raw", tmp_path / "results"
    raw.mkdir()
    for i, ticker in enumerate(TICKERS):  # forecasts start in 2019, so the 2020-04-01 split falls inside
        write_synthetic(raw, i, periods=900, start="2017-01-02").to_csv(raw / f"{ticker}.csv")
    (raw / "RETRIEVED.txt").write_text("2026-12-04\n")
    build_all(raw, results, tmp_path / "charts")
    var = pd.read_csv(results / "var_backtest.csv")
    uso = var[(var["ticker"] == "USO") & (var["model"] == "hs") & (var["level"] == 0.99)].set_index("period")
    assert set(uso.index) == {"full", "pre-2020-04", "post-2020-04"}
    assert uso.loc["full", "n"] == uso.loc["pre-2020-04", "n"] + uso.loc["post-2020-04", "n"]
    assert uso.loc["full", "exceedances"] == uso.loc["pre-2020-04", "exceedances"] + uso.loc["post-2020-04", "exceedances"]
    assert set(var[var["ticker"] != "USO"]["period"]) == {"full"}
    tl = pd.read_csv(results / "traffic_light.csv")
    assert set(tl["zone"]) <= {"green", "yellow", "red"} and len(tl.groupby(["ticker", "model", "dist"])) == 4 * 9
    assert (tl.groupby(["ticker", "model", "dist"]).size() == 399 - 249).all()  # 399 forecast days, 250-day window


def test_build_all_rejects_mismatched_ticker_dates(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for i, ticker in enumerate(TICKERS):
        df = write_synthetic(raw, i)
        if ticker == "GLD":
            df = df.drop(df.index[10])
        df.to_csv(raw / f"{ticker}.csv")
    (raw / "RETRIEVED.txt").write_text("2026-12-04\n")
    missing = str(write_synthetic(raw, 0).index[10].date())
    with pytest.raises(ValueError, match=missing):
        build_all(raw, tmp_path / "results", tmp_path / "charts")


def test_build_all_aligns_returns_and_rv(tmp_path):
    raw, results = tmp_path / "raw", tmp_path / "results"
    raw.mkdir()
    for i, ticker in enumerate(TICKERS):
        write_synthetic(raw, i).to_csv(raw / f"{ticker}.csv")
    (raw / "RETRIEVED.txt").write_text("2026-12-04\n")
    build_all(raw, results, tmp_path / "charts")
    rv_dates = pd.read_csv(results / "realized_variance.csv", index_col="date", parse_dates=True).index
    for ticker in TICKERS:
        close = pd.read_csv(raw / f"{ticker}.csv", index_col="date", parse_dates=True)["close"]
        assert log_returns(close).index.equals(rv_dates)
