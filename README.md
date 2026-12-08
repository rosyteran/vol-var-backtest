# Volatility forecasting and Value at Risk backtest

Do [GARCH](https://en.wikipedia.org/wiki/Autoregressive_conditional_heteroskedasticity) and other volatility models beat EWMA, the industry-standard RiskMetrics forecast, at predicting tomorrow's risk for stocks, bonds, gold and oil? The test is set out below, before any result exists.

**Status:** M0 of 6: data and realized volatility. No models are fitted yet, so this README makes no claim about forecasts or Value at Risk. Data retrieved 2026-12-07. The sample ends on 2026-12-04 (pinned in code).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/01-realized-volatility-dark.png">
  <img alt="Four stacked line charts of 21-day realized volatility, annualized percent, 2006 to 2026, for SPY, TLT, GLD and USO. Volatility rises in sharp bursts, largest around 2008 and 2020, with further bursts in 2025–2026, then decays." src="charts/01-realized-volatility-light.png">
</picture>

The chart shows 21-day realized volatility, annualized, in percent. Realized variance for each day is the overnight squared log return plus the Garman-Klass estimate from that day's open, high, low and close. The table is [`results/realized_variance.csv`](results/realized_variance.csv). Prices are adjusted for splits and dividends. Data from 2006-04-11 (USO's first day with a prior close) to 2026-12-04.

Explore the data interactively, in [English](https://rosyteran.github.io/vol-var-backtest/) or [Spanish](https://rosyteran.github.io/vol-var-backtest/es/): pick assets, change the averaging window and zoom into any period.

## What this tests

[Value at Risk](https://en.wikipedia.org/wiki/Value_at_risk) (VaR) is the daily loss an asset should exceed only on a set share of days, such as 1 day in 100. A VaR backtest counts how often real losses broke that limit.

The data is four ETFs: SPY (US stocks), TLT (long US Treasuries), GLD (gold) and USO (oil). Most GARCH tutorials fit one model to one stock and plot it. Here, each model will be scored against EWMA on forecasts made only with past data. The 12 comparisons (3 models, 4 assets) will use Diebold-Mariano tests with a [Holm correction](https://en.wikipedia.org/wiki/Holm%E2%80%93Bonferroni_method). A model will be called better only where the corrected test says so, and where the models fail will get its own section.

The project does not predict returns, trade, or use intraday or paid data.

## Volatility clusters

Large moves follow large moves. [`results/volatility_clustering.csv`](results/volatility_clustering.csv) shows this as autocorrelation. Daily returns are only weakly autocorrelated from one day to the next (SPY at lag 1: -0.10). Squared returns are far more persistent: at lag 1 they are 0.27 for SPY, 0.38 for TLT, 0.13 for GLD and 0.26 for USO. At lag 21 (about one trading month) they are still positive: 0.15, 0.07, 0.10 and 0.09. This persistence is what volatility models try to exploit. It does not yet say how well any model does it.

## Run it

Needs Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/rosyteran/vol-var-backtest && cd vol-var-backtest
uv run volvar all   # download the prices, build the tables, draw the chart
uv run pytest       # run the tests (offline, synthetic data only)
```

`uv run volvar build` rebuilds the tables and chart from `data/raw/` without network access. Run all commands from the project folder.

## Data

Prices come from Yahoo Finance through [yfinance](https://github.com/ranaroussi/yfinance), retrieved 2026-12-07. I do not include the raw prices, because Yahoo's terms restrict redistribution. `data/raw/` is git-ignored. [`results/raw_checksums.csv`](results/raw_checksums.csv) holds a SHA-256 hash of each raw file, so you can check whether your download matches mine. `volvar build` and `volvar all` rewrite that file from your own raw files, so compare with `git diff results/raw_checksums.csv`. A fresh fetch may still differ, because Yahoo revises adjusted prices.

## Limitations so far

- The target is a proxy. It uses daily open, high, low and close, not intraday returns, because free intraday data is not available. It is noisier than realized variance from intraday returns.
- Four assets only: one each for stocks, long Treasuries, gold and oil. Nothing here says what happens for other assets.
- USO has a structural break in 2020: a reverse split, a changed futures roll policy and negative oil futures prices. Later milestones handle it. Until then, treat USO figures with care.
- The clustering table uses the whole sample. It describes the data, not a forecast.

## Next

M1 adds rolling and EWMA baselines with a walk-forward test. Later milestones add GARCH, HAR, Value at Risk and coverage tests.

## License

MIT. See [`LICENSE`](LICENSE).
