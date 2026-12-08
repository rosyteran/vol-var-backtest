# Volatility forecasting and Value at Risk backtest

Do [GARCH](https://en.wikipedia.org/wiki/Autoregressive_conditional_heteroskedasticity) and other volatility models beat EWMA, the industry-standard RiskMetrics forecast, at predicting tomorrow's risk for stocks, bonds, gold and oil? The test was set out before any result existed.

**Status:** M2 of 6: GARCH(1,1) forecasts. HAR and Value at Risk are not built yet, so this README makes no claim about them. Data retrieved 2026-12-07. The sample ends on 2026-12-04 (pinned in code).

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

## Forecasts so far

Three models forecast each day's variance one day ahead, from data before that day only. The first forecast is for 2008-04-08, after 500 days of history. *Rolling* is the mean of the last 20 days of squared returns. *EWMA* is the RiskMetrics exponentially weighted average with decay 0.94. *GARCH* is a GARCH(1,1) with Student-t errors and a zero mean, fitted with the [arch](https://arch.readthedocs.io) package. Its parameters are refitted every 21 trading days on all data before that day, and the forecast is updated daily with the last fitted parameters. All three assume a zero mean return. The forecasts are in [`results/forecasts.csv`](results/forecasts.csv).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/02-forecast-vs-realized-dark.png">
  <img alt="Four stacked line charts, 2019 to 2021, of daily realized volatility (thin grey line) and the 1-day EWMA forecast (blue line), annualized percent, for SPY, TLT, GLD and USO. Both spike in March 2020; the EWMA forecast rises after the spike and decays more slowly." src="charts/02-forecast-vs-realized-light.png">
</picture>

Forecasts are scored with QLIKE, a loss where a lower mean means forecasts closer to realized variance. Mean QLIKE over all out-of-sample days, from [`results/forecast_losses.csv`](results/forecast_losses.csv):

| Asset | Rolling | EWMA | GARCH |
|---|---|---|---|
| SPY | 0.537 | 0.483 | 0.441 |
| TLT | 0.402 | 0.380 | 0.384 |
| GLD | 0.546 | 0.507 | 0.504 |
| USO | 0.455 | 0.411 | 0.402 |

EWMA has a lower mean QLIKE than rolling for all four assets. GARCH has the lowest mean QLIKE for SPY, GLD and USO, and EWMA has the lowest for TLT. These are interim results. [`results/diebold_mariano.csv`](results/diebold_mariano.csv) holds rolling and GARCH, each against EWMA: a family of 8 Diebold-Mariano tests with Holm correction. They use QLIKE over the full out-of-sample period, with Newey-West (Bartlett, lag 9) standard errors. A positive statistic means the model has a higher loss than EWMA. All four Holm-corrected p-values for rolling are below 0.0001. For GARCH they are 0.00004 for SPY, 0.55 for TLT, 0.55 for GLD and 0.033 for USO. The primary family is 12 tests (rolling, GARCH and HAR, each against EWMA), which arrives in M3. Adding HAR's tests can only keep or raise these Holm-adjusted p-values. Nothing is concluded until then.

[`results/garch_params.csv`](results/garch_params.csv) holds the fitted parameters at each refit. All 224 refits converged for each of the four assets.

## Run it

Needs Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/rosyteran/vol-var-backtest && cd vol-var-backtest
uv run volvar all   # download the prices, build the tables, draw the charts
uv run pytest       # run the tests (offline, synthetic data only)
```

`uv run volvar build` rebuilds the tables and charts from `data/raw/` without network access. Run all commands from the project folder.

## Data

Prices come from Yahoo Finance through [yfinance](https://github.com/ranaroussi/yfinance), retrieved 2026-12-07. I do not include the raw prices, because Yahoo's terms restrict redistribution. `data/raw/` is git-ignored. [`results/raw_checksums.csv`](results/raw_checksums.csv) holds a SHA-256 hash of each raw file, so you can check whether your download matches mine. `volvar build` and `volvar all` rewrite that file from your own raw files, so compare with `git diff results/raw_checksums.csv`. A fresh fetch may still differ, because Yahoo revises adjusted prices.

## Limitations so far

- The target is a proxy. It uses daily open, high, low and close, not intraday returns, because free intraday data is not available. It is noisier than realized variance from intraday returns.
- Four assets only: one each for stocks, long Treasuries, gold and oil. Nothing here says what happens for other assets.
- USO has a structural break in 2020: a reverse split, a changed futures roll policy and negative oil futures prices. Later milestones handle it. Until then, treat USO figures with care.
- Forecasts are 1-day horizon only.
- GARCH persistence (alpha + beta) reaches 0.9999 or more, at arch's limit of 1, in some refits (83 of 224 for SPY, 27 for TLT, 3 for USO and none for GLD), so the fitted model is close to integrated GARCH. This matters most for multi-day horizons, not for the 1-day forecasts here.
- The clustering table uses the whole sample. It describes the data, not a forecast.

## Next

M3 adds HAR and the full 12-test comparison. Later milestones add Value at Risk and coverage tests.

## License

MIT. See [`LICENSE`](LICENSE).
