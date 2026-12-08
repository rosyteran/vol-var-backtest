# Volatility forecasting and Value at Risk backtest

Do [GARCH](https://en.wikipedia.org/wiki/Autoregressive_conditional_heteroskedasticity) and other volatility models beat EWMA, the industry-standard RiskMetrics forecast, at predicting tomorrow's risk for stocks, bonds, gold and oil? The test was set out before any result existed.

**Status:** M3 of 6: HAR and the forecast comparison. Value at Risk is not built yet, so this README makes no claim about it. Data retrieved 2026-12-07. The sample ends on 2026-12-04 (pinned in code).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/01-realized-volatility-dark.png">
  <img alt="Four stacked line charts of 21-day realized volatility, annualized percent, 2006 to 2026, for SPY, TLT, GLD and USO. Volatility rises in sharp bursts, largest around 2008 and 2020, with further bursts in 2025–2026, then decays." src="charts/01-realized-volatility-light.png">
</picture>

The chart shows 21-day realized volatility, annualized, in percent. Realized variance for each day is the overnight squared log return plus the Garman-Klass estimate from that day's open, high, low and close. The table is [`results/realized_variance.csv`](results/realized_variance.csv). Prices are adjusted for splits and dividends. Data from 2006-04-11 (USO's first day with a prior close) to 2026-12-04.

Explore the data interactively, in [English](https://rosyteran.github.io/vol-var-backtest/) or [Spanish](https://rosyteran.github.io/vol-var-backtest/es/): pick assets, change the averaging window and zoom into any period.

## What this tests

[Value at Risk](https://en.wikipedia.org/wiki/Value_at_risk) (VaR) is the daily loss an asset should exceed only on a set share of days, such as 1 day in 100. A VaR backtest counts how often real losses broke that limit.

The data is four ETFs: SPY (US stocks), TLT (long US Treasuries), GLD (gold) and USO (oil). Most GARCH tutorials fit one model to one stock and plot it. Here, each model is scored against EWMA on forecasts made only with past data. The 12 comparisons (3 models, 4 assets) use Diebold-Mariano tests with a [Holm correction](https://en.wikipedia.org/wiki/Holm%E2%80%93Bonferroni_method). A model is called better only where the corrected test says so. A section on where the models fail comes with the Value at Risk results.

The project does not predict returns, trade, or use intraday or paid data.

## Volatility clusters

Large moves follow large moves. [`results/volatility_clustering.csv`](results/volatility_clustering.csv) shows this as autocorrelation. Daily returns are only weakly autocorrelated from one day to the next (SPY at lag 1: -0.10). Squared returns are far more persistent: at lag 1 they are 0.27 for SPY, 0.38 for TLT, 0.13 for GLD and 0.26 for USO. At lag 21 (about one trading month) they are still positive: 0.15, 0.07, 0.10 and 0.09. This persistence is what volatility models try to exploit. It does not yet say how well any model does it.

## How the forecasts compare

Four models forecast each day's variance one day ahead, from data before that day only. The out-of-sample period runs from 2008-04-08 (after 500 days of history) to 2026-12-04: 4,696 days per asset. *Rolling* is the mean of the last 20 days of squared returns. *EWMA* is the RiskMetrics exponentially weighted average with decay 0.94. *GARCH* is a GARCH(1,1) with Student-t errors and a zero mean, fitted with the [arch](https://arch.readthedocs.io) package. *HAR* (the only model that sees realized variance, the scoring target; the others see returns only, see Limitations) is a [HAR regression](https://en.wikipedia.org/wiki/Heterogeneous_autoregressive_model) fitted by ordinary least squares: tomorrow's realized variance on the last day's value and the 5-day and 22-day means of realized variance, with forecasts floored at 1e-8. GARCH and HAR are refitted every 21 trading days on all data before that day, then updated daily with the last fitted parameters. All four assume a zero mean return. The forecasts are in [`results/forecasts.csv`](results/forecasts.csv).

The primary comparison was fixed before any result existed: rolling, GARCH and HAR, each against EWMA, on mean QLIKE (a loss where lower means forecasts closer to realized variance) over the full out-of-sample period, for each of the four assets. That is 12 Diebold-Mariano tests with a Holm correction. The standard errors are Newey-West (Bartlett kernel, lag 9). The lag follows the rule floor(4(n/100)^(2/9)), fixed before any result. Nothing else in this README gets a p-value.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/03-qlike-vs-ewma-dark.png">
  <img alt="Grouped bar chart, one group per asset (SPY, TLT, GLD, USO), of each model's mean QLIKE relative to EWMA in percent. Rolling is 5.7 to 11.2 percent above EWMA for every asset. HAR is below EWMA for every asset, from 1.5 percent lower for GLD to 12.8 percent lower for SPY. GARCH is 8.8 percent lower for SPY, 2.2 percent lower for USO, 0.7 percent lower for GLD and 1.1 percent higher for TLT." src="charts/03-qlike-vs-ewma-light.png">
</picture>

In the table, the statistic is d = loss(model) minus loss(EWMA), averaged and divided by its Newey-West standard error. A negative statistic means the model has a lower QLIKE than EWMA. The table is [`results/diebold_mariano.csv`](results/diebold_mariano.csv). Mean QLIKE per model is in [`results/forecast_losses.csv`](results/forecast_losses.csv).

| Asset | Model | Statistic | p | Holm p |
|---|---|---|---|---|
| SPY | Rolling | +4.87 | 1.1e-06 | 1.1e-05 |
| SPY | GARCH | -4.41 | 1.0e-05 | 7.3e-05 |
| SPY | HAR | -4.44 | 8.8e-06 | 7.1e-05 |
| TLT | Rolling | +4.69 | 2.8e-06 | 2.5e-05 |
| TLT | GARCH | +1.09 | 2.8e-01 | 6.9e-01 |
| TLT | HAR | -1.78 | 7.4e-02 | 3.0e-01 |
| GLD | Rolling | +6.03 | 1.6e-09 | 1.9e-08 |
| GLD | GARCH | -0.82 | 4.1e-01 | 6.9e-01 |
| GLD | HAR | -1.20 | 2.3e-01 | 6.9e-01 |
| USO | Rolling | +5.77 | 7.7e-09 | 8.5e-08 |
| USO | GARCH | -2.54 | 1.1e-02 | 5.5e-02 |
| USO | HAR | -3.11 | 1.9e-03 | 1.1e-02 |

What the tests show, using the Holm p-values only:

- **Rolling** has a higher QLIKE than EWMA for all four assets (Holm p below 0.0001 each).
- **SPY:** GARCH (Holm p 0.00007) and HAR (Holm p 0.00007) both have a lower QLIKE than EWMA.
- **USO:** HAR has a lower QLIKE than EWMA (Holm p 0.011). For GARCH the Holm p is 0.055, so the test does not distinguish GARCH from EWMA at the 0.05 level. That value sits close to the cutoff, so read it as unresolved rather than as evidence of no difference.
- **TLT and GLD:** the tests do not distinguish GARCH or HAR from EWMA (Holm p between 0.297 and 0.691). HAR's mean QLIKE is lower than EWMA's for both, by 4.4% and 1.5%, but the test does not distinguish them.

Descriptive results, with no p-values. Pooled over all four assets, mean QLIKE is 0.485 for rolling, 0.445 for EWMA, 0.433 for GARCH and 0.417 for HAR. Without USO (`all_ex_uso`) it is 0.495, 0.457, 0.443 and 0.428, the same order. USO alone splits at 2020-04-01, around the reverse split and the negative oil futures prices. Mean QLIKE before the split is 0.392 for rolling, 0.359 for EWMA, 0.357 for GARCH and 0.350 for HAR. After it, 0.567, 0.504, 0.482 and 0.446. The gaps between models are wider after the split, and HAR has the lowest mean in both parts. The by-year rows for 2008 (from April 8), 2020 and 2022 in the same file are also descriptive only.

Robustness: [`results/forecast_losses_sq_returns.csv`](results/forecast_losses_sq_returns.csv) scores the same forecasts against squared daily returns instead of the Garman-Klass target. It uses a shifted QLIKE, y/f + ln f, which ranks models the same way as QLIKE on one target and is defined when a squared return is zero. Ranking by mean shifted QLIKE agrees with the main ranking for SPY, GLD and USO. For TLT it puts GARCH ahead of EWMA, the reverse of the main table, and the tests above do not separate those two. This check has no p-values.

For reference, chart 02 shows the EWMA forecast against realized volatility in 2019 to 2021.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/02-forecast-vs-realized-dark.png">
  <img alt="Four stacked line charts, 2019 to 2021, of daily realized volatility (thin grey line) and the 1-day EWMA forecast (blue line), annualized percent, for SPY, TLT, GLD and USO. Both spike in March 2020; the EWMA forecast rises after the spike and decays more slowly." src="charts/02-forecast-vs-realized-light.png">
</picture>

[`results/garch_params.csv`](results/garch_params.csv) holds the fitted GARCH parameters at each refit. All 224 refits converged for each of the four assets.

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

## Limitations

- The target is a proxy. It uses daily open, high, low and close, not intraday returns, because free intraday data is not available. It is noisier than realized variance from intraday returns.
- Four assets only: one each for stocks, long Treasuries, gold and oil. Nothing here says what happens for other assets.
- USO has a structural break in 2020: a reverse split, a changed futures roll policy and negative oil futures prices. The USO split above is descriptive. Treat USO figures with care.
- Forecasts are 1-day horizon only.
- HAR is fitted on the realized-variance series that is also the scoring target, while rolling, EWMA and GARCH use returns only. The comparison therefore gives HAR an information advantage. As a check, on squared close-to-close returns, a target HAR is not fitted to, HAR still has the lowest mean loss for all four assets (descriptive, [`results/forecast_losses_sq_returns.csv`](results/forecast_losses_sq_returns.csv)).
- Squared returns are one noisy draw per day, so the robustness check is a rough guide.
- GARCH persistence (alpha + beta) reaches 0.9999 or more, at arch's limit of 1, in some refits (83 of 224 for SPY, 27 for TLT, 3 for USO and none for GLD), so the fitted model is close to integrated GARCH. This matters most for multi-day horizons, not for the 1-day forecasts here.
- The clustering table uses the whole sample. It describes the data, not a forecast.

## Next

M4: Value at Risk backtests from each volatility forecast, with coverage tests.

## License

MIT. See [`LICENSE`](LICENSE).
