# Volatility forecasting and Value at Risk backtest

Do [GARCH](https://en.wikipedia.org/wiki/Autoregressive_conditional_heteroskedasticity) and other volatility models beat EWMA, the industry-standard RiskMetrics forecast, at predicting tomorrow's risk for stocks, bonds, gold and oil? The test was set out before any result existed.

**Status:** M4 of 6: Value at Risk backtests. Data retrieved 2026-12-07. The sample ends on 2026-12-04 (pinned in code).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/01-realized-volatility-dark.png">
  <img alt="Four stacked line charts of 21-day realized volatility, annualized percent, 2006 to 2026, for SPY, TLT, GLD and USO. Volatility rises in sharp bursts, largest around 2008 and 2020, with further bursts in 2025–2026, then decays." src="charts/01-realized-volatility-light.png">
</picture>

The chart shows 21-day realized volatility, annualized, in percent. Realized variance for each day is the overnight squared log return plus the Garman-Klass estimate from that day's open, high, low and close. The table is [`results/realized_variance.csv`](results/realized_variance.csv). Prices are adjusted for splits and dividends. Data from 2006-04-11 (USO's first day with a prior close) to 2026-12-04.

Explore the data interactively, in [English](https://rosyteran.github.io/vol-var-backtest/) or [Spanish](https://rosyteran.github.io/vol-var-backtest/es/): pick assets, change the averaging window and zoom into any period.

## What this tests

[Value at Risk](https://en.wikipedia.org/wiki/Value_at_risk) (VaR) is the daily loss an asset should exceed only on a set share of days, such as 1 day in 100. A VaR backtest counts how often real losses broke that limit.

The data is four ETFs: SPY (US stocks), TLT (long US Treasuries), GLD (gold) and USO (oil). Most GARCH tutorials fit one model to one stock and plot it. Here, each model is scored against EWMA on forecasts made only with past data. The 12 comparisons (3 models, 4 assets) use Diebold-Mariano tests with a [Holm correction](https://en.wikipedia.org/wiki/Holm%E2%80%93Bonferroni_method). A model is called better only where the corrected test says so. The Value at Risk results come with their own section on where the models fail.

The project does not predict returns, trade, or use intraday or paid data.

## Volatility clusters

Large moves follow large moves. [`results/volatility_clustering.csv`](results/volatility_clustering.csv) shows this as autocorrelation. Daily returns are only weakly autocorrelated from one day to the next (SPY at lag 1: -0.10). Squared returns are far more persistent: at lag 1 they are 0.27 for SPY, 0.38 for TLT, 0.13 for GLD and 0.26 for USO. At lag 21 (about one trading month) they are still positive: 0.15, 0.07, 0.10 and 0.09. This persistence is what volatility models try to exploit. It does not yet say how well any model does it.

## How the forecasts compare

Four models forecast each day's variance one day ahead, from data before that day only. The out-of-sample period runs from 2008-04-08 (after 500 days of history) to 2026-12-04: 4,696 days per asset. *Rolling* is the mean of the last 20 days of squared returns. *EWMA* is the RiskMetrics exponentially weighted average with decay 0.94. *GARCH* is a GARCH(1,1) with Student-t errors and a zero mean, fitted with the [arch](https://arch.readthedocs.io) package. *HAR* (the only model that sees realized variance, the scoring target; the others see returns only, see Limitations) is a [HAR regression](https://en.wikipedia.org/wiki/Heterogeneous_autoregressive_model) fitted by ordinary least squares: tomorrow's realized variance on the last day's value and the 5-day and 22-day means of realized variance, with forecasts floored at 1e-8. GARCH and HAR are refitted every 21 trading days on all data before that day, then updated daily with the last fitted parameters. All four assume a zero mean return. The forecasts are in [`results/forecasts.csv`](results/forecasts.csv).

The primary comparison was fixed before any result existed: rolling, GARCH and HAR, each against EWMA, on mean QLIKE (a loss where lower means forecasts closer to realized variance) over the full out-of-sample period, for each of the four assets. That is 12 Diebold-Mariano tests with a Holm correction. The standard errors are Newey-West (Bartlett kernel, lag 9). The lag follows the rule floor(4(n/100)^(2/9)), fixed before any result. Nothing else in this README gets a Diebold-Mariano p-value. The Value at Risk backtests below report their own test p-values.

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

## Value at Risk backtests

Each volatility forecast becomes a 1-day Value at Risk (VaR) for the same day, made from data before it. Two tail shapes are used. *Normal* uses the normal quantile times the forecast volatility. *t* uses a Student-t quantile scaled to the same variance, with the degrees of freedom fitted by maximum likelihood on past standardized returns at each refit (GARCH uses its own fitted value). A third method, *historical simulation* (Historical sim.), ignores the models: its VaR is the empirical quantile of the previous 250 returns. VaR assumes a zero mean daily return. A hit is a day when the return is below minus the VaR. Levels are 99% (a hit expected on 1% of days) and 95% (5%). The out-of-sample days are the same 4,696 per asset. Results are in [`results/var_backtest.csv`](results/var_backtest.csv), and the rolling hit counts in [`results/traffic_light.csv`](results/traffic_light.csv).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/04-var-exceedances-dark.png">
  <img alt="Four stacked line charts, 2009 to 2026, of the number of 99% VaR exceedances in the last 250 days for EWMA with t tails, GARCH with t tails and historical simulation, for SPY, TLT, GLD and USO, with dashed lines at 5 (yellow zone) and 10 (red zone). GARCH never exceeds 8. EWMA reaches 10 or more for SPY (2020 to 2021) and USO (2013). Historical simulation does for SPY (2009, 2022 to 2023 and 2025), TLT (2020) and USO (2009 and 2014 to 2015)." src="charts/04-var-exceedances-light.png">
</picture>

The chart counts 99% VaR hits in the last 250 days. About 2.5 are expected. The Basel traffic light calls 0 to 4 green, 5 to 9 yellow and 10 or more red. The table gives each t-tail model and historical simulation at 99%, over the full out-of-sample period. CC is the conditional-coverage test, which combines Kupiec's test of the hit frequency with Christoffersen's test that hits do not cluster.

| Asset | Model | Exceedances | Rate | Kupiec p | CC p |
|---|---|---|---|---|---|
| SPY | Rolling | 109 of 4,696 | 2.32% | <0.001 | <0.001 |
| SPY | EWMA | 89 of 4,696 | 1.90% | <0.001 | <0.001 |
| SPY | GARCH | 67 of 4,696 | 1.43% | 0.006 | 0.001 |
| SPY | HAR | 51 of 4,696 | 1.09% | 0.559 | 0.263 |
| SPY | Historical sim. | 77 of 4,696 | 1.64% | <0.001 | <0.001 |
| TLT | Rolling | 71 of 4,696 | 1.51% | 0.001 | 0.005 |
| TLT | EWMA | 59 of 4,696 | 1.26% | 0.089 | 0.112 |
| TLT | GARCH | 44 of 4,696 | 0.94% | 0.661 | 0.599 |
| TLT | HAR | 60 of 4,696 | 1.28% | 0.067 | 0.086 |
| TLT | Historical sim. | 66 of 4,696 | 1.41% | 0.008 | 0.002 |
| GLD | Rolling | 76 of 4,696 | 1.62% | <0.001 | <0.001 |
| GLD | EWMA | 69 of 4,696 | 1.47% | 0.003 | 0.010 |
| GLD | GARCH | 45 of 4,696 | 0.96% | 0.772 | 0.725 |
| GLD | HAR | 53 of 4,696 | 1.13% | 0.385 | 0.612 |
| GLD | Historical sim. | 67 of 4,696 | 1.43% | 0.006 | <0.001 |
| USO | Rolling | 92 of 4,696 | 1.96% | <0.001 | <0.001 |
| USO | EWMA | 77 of 4,696 | 1.64% | <0.001 | <0.001 |
| USO | GARCH | 71 of 4,696 | 1.51% | 0.001 | 0.003 |
| USO | HAR | 64 of 4,696 | 1.36% | 0.018 | 0.060 |
| USO | Historical sim. | 74 of 4,696 | 1.58% | <0.001 | <0.001 |

The Kupiec, Christoffersen and CC p-values are per-test diagnostics, not corrected for multiple testing, and this table alone holds 20 Kupiec and 20 CC tests. They are likelihood-ratio tests on the hit series, so they need no HAC standard error. "Rejected at 5%" below means p under 0.05. "Not rejected" means the test did not detect a departure from the nominal rate at 5%, which with about 47 expected hits is weak evidence either way. The Christoffersen and CC p-values use the chi-square approximation, which is rough when there are few consecutive hits.

Against the nominal 1%, hit rates for these 20 rows run from 0.94% to 2.32%. Kupiec rejects 14 of the 20 at 5%, and CC rejects 13. With normal tails the rates are higher still, 1.28% to 2.77% across 16 rows, and Kupiec rejects 15 of the 16. At 95% (nominal 5%), the same 20 rows run from 5.09% to 7.05%, Kupiec rejects 12 and CC rejects 11.

## Where the models fail

The results above are mostly failures to hit the stated rate, so this section is not an appendix.

**Too many hits.** For 18 of the 20 rows in the table, the hit rate is above 1%: losses broke the VaR more often than the model said. The two exceptions are GARCH (t) for TLT (0.94%) and GLD (0.96%). Rolling (t) is highest for every asset, from 1.51% to 2.32%.

**Which tests reject.** Kupiec does not reject at 5% for six rows: HAR (t) for SPY and GLD, EWMA (t), GARCH (t) and HAR (t) for TLT, and GARCH (t) for GLD. CC does not reject those six, and also does not reject HAR (t) for USO (CC p 0.060, Kupiec p 0.018). Every other row is rejected by both tests, including historical simulation for all four assets. For SPY, only HAR (t) is not rejected by either test. For USO, Kupiec rejects all five rows. HAR is the only model that sees realized variance (see Limitations). With 40 tests uncorrected for multiple testing, a few rejections or non-rejections will be chance.

**Worst stretches of the traffic light.** A stretch is red when the 250-day count is 10 or more. Of the t-tail models and historical simulation at 99%, GARCH (t) and HAR (t) are never red for any asset. Every red stretch is listed here, with dates from `results/traffic_light.csv` and the days counted in that file:

| Asset | Model | Red from | Red to | Days | Highest count |
|---|---|---|---|---|---|
| SPY | Rolling (t) | 2019-10-02 | 2019-10-08 | 5 | 10 |
| SPY | Rolling (t) | 2020-02-25 | 2021-02-23 | 252 | 14 |
| SPY | EWMA (t) | 2020-02-27 | 2020-08-10 | 115 | 13 |
| SPY | EWMA (t) | 2020-09-03 | 2021-02-18 | 115 | 11 |
| SPY | Historical sim. | 2009-04-02 | 2009-09-03 | 108 | 12 |
| SPY | Historical sim. | 2022-06-13 | 2023-02-01 | 161 | 11 |
| SPY | Historical sim. | 2025-04-10 | 2025-04-29 | 13 | 10 |
| TLT | Historical sim. | 2020-03-10 | 2020-08-31 | 122 | 14 |
| GLD | Rolling (t) | 2013-12-02 | 2014-02-12 | 50 | 10 |
| USO | Rolling (t) | 2013-04-12 | 2013-05-03 | 16 | 11 |
| USO | Rolling (t) | 2013-06-20 | 2013-09-16 | 61 | 10 |
| USO | EWMA (t) | 2013-04-15 | 2013-05-02 | 14 | 10 |
| USO | Historical sim. | 2009-04-02 | 2009-09-24 | 122 | 14 |
| USO | Historical sim. | 2014-12-15 | 2015-12-03 | 245 | 15 |

EWMA (t) is red for SPY and USO only, Rolling (t) for SPY, GLD and USO, and historical simulation for SPY, TLT and USO. The longest are USO historical simulation (245 days, from 2014-12-15) and SPY Rolling (t) (252 days, from 2020-02-25). The two 2009 stretches (SPY and USO historical simulation) are already red on 2009-04-02, the first date with a full 250-day window. The hits behind them fall in the 2008 crisis, so the true start is earlier than the table shows: the count since the sample began had reached 10 by 2008-11-19 for SPY and 2008-12-04 for USO. GLD is red only for Rolling (t).

**USO before and after April 2020.** USO has a structural break (see Limitations), so its 99% rows are split at 2020-04-01: 3,017 days before and 1,679 from that date, with 30.17 and 16.79 hits expected.

| Model | Period | Hits | Rate | Kupiec p | CC p |
|---|---|---|---|---|---|
| Rolling (t) | Before 2020-04-01 | 62 of 3,017 | 2.06% | <0.001 | <0.001 |
| Rolling (t) | From 2020-04-01 | 30 of 1,679 | 1.79% | 0.004 | 0.004 |
| EWMA (t) | Before 2020-04-01 | 54 of 3,017 | 1.79% | <0.001 | <0.001 |
| EWMA (t) | From 2020-04-01 | 23 of 1,679 | 1.37% | 0.149 | 0.042 |
| GARCH (t) | Before 2020-04-01 | 47 of 3,017 | 1.56% | 0.004 | 0.017 |
| GARCH (t) | From 2020-04-01 | 24 of 1,679 | 1.43% | 0.097 | 0.163 |
| HAR (t) | Before 2020-04-01 | 48 of 3,017 | 1.59% | 0.003 | 0.011 |
| HAR (t) | From 2020-04-01 | 16 of 1,679 | 0.95% | 0.845 | 0.841 |
| Historical sim. | Before 2020-04-01 | 56 of 3,017 | 1.86% | <0.001 | <0.001 |
| Historical sim. | From 2020-04-01 | 18 of 1,679 | 1.07% | 0.769 | 0.399 |

Before the split, Kupiec rejects all five rows at 5%, and CC rejects all five. From the split on, Kupiec rejects only Rolling (t), and CC rejects Rolling (t) and EWMA (t). Fewer rejections are not evidence that the models improved: the later period has about 17 expected hits, so the tests have little power. These 10 rows add 10 Kupiec and 10 CC tests, again uncorrected.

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
- VaR assumes zero mean daily return, like the forecasts. The HAR information advantage above carries over to HAR's VaR.
- The t quantile uses a fitted ν ([`results/var_nu.csv`](results/var_nu.csv)). Where ν reaches the top of its search range (200 for the rolling, EWMA and HAR fits; arch allows up to 500 for GARCH), the t VaR is effectively the normal VaR. USO GARCH ν is above 100 in 33 of 224 refits (2008-04-08 to 2011-02-04), and USO EWMA ν is at the 200 limit at its first three refits (2008-04-08 to 2008-06-06). The first 12 EWMA refits (through 2009-03-09) have fewer than 250 standardized values, so there ν is fitted on returns scaled by their own root mean square.
- The clustering table uses the whole sample. It describes the data, not a forecast.

## Next

M5: the README story, a review of the limitations and the final README audit.

## License

MIT. See [`LICENSE`](LICENSE).
