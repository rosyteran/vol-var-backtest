# Design: multi-asset volatility forecasting and VaR backtest

Rosy's first quant-finance GitHub project. Rosy writes the code. Claude explains each concept, reviews each milestone and answers questions. Claude writes code only when Rosy asks.

## Context

Rosy wants quantitative roles at big financial firms. Her GitHub has one strong repo, `venezuela-in-data` (macro data pipeline). It has nothing on markets or risk. This project fills that gap.

**What a reader should conclude after two minutes on the repo** (Rosy's goal: all three, balanced):
1. She tests models honestly: out-of-sample, with formal tests, without fooling herself.
2. She writes clean, tested, reproducible Python.
3. She understands volatility and risk the way a risk desk does.

**Anti-goal (Rosy's):** overclaiming. The project fails if the README says something the numbers do not support, even when the code works.

**Constraints (Rosy's):**
- About 5 hours a week, no deadline.
- GARCH and VaR are new to her, so every milestone starts with a short learning step.
- Results are shown in two ways: a README with charts first, then a marimo notebook on GitHub Pages as a stretch goal.

## The question the project answers

> How well do standard volatility models forecast tomorrow's risk for stocks, bonds, gold and oil, and when does each one fail?

## Scope

### Assets (Rosy chose multi-asset)
SPY (US stocks), TLT (long US Treasuries), GLD (gold), USO (oil). Daily OHLC from yfinance, adjusted for splits and dividends.
- Common history starts April 2006, when USO began trading. *(fact)*
- USO had a structural break in 2020: a reverse split, a changed roll policy and negative oil futures. Show this as a finding. Do not hide it. *(my call)*

### Volatility target *(my call, changed after review)*
Daily realized variance = the overnight squared log return, ln(Open_t / Close_{t−1})², plus the Garman-Klass estimator on that day's OHLC.
- **Why:** Garman-Klass alone misses the overnight move, which is large for gold and oil. It would be biased low against close-to-close returns, and those are what GARCH, EWMA and VaR use.
- **Robustness check:** repeat the forecast ranking with squared close-to-close returns as the target. It is noisy but unbiased, and QLIKE is robust to noise in an unbiased target (Patton 2011).
- State the remaining limitation in the README: intraday data is not free.

### Models, simplest first *(my call)*
1. **Rolling 20-day historical volatility.** The naive baseline.
2. **EWMA / RiskMetrics, λ = 0.94.** The industry standard. Every model must beat this one to matter.
3. **GARCH(1,1) with Student-t errors.** From the `arch` package.
4. **HAR** on the Garman-Klass variance (daily, weekly and monthly components).
- Stretch: LightGBM on the same features as HAR.

### Forecast protocol *(my call)*
- 1-day-ahead forecasts only.
- Walk-forward with an expanding window. The first forecast comes after 500 trading days, so out-of-sample begins about April 2008 and includes the 2008 crisis.
- Refit parameters every 21 trading days. Update forecasts daily with the last fitted parameters.
- A forecast for day t uses only data up to t−1. A test proves this.

### Forecast evaluation
- QLIKE loss (primary; robust to a noisy target) and MSE on variance.
- **Primary comparison, fixed up front** *(my call)*: each model against EWMA on QLIKE over the full out-of-sample period, per asset. That is 3 models × 4 assets = 12 Diebold-Mariano tests with a Holm correction. Claim "better" only where it survives the correction.
- Results by period (2008, 2020, 2022) are descriptive only, with no significance claims. Stretch: Hansen's Model Confidence Set.
- USO results are split into before and after April 2020, shown as separate rows. Cross-asset conclusions are stated with and without USO. *(my call)*

### VaR backtest
- 1-day VaR at 99% and 95% from each volatility forecast, with normal and Student-t quantiles.
- Student-t degrees of freedom *(my call)*:
  - GARCH estimates its own.
  - For rolling, EWMA and HAR, fit ν by maximum likelihood at each refit on that model's past standardized returns (return ÷ forecast σ), using only data up to the refit date.
  - Scale the t quantile to unit variance by √((ν−2)/ν).
- Add 250-day historical simulation as the non-parametric baseline that banks use.
- Tests: exceedance count, Kupiec proportion of failures, Christoffersen independence and conditional coverage.
- Basel traffic light on rolling 250-day windows at 99%: green 0–4 exceedances, yellow 5–9, red 10 or more.
- Stretch: Expected Shortfall at 97.5% (the current Basel market-risk measure).

### Non-goals
No trading strategy, no return prediction, no intraday or paid data, no options, no portfolio VaR across assets (each asset is tested on its own).

## Honesty rules (from the anti-goal)
- Every number in the README comes from a CSV that the CLI writes. Each figure carries the data retrieval date.
- The README has a "Where the models fail" section, at least as prominent as the results.
- Words like "better" or "outperforms" appear only with a Diebold-Mariano p-value next to them.
- A "Limitations" section covers the Garman-Klass proxy, 1-day horizon, four assets and the USO break.

## How it gets made *(my calls; Rosy can change any)*
- **Location:** `ai-finance-projects/vol-var-backtest/`, its own git repo. This follows the workspace "Output Locations" rule.
- **Stack:** Python 3.12+, `uv` project, `src/` layout, CLI entry point, pytest. Same pattern as `venezuela-in-data` (`pyproject.toml`, `cli.py`, `fetch.py`, `charts.py`, `style.py`).
- **Dependencies:** pandas, numpy, matplotlib, yfinance, arch, scipy, statsmodels (HAR regression). Add lightgbm only at the stretch goal.
- **Raw data (Rosy's decision, 2026-12-07):**
  - Source is yfinance.
  - `data/raw/` goes in `.gitignore`, because Yahoo's terms restrict redistribution. No free source checked (Tiingo, Stooq, open datasets) allows it either.
  - Commit `results/*.csv` and `charts/` only.
  - The README gives the retrieval date and says a fresh `fetch` may differ slightly, because Yahoo revises adjusted prices.
  - `fetch` writes a checksum of each raw file to `results/`, so a reader can tell whether their download matches.
- **Commands:** `fetch` (download raw CSVs to `data/raw/` and record the retrieval date), `build` (forecasts, tests, CSVs in `results/`, charts in `charts/`, no network), `all` (both).
- **Charts:** reuse the house style from `venezuela-in-data/src/vzdata/style.py` (`themed`, `new_figure`, `end_label`, light and dark PNG pairs). Copy it into the new repo. Do not import across repos.
- **Tests:** offline only, using small synthetic fixture CSVs, not Yahoo data. Hand-checked cases for Garman-Klass, QLIKE, the Kupiec likelihood ratio and the traffic-light counts. Add a no-look-ahead test: changing data after day t must not change the forecast for day t.
- **Git:** a branch and a pull request for each milestone, so the history reads well. Commit identity: Rosany Straub with her GitHub noreply address. Use Rosany Straub in `pyproject.toml` authors, not "Rosany Teran".

## Milestones (each leaves the repo presentable; about 5 h/week)

| # | Learn first | Build | Ships | ~Weeks |
|---|---|---|---|---|
| M0 | Returns, volatility clustering, why volatility is forecastable | Repo, `uv` setup, `fetch`, raw CSVs, realized-variance target (overnight + Garman-Klass), README stating the question and scope | Data and a chart of each asset's realized volatility | 1–2 |
| M1 | EWMA, loss functions, why QLIKE | Rolling and EWMA models, walk-forward loop, QLIKE and MSE, no-look-ahead test | Baseline forecast comparison | 2 |
| M2 | GARCH intuition, maximum likelihood, Student-t tails | GARCH(1,1)-t with refits every 21 days | GARCH added to the comparison and the Diebold-Mariano table | 2 |
| M3 | HAR and heterogeneous traders | HAR regression | Full forecast comparison by asset and period | 1–2 |
| M4 | VaR, coverage tests, Basel traffic light | VaR series, historical simulation, Kupiec, Christoffersen, traffic light | Headline chart: exceedances over time for each asset | 2 |
| M5 | — | README story, "Where the models fail", limitations, `readme-optimization` audit | Pinned on GitHub profile | 1–2 |
| Stretch | — | LightGBM, Expected Shortfall, marimo notebook on GitHub Pages | — | — |

Total for the core project: about 10–12 weeks.

**Claude's role at each milestone:** explain the learning step and suggest one reading. Review Rosy's pull request with the `backtesting-frameworks`, `econometrics-skills` and `yfinance-data` skills. Check every README claim against `results/`.

## Left to the builder (Rosy)
Module boundaries inside `src/`, chart choices beyond the headline chart, the README wording, and whether period splits use calendar years or crisis windows.

## Verification
- `uv run pytest` passes offline.
- `uv run <cli> build` regenerates every CSV and chart from `data/raw/` without network access.
- No-look-ahead test passes for every model.
- `~/.claude/skills/readme-optimization/scripts/readme-audit.sh` passes before the project is pinned. Every README number matches a file in `results/`.

## Review log
A builder-check reviewer read the design on 2026-12-07 and raised six points.
- **Settled as my calls:**
  - The target now includes the overnight return.
  - One primary Diebold-Mariano comparison with a Holm correction.
  - The Student-t degrees of freedom are fitted per model at each refit.
  - USO is split before and after April 2020.
  - The README audit script exists at the path given.
- **Decided by Rosy:** the raw-data handling above.

## Next step after approval
Copy this design into the new repo as `docs/design.md`. Then use `superpowers:writing-plans` to turn milestone M0 into step-by-step tasks for Rosy.
