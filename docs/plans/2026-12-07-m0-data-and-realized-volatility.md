# M0: Data and Realized Volatility Implementation Plan

> **Who builds this:** Rosy writes all the code. Claude explains the learning step, answers questions and reviews the pull request. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Download four ETFs, compute each day's realized variance, and publish a chart and a table showing that volatility clusters. This is why volatility can be forecast at all.

**Architecture:** A `uv` Python package named `volvar` with the same shape as `venezuela-in-data`.
- `fetch` downloads raw prices to `data/raw/`. That folder is not committed.
- `build` reads them offline and writes `results/*.csv` and `charts/*.png`. Both are committed.
- The math lives in small, pure functions with hand-checked tests.

**Tech Stack:** Python ≥ 3.12, uv, pandas, numpy, matplotlib, yfinance, pytest.

**Spec:** `docs/design.md` (milestone M0).

## Global Constraints

- Assets: `SPY`, `TLT`, `GLD`, `USO`. Start date `2006-04-10` (USO's first trading day).
- Realized variance for day t is ln(Openₜ / Closeₜ₋₁)² plus the Garman-Klass estimator: 0.5·ln(Hₜ/Lₜ)² − (2·ln 2 − 1)·ln(Cₜ/Oₜ)².
- Prices are adjusted for splits and dividends (`auto_adjust=True`).
- `data/raw/` is in `.gitignore`. Never commit Yahoo data. Commit `results/` and `charts/` only.
- Tests run offline and use synthetic data only.
- Commit identity: `Rosany Straub <132640506+rosyteran@users.noreply.github.com>`. `pyproject.toml` author: `Rosany Straub`.
- Run every command from `ai-finance-projects/vol-var-backtest/`. Paths are resolved from the current directory.
- Charts come as light and dark PNG pairs named `NN-<name>-light.png` and `NN-<name>-dark.png`.

## Review Focus

1. **A yfinance download comes back empty or with extra column levels** (rate limit, typo in a ticker). `fetch` must stop with an error naming the ticker. It must never write an empty CSV. *Test in Task 4.*
2. **A raw file has an impossible row**: high below close, a price of zero or less, or a missing value. `load_prices` must raise `ValueError` naming the ticker and the date. *Test in Task 3.*
3. **Someone runs `build` before `fetch`.** It must raise `FileNotFoundError` with the message "run `volvar fetch` first", not a pandas traceback. *Test in Task 3.*
4. **The first day has no previous close.** The realized-variance output must start on day 2 and contain no NaN. *Test in Task 2.*
5. **A flat day** (open = high = low = close). Realized variance must be exactly 0, not NaN or a negative number. *Test in Task 2.*

---

### Task 0: Learn first (no code to commit)

- [ ] **Step 1: Read** Rama Cont (2001), "Empirical properties of asset returns: stylized facts and statistical issues", *Quantitative Finance* 1(2). Focus on sections 1–3: heavy tails, no autocorrelation in returns, and volatility clustering.
- [ ] **Step 2: Try it by hand.** In a scratch notebook outside the repo, download SPY, compute daily log returns, and plot:
  - the returns over time;
  - the autocorrelation of returns at lags 1–50;
  - the autocorrelation of squared returns at lags 1–50.
- [ ] **Step 3: Check yourself.** Explain in two sentences why the second autocorrelation plot means volatility is forecastable while returns are not. Bring that explanation to the review.

### Task 1: Repo scaffold

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `src/volvar/__init__.py`, `tests/test_smoke.py`
- Existing: `docs/design.md`, this plan

- [ ] **Step 1: Initialize the repo.** Run `git init -b main` and `uv init --package --name volvar .`. Then set the commit identity:

```bash
git config user.name "Rosany Straub"
git config user.email "132640506+rosyteran@users.noreply.github.com"
```

- [ ] **Step 2: Add dependencies.** Run `uv add pandas numpy matplotlib yfinance` and `uv add --dev pytest`. In `pyproject.toml`:
  - set `requires-python = ">=3.12"` and `authors = [{ name = "Rosany Straub" }]`;
  - add `[project.scripts] volvar = "volvar.cli:main"`;
  - add `[tool.pytest.ini_options] testpaths = ["tests"]`.
- [ ] **Step 3: Write `.gitignore`.** Copy `venezuela-in-data/.gitignore` and add `data/raw/` and `.env`.
- [ ] **Step 4: Write the smoke test.** `tests/test_smoke.py::test_package_imports` should `import volvar` and assert nothing else.
- [ ] **Step 5: Run the tests.** Run `uv run pytest`. Expected: `1 passed`.
- [ ] **Step 6: Commit on `main`, then branch.** Commit with the message `Start the project with its design and M0 plan`. Then run `git switch -c m0-data`. All later tasks go on this branch.

### Task 2: Realized variance

**Files:**
- Create: `src/volvar/realized.py`, `tests/test_realized.py`

**Interfaces:**
- Consumes: a price DataFrame with a `DatetimeIndex` and float columns `open`, `high`, `low`, `close`. Task 3 produces it.
- Produces:
  - `log_returns(close: pd.Series) -> pd.Series`
  - `garman_klass(prices: pd.DataFrame) -> pd.Series`
  - `overnight_squared(prices: pd.DataFrame) -> pd.Series`
  - `realized_variance(prices: pd.DataFrame) -> pd.Series`
  - All four return daily values, indexed by date.

- [ ] **Step 1: Write the failing tests.** Use this fixture: day 1 O=100, H=110, L=95, C=105; day 2 O=102, H=106, L=101, C=104.

```python
def test_garman_klass_matches_hand_values():
    assert garman_klass(two_days) == pytest.approx([0.0098267233, 0.0010216855], abs=1e-9)

def test_overnight_uses_previous_close():
    assert overnight_squared(two_days).iloc[-1] == pytest.approx(0.0008402773, abs=1e-9)

def test_realized_variance_starts_on_day_two_without_nan():
    rv = realized_variance(two_days)
    assert list(rv.index) == [two_days.index[1]]
    assert rv.iloc[0] == pytest.approx(0.0018619628, abs=1e-9)
    assert not rv.isna().any()

def test_flat_day_has_zero_variance():
    # day 2: open = high = low = close = previous close
    assert realized_variance(flat_days).iloc[0] == 0.0
```

- [ ] **Step 2: Run them and confirm they fail.** Run `uv run pytest tests/test_realized.py -v`. Expected: FAIL with `ImportError`.
- [ ] **Step 3: Implement the four functions** in `src/volvar/realized.py` with `numpy.log`. `realized_variance` is `overnight_squared + garman_klass` with the first row dropped.
- [ ] **Step 4: Run them and confirm they pass.** Run `uv run pytest tests/test_realized.py -v`. Expected: `4 passed`.
- [ ] **Step 5: Commit.** Message: `Compute daily realized variance from overnight and Garman-Klass parts`.

### Task 3: Load and validate raw prices

**Files:**
- Create: `src/volvar/data.py`, `tests/test_data.py`

**Interfaces:**
- Consumes: `data/raw/<TICKER>.csv` with columns `date,open,high,low,close,volume`. Task 4 writes it.
- Produces:
  - `TICKERS: tuple[str, ...] = ("SPY", "TLT", "GLD", "USO")`
  - `load_prices(raw: Path, ticker: str) -> pd.DataFrame` returns a sorted `DatetimeIndex` named `date` and float columns `open, high, low, close`.

- [ ] **Step 1: Write the failing tests.** Each test writes a small CSV to `tmp_path`.
  - `test_loads_sorted_unique_dates`: rows given out of order come back sorted.
  - `test_rejects_high_below_close`: `pytest.raises(ValueError, match="SPY.*2020-03-16")`.
  - `test_rejects_nonpositive_price`: `pytest.raises(ValueError, match="TLT")`.
  - `test_rejects_missing_value`: `pytest.raises(ValueError, match="GLD")`.
  - `test_missing_file_says_run_fetch`: `pytest.raises(FileNotFoundError, match="run `volvar fetch` first")`.
- [ ] **Step 2: Run them and confirm they fail.** Run `uv run pytest tests/test_data.py -v`. Expected: FAIL with `ImportError`.
- [ ] **Step 3: Implement `load_prices`.**
  - Read with `pd.read_csv(..., parse_dates=["date"], index_col="date")`, then sort and drop duplicate dates.
  - Validate in this order: no NaN; all prices > 0; `high >= max(open, close)` and `low <= min(open, close)`.
  - Every error message names the ticker and the first bad date.
- [ ] **Step 4: Run them and confirm they pass.** Run `uv run pytest tests/test_data.py -v`. Expected: `5 passed`.
- [ ] **Step 5: Commit.** Message: `Load raw prices and reject impossible rows`.

### Task 4: Fetch from Yahoo

**Files:**
- Create: `src/volvar/fetch.py`, `tests/test_fetch.py`

**Interfaces:**
- Consumes: `TICKERS` from `data.py`.
- Produces:
  - `START = "2006-04-10"`
  - `normalize_download(df: pd.DataFrame, ticker: str) -> pd.DataFrame` returns lower-case columns `open, high, low, close, volume`, with the index named `date`.
  - `fetch_all(raw: Path) -> list[Path]` writes one CSV per ticker and `RETRIEVED.txt` (ISO date).
  - `write_checksums(raw: Path, out: Path) -> Path` writes `results/raw_checksums.csv` with the columns `file,sha256,retrieved`.

- [ ] **Step 1: Write the failing offline tests.**
  - `test_normalize_flattens_two_level_columns`: a frame with columns `("Close","USO"), ("High","USO"), ...` comes back with flat lower-case names.
  - `test_normalize_rejects_empty_download`: `pytest.raises(ValueError, match="no rows for USO")`.
  - `test_checksums_match_file_contents`: write two files to `tmp_path`. Assert that each `sha256` equals `hashlib.sha256(bytes).hexdigest()` and that `retrieved` equals the date in `RETRIEVED.txt`.
- [ ] **Step 2: Run them and confirm they fail.** Run `uv run pytest tests/test_fetch.py -v`. Expected: FAIL with `ImportError`.
- [ ] **Step 3: Implement.**
  - Call `yf.download(ticker, start=START, auto_adjust=True, progress=False, multi_level_index=False)`.
  - Pass the result through `normalize_download`. It also handles the two-level case in case yfinance changes again.
  - Write a CSV only after normalization succeeds.
- [ ] **Step 4: Run them and confirm they pass.** Run `uv run pytest tests/test_fetch.py -v`. Expected: `3 passed`.
- [ ] **Step 5: Check against the real network.** Run `uv run python -c "from pathlib import Path; from volvar.fetch import fetch_all; print(fetch_all(Path('data/raw')))"`.
  - Expected: four paths plus `data/raw/RETRIEVED.txt`.
  - Each CSV starts on or near 2006-04-10.
  - `git status` shows nothing under `data/raw/`.
- [ ] **Step 6: Commit.** Message: `Fetch adjusted daily prices and record checksums`.

### Task 5: Build: results, clustering table and chart

**Files:**
- Create: `src/volvar/style.py` (copied from `venezuela-in-data/src/vzdata/style.py`, unchanged), `src/volvar/charts.py`, `src/volvar/build.py`, `src/volvar/cli.py`, `tests/test_build.py`

**Interfaces:**
- Consumes: `load_prices`, `TICKERS`, `log_returns`, `realized_variance`, `fetch_all`, `write_checksums`.
- Produces:
  - `clustering_table(returns: dict[str, pd.Series], lags: tuple[int, ...] = (1, 5, 21)) -> pd.DataFrame` with the columns `ticker, lag, acf_returns, acf_squared_returns`.
  - `build_all(raw: Path, results: Path, charts: Path) -> list[Path]` writes:
    - `results/realized_variance.csv` (`date` plus one column per ticker);
    - `results/volatility_clustering.csv`;
    - `results/raw_checksums.csv`;
    - `charts/01-realized-volatility-{light,dark}.png`.
  - CLI: `uv run volvar fetch | build | all`.

- [ ] **Step 1: Write the failing tests.**
  - `test_clustering_table_sign`: returns of `[1, -1] * 50` give `acf_returns` ≈ −1.0 at lag 1 (`abs=1e-9`).
  - `test_build_all_writes_every_output`:
    - Generate 60 synthetic days per ticker into `tmp_path/raw`. Use a seeded random walk with valid OHLC, plus `RETRIEVED.txt`.
    - Run `build_all`.
    - Assert that all five paths exist and that `realized_variance.csv` has 59 rows and 4 ticker columns.
- [ ] **Step 2: Run them and confirm they fail.** Run `uv run pytest tests/test_build.py -v`. Expected: FAIL with `ImportError`.
- [ ] **Step 3: Implement.**
  - `clustering_table` uses `Series.autocorr(lag)` on returns and on squared returns.
  - The chart has 4 stacked panels, one per asset, sharing the x-axis.
  - Plot annualized volatility in percent: `100 * sqrt(252 * rv.rolling(21).mean())`.
  - Reuse `themed` and the title, subtitle and source layout from `new_figure`.
  - The subtitle states the retrieval date.
  - `cli.py` follows `vzdata/cli.py`.
- [ ] **Step 4: Run all tests and confirm they pass.** Run `uv run pytest`. Expected: every test passes, with no network access.
- [ ] **Step 5: Run on real data.** Run `uv run volvar build`.
  - Open both PNGs. Volatility should spike in 2008 and March 2020 for SPY, and in April 2020 for USO.
  - In `volatility_clustering.csv`, `acf_squared_returns` should be clearly positive and larger than `acf_returns`.
- [ ] **Step 6: Commit.** Message: `Build the realized-variance table, clustering table and volatility chart`. Include `results/` and `charts/`.

### Task 6: README and pull request

**Files:**
- Create: `README.md`, `LICENSE` (MIT, as in `venezuela-in-data`)

- [ ] **Step 1: Write the README in your own words.** It needs:
  - the question from `docs/design.md`;
  - a status line: "M0 of 6: data and realized volatility";
  - prerequisites: `uv`, Python 3.12+;
  - the commands `uv run volvar all` and `uv run pytest`;
  - the chart (light and dark versions via `<picture>`);
  - one sentence on what `volatility_clustering.csv` shows, with its numbers;
  - a data note: Yahoo via yfinance, the retrieval date, raw prices not included, and checksums in `results/raw_checksums.csv`;
  - a short "Limitations so far" section.
- [ ] **Step 2: Check the numbers.** Every number in the README must appear in a file in `results/`.
- [ ] **Step 3: Run the audit.** Run `~/.claude/skills/readme-optimization/scripts/readme-audit.sh README.md`. Fix the real findings.
- [ ] **Step 4: Commit, publish and open the PR** (you do this; it is public).
  - Commit message: `Write the README for M0`.
  - Publish `main` first, then the branch:

    ```bash
    git switch main
    gh repo create rosyteran/vol-var-backtest --public --source . --push
    git switch m0-data
    git push -u origin m0-data
    ```
  - Open the PR: `gh pr create --title "M0: data and realized volatility"`.
- [ ] **Step 5: Ask Claude for the M0 review.** Then merge.

## Done when
- `uv run pytest` passes offline: 1 smoke + 4 realized + 5 data + 3 fetch + 2 build = 15 tests.
- `uv run volvar all` regenerates `results/` and `charts/`.
- `git ls-files data/raw` prints nothing.
- The PR is merged and the README shows the chart.
