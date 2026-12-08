# /// script
# requires-python = ">=3.12"
# dependencies = ["marimo>=0.26", "altair>=5", "pandas>=2"]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Volatility comes in clusters

    *How jumpy were US stocks, long Treasuries, gold and oil each day from 2006 to 2026, and do calm and stormy stretches last? This page explores the data behind [vol-var-backtest](https://github.com/rosyteran/vol-var-backtest), a project that will test volatility forecasts and Value at Risk.*

    [Leer en español](es/)

    **Status:** milestone M0 of 6, data only. No forecasting model is fitted yet, so nothing here says how well any model works.
    """)
    return


@app.cell
def _(mo):
    # Setup: chart look and data. Hidden in the app.
    import sys

    import altair as alt
    import pandas as pd

    if "pyodide" in sys.modules:
        # In the browser app, read from raw GitHub: GitHub Pages gzips CSVs and pandas in the browser then fails to read them.
        RESULTS = "https://raw.githubusercontent.com/rosyteran/vol-var-backtest/main/results"
    else:
        RESULTS = str(mo.notebook_location().parent / "results")

    # Daily realized variance: overnight squared log return plus the Garman-Klass estimate.
    rv = pd.read_csv(f"{RESULTS}/realized_variance.csv", parse_dates=["date"], index_col="date")
    # Autocorrelation of daily returns and of squared returns at lags 1, 5 and 21.
    acf = pd.read_csv(f"{RESULTS}/volatility_clustering.csv")
    alt.data_transformers.disable_max_rows()  # about 20,000 points: fine in the browser

    NAMES = {"SPY": "SPY, US stocks", "TLT": "TLT, long US Treasuries", "GLD": "GLD, gold", "USO": "USO, oil"}
    # Colors and text inks from src/volvar/style.py (LIGHT), the same as the README chart.
    BLUE, ORANGE = "#257de0", "#f47230"
    TEXT, TEXT_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

    def frame(chart, title, subtitle):
        """The project's chart look: left-aligned title, quiet axes, no border."""
        return (
            chart.properties(title=alt.TitleParams(title, subtitle=subtitle, anchor="start", fontSize=17, fontWeight=600,
                                                   color=TEXT, subtitleColor=TEXT_2, subtitleFontSize=12, offset=14))
            .configure(background="#ffffff", font="Helvetica Neue, Helvetica, Arial, sans-serif")
            .configure_view(stroke=None)
            .configure_axis(gridColor=GRID, domainColor=AXIS, tickColor=AXIS, labelColor=TEXT_2, titleColor=TEXT_2,
                            labelFontSize=11, titleFontSize=11, titleFontWeight="normal")
            .configure_header(labelColor=TEXT, labelFontSize=12, labelAnchor="start", labelAngle=0, labelOrient="top", title=None)
            .configure_legend(orient="top", labelColor=TEXT, titleColor=TEXT_2, labelFontSize=12)
        )

    def note(text):
        return mo.md(f'<span style="font-size:0.8em;color:{TEXT_2}">{text}</span>')

    return BLUE, NAMES, ORANGE, acf, alt, frame, note, pd, rv


@app.cell
def _(NAMES, mo):
    assets = mo.ui.multiselect(options=list(NAMES), value=list(NAMES), label="Assets")
    window = mo.ui.dropdown(options={"1 week (5 days)": 5, "1 month (21 days)": 21, "3 months (63 days)": 63},
                            value="1 month (21 days)", label="Averaging window")
    mo.hstack([assets, window], justify="start", gap=2)
    return assets, window


@app.cell
def _(BLUE, NAMES, alt, assets, frame, note, pd, rv, window):
    # Same formula as volvar.charts.annualized_vol, with the window chosen above.
    vol = (100 * (252 * rv[assets.value].rolling(window.value).mean()) ** 0.5).dropna()
    long = vol.reset_index().melt("date", var_name="ticker", value_name="vol")
    long["asset"] = long["ticker"].map(NAMES)
    vol_chart = frame(
        alt.Chart(long).mark_line(color=BLUE, strokeWidth=1.2).encode(
            x=alt.X("date:T", title=None),
            y=alt.Y("vol:Q", title="Annualized %", scale=alt.Scale(zero=True)),
            tooltip=[alt.Tooltip("asset:N", title="Asset"), alt.Tooltip("date:T", title="Day", format="%Y-%m-%d"),
                     alt.Tooltip("vol:Q", title="Volatility, annualized %", format=".1f")],
        ).properties(width=640, height=110).interactive(bind_y=False)
        .facet(row=alt.Row("asset:N", sort=[NAMES[t] for t in assets.value]))
        .resolve_scale(y="independent"),
        "Calm years, then sudden storms",
        f"Realized volatility averaged over {window.value} trading days, annualized %. Each asset has its own scale.",
    )
    peaks = pd.DataFrame({"peak": vol.max().round(0), "day": vol.idxmax().dt.date})
    peak_text = "; ".join(f"{t} {row.peak:.0f}% on {row.day}" for t, row in peaks.iterrows())
    vol_view = [vol_chart, note(f"Highest point in this view: {peak_text}. Drag to pan, scroll to zoom, double-click to reset. "
                                "Source: Yahoo Finance via yfinance, adjusted daily prices, retrieved 2026-12-07; "
                                "table: <a href='https://github.com/rosyteran/vol-var-backtest/blob/main/results/realized_variance.csv'>realized_variance.csv</a>.")]
    return (vol_view,)


@app.cell
def _(mo, vol_view):
    mo.vstack(vol_view, gap=0.25)
    return


@app.cell(hide_code=True)
def _(acf, mo):
    _lag1 = acf[acf["lag"] == 1].set_index("ticker")
    _lag21 = acf[acf["lag"] == 21].set_index("ticker")["acf_squared_returns"]
    mo.md(f"""
    ## Large moves follow large moves

    A return's sign barely carries over to the next day: SPY's lag-1 autocorrelation of returns is {_lag1.loc['SPY', 'acf_returns']:.2f}.
    The size of the move does carry over. For squared returns, lag-1 autocorrelation is
    {', '.join(f"{t} {v:.2f}" for t, v in _lag1['acf_squared_returns'].items())},
    and after 21 trading days (about a month) it is still positive:
    {', '.join(f"{t} {v:.2f}" for t, v in _lag21.items())}.
    This persistence is what volatility models try to exploit. These are whole-sample descriptions, not forecasts.
    """)
    return


@app.cell
def _(BLUE, NAMES, ORANGE, acf, alt, frame, mo, note):
    _bars = acf.melt(["ticker", "lag"], var_name="measure", value_name="acf")
    _bars["measure"] = _bars["measure"].map({"acf_returns": "Returns", "acf_squared_returns": "Squared returns"})
    _bars["asset"] = _bars["ticker"].map(NAMES)
    acf_chart = frame(
        alt.Chart(_bars).mark_bar(cornerRadiusEnd=4, width={"band": 0.8}).encode(
            x=alt.X("lag:O", title="Lag, trading days", axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("measure:N", sort=["Returns", "Squared returns"]),
            y=alt.Y("acf:Q", title="Autocorrelation"),
            color=alt.Color("measure:N", title=None, scale=alt.Scale(domain=["Returns", "Squared returns"], range=[BLUE, ORANGE])),
            tooltip=[alt.Tooltip("asset:N", title="Asset"), alt.Tooltip("lag:O", title="Lag, days"),
                     alt.Tooltip("measure:N", title="Series"), alt.Tooltip("acf:Q", title="Autocorrelation", format=".2f")],
        ).properties(width=150, height=180)
        .facet(column=alt.Column("asset:N", sort=list(NAMES.values()))),
        "Move sizes persist; directions barely do",
        "Autocorrelation at lags 1, 5 and 21 trading days, 2006-04-11 to 2026-12-04",
    )
    mo.vstack([acf_chart, note("Hover or tap a bar for its value. Table: "
                               "<a href='https://github.com/rosyteran/vol-var-backtest/blob/main/results/volatility_clustering.csv'>volatility_clustering.csv</a>.")],
              gap=0.25)
    return (acf_chart,)


@app.cell
def _(acf, mo):
    mo.accordion({"Show the autocorrelation table": mo.ui.table(acf.round(3), selection=None)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Limits of this page

    - Realized variance here comes from daily open, high, low and close, not intraday data, so it is a noisy proxy.
    - Four assets only. USO has a structural break in 2020 (a reverse split, a new futures roll policy and negative oil prices), so read its numbers with care.
    - Next: the project adds rolling and EWMA forecasts, then GARCH, HAR and Value at Risk backtests. Code, method and tests: [github.com/rosyteran/vol-var-backtest](https://github.com/rosyteran/vol-var-backtest).
    """)
    return


if __name__ == "__main__":
    app.run()
