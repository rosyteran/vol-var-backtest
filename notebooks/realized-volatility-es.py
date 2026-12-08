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
    # La volatilidad llega en rachas

    *¿Cuánto se movieron cada día las acciones de EE. UU., los bonos del Tesoro a largo plazo, el oro y el petróleo entre 2006 y 2026, y duran los períodos de calma y de tormenta? Esta página explora los datos de [vol-var-backtest](https://github.com/rosyteran/vol-var-backtest), un proyecto que pondrá a prueba pronósticos de volatilidad y el Valor en Riesgo (VaR).*

    [Read in English](../)

    **Estado:** hito M0 de 6, solo datos. Todavía no se ha ajustado ningún modelo de pronóstico, así que nada de lo que aparece aquí dice qué tan bien funciona un modelo.
    """)
    return


@app.cell
def _(mo):
    # Preparación: estilo de los gráficos y datos. Oculto en la app.
    import sys

    import altair as alt
    import pandas as pd

    if "pyodide" in sys.modules:
        # En la app del navegador, leer desde raw GitHub: GitHub Pages comprime los CSV y pandas en el navegador no puede leerlos.
        RESULTS = "https://raw.githubusercontent.com/rosyteran/vol-var-backtest/main/results"
    else:
        RESULTS = str(mo.notebook_location().parent / "results")

    # Varianza realizada diaria: rendimiento logarítmico nocturno al cuadrado más el estimador de Garman-Klass.
    rv = pd.read_csv(f"{RESULTS}/realized_variance.csv", parse_dates=["date"], index_col="date")
    # Autocorrelación de los rendimientos diarios y de los rendimientos al cuadrado en los rezagos 1, 5 y 21.
    acf = pd.read_csv(f"{RESULTS}/volatility_clustering.csv")
    alt.data_transformers.disable_max_rows()  # unos 20.000 puntos: el navegador los maneja bien

    NAMES = {"SPY": "SPY, acciones de EE. UU.", "TLT": "TLT, bonos del Tesoro a largo plazo", "GLD": "GLD, oro", "USO": "USO, petróleo"}
    # Colores y tintas de texto de src/volvar/style.py (LIGHT), los mismos del gráfico del README.
    BLUE, ORANGE = "#257de0", "#f47230"
    TEXT, TEXT_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    ES = alt.Locale(
        number=alt.NumberLocale(decimal=",", thousands=".", grouping=[3], currency=["$", ""]),
        time=alt.TimeLocale(
            dateTime="%A, %e de %B de %Y, %X", date="%d/%m/%Y", time="%H:%M:%S", periods=["AM", "PM"],
            days=["domingo", "lunes", "martes", "miércoles", "jueves", "viernes", "sábado"],
            shortDays=["dom", "lun", "mar", "mié", "jue", "vie", "sáb"],
            months=["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre"],
            shortMonths=["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"],
        ),
    )

    def num(x, d=2):
        """Número con coma decimal, como en español."""
        return f"{x:.{d}f}".replace(".", ",")

    def frame(chart, title, subtitle):
        """El estilo de los gráficos del proyecto: título a la izquierda, ejes discretos, sin borde."""
        return (
            chart.properties(title=alt.TitleParams(title, subtitle=subtitle, anchor="start", fontSize=17, fontWeight=600,
                                                   color=TEXT, subtitleColor=TEXT_2, subtitleFontSize=12, offset=14))
            .configure(background="#ffffff", font="Helvetica Neue, Helvetica, Arial, sans-serif", locale=ES)
            .configure_view(stroke=None)
            .configure_axis(gridColor=GRID, domainColor=AXIS, tickColor=AXIS, labelColor=TEXT_2, titleColor=TEXT_2,
                            labelFontSize=11, titleFontSize=11, titleFontWeight="normal")
            .configure_header(labelColor=TEXT, labelFontSize=12, labelAnchor="start", labelAngle=0, labelOrient="top", title=None)
            .configure_legend(orient="top", labelColor=TEXT, titleColor=TEXT_2, labelFontSize=12)
        )

    def note(text):
        return mo.md(f'<span style="font-size:0.8em;color:{TEXT_2}">{text}</span>')

    return BLUE, NAMES, ORANGE, acf, alt, frame, note, num, pd, rv


@app.cell
def _(NAMES, mo):
    assets = mo.ui.multiselect(options=list(NAMES), value=list(NAMES), label="Activos")
    window = mo.ui.dropdown(options={"1 semana (5 días)": 5, "1 mes (21 días)": 21, "3 meses (63 días)": 63},
                            value="1 mes (21 días)", label="Ventana de promedio")
    mo.hstack([assets, window], justify="start", gap=2)
    return assets, window


@app.cell
def _(BLUE, NAMES, alt, assets, frame, note, num, pd, rv, window):
    # La misma fórmula que volvar.charts.annualized_vol, con la ventana elegida arriba.
    vol = (100 * (252 * rv[assets.value].rolling(window.value).mean()) ** 0.5).dropna()
    long = vol.reset_index().melt("date", var_name="ticker", value_name="vol")
    long["asset"] = long["ticker"].map(NAMES)
    vol_chart = frame(
        alt.Chart(long).mark_line(color=BLUE, strokeWidth=1.2).encode(
            x=alt.X("date:T", title=None),
            y=alt.Y("vol:Q", title="% anualizado", scale=alt.Scale(zero=True)),
            tooltip=[alt.Tooltip("asset:N", title="Activo"), alt.Tooltip("date:T", title="Día", format="%d/%m/%Y"),
                     alt.Tooltip("vol:Q", title="Volatilidad, % anualizado", format=".1f")],
        ).properties(width=640, height=110).interactive(bind_y=False)
        .facet(row=alt.Row("asset:N", sort=[NAMES[t] for t in assets.value]))
        .resolve_scale(y="independent"),
        "Años de calma, luego tormentas repentinas",
        f"Volatilidad realizada promediada en {window.value} días hábiles, % anualizado. Cada activo tiene su propia escala.",
    )
    peaks = pd.DataFrame({"peak": vol.max(), "day": vol.idxmax()})
    peak_text = "; ".join(f"{t} {num(row.peak, 0)} % el {row.day:%d/%m/%Y}" for t, row in peaks.iterrows())
    vol_view = [vol_chart, note(f"Punto más alto en esta vista: {peak_text}. Arrastra para desplazarte, usa la rueda para acercar y haz doble clic para volver. "
                                "Fuente: Yahoo Finance vía yfinance, precios diarios ajustados, descargados el 07/12/2026; "
                                "tabla: <a href='https://github.com/rosyteran/vol-var-backtest/blob/main/results/realized_variance.csv'>realized_variance.csv</a>.")]
    return (vol_view,)


@app.cell
def _(mo, vol_view):
    mo.vstack(vol_view, gap=0.25)
    return


@app.cell(hide_code=True)
def _(acf, mo, num):
    _lag1 = acf[acf["lag"] == 1].set_index("ticker")
    _lag21 = acf[acf["lag"] == 21].set_index("ticker")["acf_squared_returns"]
    mo.md(f"""
    ## A un movimiento grande le sigue otro movimiento grande

    El signo de un rendimiento apenas se repite al día siguiente: la autocorrelación de los rendimientos de SPY en el rezago 1 es {num(_lag1.loc['SPY', 'acf_returns'])}.
    El tamaño del movimiento sí se repite. Para los rendimientos al cuadrado, la autocorrelación en el rezago 1 es
    {'; '.join(f"{t} {num(v)}" for t, v in _lag1['acf_squared_returns'].items())},
    y después de 21 días hábiles (alrededor de un mes) sigue siendo positiva:
    {'; '.join(f"{t} {num(v)}" for t, v in _lag21.items())}.
    Esta persistencia es lo que los modelos de volatilidad intentan aprovechar. Son descripciones de toda la muestra, no pronósticos.
    """)
    return


@app.cell
def _(BLUE, NAMES, ORANGE, acf, alt, frame, mo, note):
    _bars = acf.melt(["ticker", "lag"], var_name="measure", value_name="acf")
    _bars["measure"] = _bars["measure"].map({"acf_returns": "Rendimientos", "acf_squared_returns": "Rendimientos al cuadrado"})
    _bars["asset"] = _bars["ticker"].map(NAMES)
    acf_chart = frame(
        alt.Chart(_bars).mark_bar(cornerRadiusEnd=4, width={"band": 0.8}).encode(
            x=alt.X("lag:O", title="Rezago, días hábiles", axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("measure:N", sort=["Rendimientos", "Rendimientos al cuadrado"]),
            y=alt.Y("acf:Q", title="Autocorrelación"),
            color=alt.Color("measure:N", title=None,
                            scale=alt.Scale(domain=["Rendimientos", "Rendimientos al cuadrado"], range=[BLUE, ORANGE])),
            tooltip=[alt.Tooltip("asset:N", title="Activo"), alt.Tooltip("lag:O", title="Rezago, días"),
                     alt.Tooltip("measure:N", title="Serie"), alt.Tooltip("acf:Q", title="Autocorrelación", format=".2f")],
        ).properties(width=150, height=180)
        .facet(column=alt.Column("asset:N", sort=list(NAMES.values()))),
        "El tamaño del movimiento persiste; la dirección, apenas",
        "Autocorrelación en los rezagos 1, 5 y 21 días hábiles, del 11/04/2006 al 04/12/2026",
    )
    mo.vstack([acf_chart, note("Pasa el cursor o toca una barra para ver su valor. Tabla: "
                               "<a href='https://github.com/rosyteran/vol-var-backtest/blob/main/results/volatility_clustering.csv'>volatility_clustering.csv</a>.")],
              gap=0.25)
    return (acf_chart,)


@app.cell
def _(acf, mo):
    mo.accordion({"Ver la tabla de autocorrelaciones": mo.ui.table(acf.round(3), selection=None)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Límites de esta página

    - La varianza realizada se calcula con los precios diarios de apertura, máximo, mínimo y cierre, no con datos intradía, así que es una aproximación con ruido.
    - Solo cuatro activos. USO tiene un quiebre estructural en 2020 (un *reverse split*, una nueva política de renovación de futuros y precios negativos del petróleo), así que sus cifras deben leerse con cuidado.
    - Lo próximo: el proyecto agrega pronósticos de ventana móvil y EWMA, luego GARCH, HAR y pruebas retrospectivas del Valor en Riesgo. Código, método y pruebas: [github.com/rosyteran/vol-var-backtest](https://github.com/rosyteran/vol-var-backtest).
    """)
    return


if __name__ == "__main__":
    app.run()
