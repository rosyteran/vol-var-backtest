"""Run each notebook and check that its charts will render in the browser app.

Usage, from the project folder:
    uv run --no-project --with 'marimo>=0.26' --with altair --with pandas python notebooks/check.py

Every cell must run, and every chart must pass the strict JSON encoder
(a NaN in a chart's data breaks it in the browser but not locally).
"""

import importlib.util
import json
from pathlib import Path

import altair as alt

for path in sorted(Path(__file__).parent.glob("realized-volatility*.py")):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _, defs = module.app.run()  # raises if any cell fails
    charts = {"acf_chart": defs["acf_chart"], "vol_chart": defs["vol_view"][0]}
    for name, chart in charts.items():
        assert isinstance(chart, alt.TopLevelMixin), f"{path.name}: {name} is not a chart"
        json.dumps(chart.to_dict(), allow_nan=False)
    print(f"{path.name}: all cells ran; {len(charts)} charts pass strict JSON")
