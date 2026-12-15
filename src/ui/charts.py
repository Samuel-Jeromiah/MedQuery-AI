"""Bar charts for the Results page, drawn to the dataviz rules: thin bars with a rounded end
from one baseline, the value at each bar's tip in text colors (never the bar's color), hairline
gridlines, no frame, a legend whenever there are two series, and hover tooltips. Series colors are
the theme's chart colors, checked with the dataviz validator for color-blind separation.
"""
from __future__ import annotations

import altair as alt
import pandas as pd

SERIES = ("#8E3B6E", "#B8860B")           # chartCategoricalColors 1 and 2 in src/.streamlit/config.toml
TEXT, MUTED, GRID = "#3A1F33", "#6E5367", "#EBD6E2"
FONT = "Source Sans"


def _axis(**kw) -> alt.Axis:
    style = dict(domain=False, ticks=False, labelColor=MUTED, titleColor=MUTED, labelFont=FONT, titleFont=FONT,
                 labelFontSize=12, titleFontSize=12, titleFontWeight="normal", gridColor=GRID, gridWidth=1,
                 labelFlush=True)   # the first and last tick labels stay inside the chart, even on a phone
    return alt.Axis(**{**style, **kw})


def _category_axis() -> alt.Axis:
    return _axis(grid=False, labelColor=TEXT, labelFontSize=13, labelPadding=8, labelLimit=280)


def grouped_bars(df: pd.DataFrame, *, value: str, label: str, title: str, axis_format: str) -> alt.LayerChart:
    """Horizontal bars: one group per model, one bar per setup in each group.
    df has columns model, setup, `value`, and `label` (the value as text, shown at the bar's tip)."""
    models = list(dict.fromkeys(df["model"]))
    setups = list(dict.fromkeys(df["setup"]))
    place = dict(
        y=alt.Y("model:N", sort=models, title=None, axis=_category_axis()),
        yOffset=alt.YOffset("setup:N", sort=setups),
        x=alt.X(f"{value}:Q", title=title, scale=alt.Scale(domain=[0, float(df[value].max()) * 1.25], nice=False),
                axis=_axis(format=axis_format, tickCount=4)),
        tooltip=[alt.Tooltip("model:N", title="Model"), alt.Tooltip("setup:N", title="Setup"),
                 alt.Tooltip(f"{label}:N", title=title.capitalize())],
    )
    bars = alt.Chart(df).mark_bar(cornerRadiusEnd=4, size=16).encode(
        **place,
        color=alt.Color("setup:N", sort=setups, scale=alt.Scale(domain=setups, range=list(SERIES[:len(setups)])),
                        legend=alt.Legend(title=None, orient="top", direction="horizontal", labelColor=TEXT,
                                          labelFont=FONT, labelFontSize=12, symbolType="square", symbolSize=110)))
    tips = alt.Chart(df).mark_text(align="left", dx=5, color=TEXT, font=FONT, fontSize=12).encode(
        **place, text=f"{label}:N")
    # Streamlit fits the whole chart (legend and axis included) into this height: room for the
    # legend and the axis, then 56 px per model, so two 16 px bars and air between the groups
    return (bars + tips).properties(height=90 + 56 * len(models)).configure_view(strokeWidth=0)


def ranked_bars(df: pd.DataFrame, *, value: str, label: str, title: str, axis_format: str) -> alt.LayerChart:
    """Horizontal bars in one color, largest first. df has columns name, `value` and `label`."""
    order = list(df.sort_values(value, ascending=False)["name"])
    place = dict(
        y=alt.Y("name:N", sort=order, title=None, axis=_category_axis()),
        x=alt.X(f"{value}:Q", title=title, scale=alt.Scale(domain=[0, float(df[value].max()) * 1.2], nice=False),
                axis=_axis(format=axis_format, tickCount=4)),
        tooltip=[alt.Tooltip("name:N", title="What"), alt.Tooltip(f"{label}:N", title=title.capitalize())],
    )
    bars = alt.Chart(df).mark_bar(cornerRadiusEnd=4, size=18, color=SERIES[0]).encode(**place)
    tips = alt.Chart(df).mark_text(align="left", dx=5, color=TEXT, font=FONT, fontSize=12).encode(
        **place, text=f"{label}:N")
    return (bars + tips).properties(height=50 + 34 * len(df)).configure_view(strokeWidth=0)   # axis + 34 px a bar
