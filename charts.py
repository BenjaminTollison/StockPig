"""Score histograms in three-point bands, shared by every page."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd

FIRST_COLOR, SECOND_COLOR = "#257de0", "#f47230"


def _bands(scores, weights=None) -> pd.Series:
    """How much falls in each band, by the band's lowest score."""
    scores = np.asarray(scores)
    weights = np.ones(len(scores)) if weights is None else np.asarray(weights, dtype=float)
    return pd.Series(weights).groupby(scores // 3 * 3).sum()


def _panel(bands: pd.Series, color: str, x_title: str | None, ends: list[float], top: float, chance: bool):
    name = "Chance" if chance else "Team scores"
    sign = "" if chance else "+"
    data = pd.DataFrame({
        "left": bands.index + 0.1, "right": bands.index + 2.9, "zero": 0.0,
        name: bands.to_numpy(float),
        "Points": [f"{low:{sign}.0f} to {low + 2:{sign}.0f}" for low in bands.index],
    })
    form = ".0%" if chance else "d"
    # Rectangles, because Vega-Lite draws nothing here for bars with ready-made bins.
    return (
        alt.Chart(data)
        .mark_rect(color=color, cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("left:Q", title=x_title, scale=alt.Scale(domain=ends, nice=False),
                    axis=alt.Axis(grid=False, tickMinStep=1)),
            x2="right:Q",
            y=alt.Y(f"{name}:Q", title=None, scale=alt.Scale(domain=[0, top]),
                    axis=alt.Axis(format=form, tickCount=4)),
            y2="zero:Q",
            tooltip=["Points", alt.Tooltip(f"{name}:Q", format=".1%" if chance else "d")],
        )
    )


def team_scores(teams: list[tuple]) -> alt.VConcatChart:
    """One panel per team on the same scales. Each team is (name, scores) or (name, scores, chances)."""
    found = [(name, _bands(scores, *chances)) for name, scores, *chances in teams]
    found = [(name, bands / bands.sum()) for name, bands in found]
    ends = [0, float(max(bands.index.max() for _, bands in found) + 3)]
    top = float(max(bands.max() for _, bands in found))
    return alt.vconcat(*(
        _panel(bands, color, "Points" if place == len(found) - 1 else None, ends, top, True).properties(
            height=130, width="container", title=alt.Title(name, anchor="start")
        )
        for place, ((name, bands), color) in enumerate(zip(found, (FIRST_COLOR, SECOND_COLOR)))
    ))


def errors(values) -> alt.Chart:
    """Actual minus predicted points."""
    bands = _bands(np.rint(values))
    ends = [float(bands.index.min()), float(bands.index.max() + 3)]
    return _panel(
        bands, FIRST_COLOR, "Actual points minus predicted points", ends, float(bands.max()), False
    ).properties(height=220)
