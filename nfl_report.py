"""The NFL week behind both NFL pages and the phone data file: fresh data, last trained model.

No page code here.
"""

from __future__ import annotations

from dataclasses import dataclass
import time

import pandas as pd
import polars as pl

import nfl_data
import nfl_model
import training
from training import NflTraining

LEAGUE = "nfl"


@dataclass
class NflWeek:
    forecast: nfl_model.Forecast
    record: training.Record
    # What changed since the model was trained; empty when it is up to date.
    changes: list[str]
    # The newest week in the teams' inputs.
    stats_through: str


def _through(prepared: nfl_model.Prepared) -> str:
    newest = prepared.results().iloc[-1]
    return f"{int(newest['season'])} {nfl_model.week_name(newest['season'], newest['week'])}"


def load_plays(season: int, settings: NflTraining) -> pl.DataFrame:
    return nfl_data.load_plays(nfl_model.seasons_needed(season, settings))


def train(
    games: pd.DataFrame, plays: pl.DataFrame, season: int, week: int, settings: NflTraining,
    previous: training.Record | None = None,
) -> training.Record:
    """Train for this week and save the model. Only the Train button calls this."""
    start = time.perf_counter()
    prepared = nfl_model.prepare(games, plays, season, week, settings)
    trained = nfl_model.train(prepared)
    model_row = trained.accuracy.iloc[0]
    last = trained.facts["to"]
    return training.save_model(
        LEAGUE, season, week, settings, trained, previous=previous,
        seconds=time.perf_counter() - start, rows=trained.facts["scores"],
        through=f"{last[0]} {nfl_model.week_name(*last)}",
        accuracy={name: float(model_row[name]) for name in ("MAE", "RMSE", "R²", "Games")},
        results=training.known_results(prepared.results()),
    )


def make(
    games: pd.DataFrame, plays: pl.DataFrame, season: int, week: int, settings: NflTraining, record: training.Record
) -> NflWeek:
    """Predict with a saved model. Team inputs are fresh, worked out the way the model learned them."""
    if not training.may_predict(record, season, week, training.games_from(games, season, week)):
        raise ValueError("This model has already seen results from this week.")
    prepared = nfl_model.prepare(games, plays, season, week, record.settings_of(LEAGUE))
    return NflWeek(
        forecast=nfl_model.predict(prepared, training.load_model(LEAGUE, record)),
        record=record,
        changes=training.out_of_date(LEAGUE, record, settings, training.known_results(prepared.results())),
        stats_through=_through(prepared),
    )
