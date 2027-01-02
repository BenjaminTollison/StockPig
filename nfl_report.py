"""The NFL week behind the NFL pages: fresh data, last trained model.

No page code here.
"""

from __future__ import annotations

from dataclasses import dataclass
import time

import pandas as pd
import polars as pl

import held_out
import nfl_data
import nfl_model
import quarterbacks
import rankings
import training
from training import NflTraining

LEAGUE = "nfl"
OLD_METHOD = "The model now counts who starts at quarterback. Train it to use that; until then it predicts as before."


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
    previous: training.Record | None = None, progress=None, known_passers: quarterbacks.Known | None = None,
) -> training.Record:
    """Train for this week and save the model. Only the Train button calls this."""
    start = time.perf_counter()
    prepared = nfl_model.prepare(games, plays, season, week, settings, known_passers)
    with held_out.Kept(LEAGUE) as known:
        trained = nfl_model.train(prepared, known, progress)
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
    games: pd.DataFrame, plays: pl.DataFrame, season: int, week: int, settings: NflTraining, record: training.Record,
    known_passers: quarterbacks.Known | None = None, chosen: dict[str, tuple] | None = None,
) -> NflWeek:
    """Predict with a saved model. Team inputs are fresh, worked out the way the model learned them."""
    if not training.may_predict(record, season, week, training.games_from(games, season, week)):
        raise ValueError("This model has already seen results from this week.")
    prepared = nfl_model.prepare(games, plays, season, week, record.settings_of(LEAGUE), known_passers, chosen=chosen)
    trained = training.load_model(LEAGUE, record)
    return NflWeek(
        forecast=nfl_model.predict(prepared, trained),
        record=record,
        changes=[
            *([] if trained.adjusted or known_passers is None else [OLD_METHOD]),
            *training.out_of_date(LEAGUE, record, settings, training.known_results(prepared.results())),
        ],
        stats_through=_through(prepared),
    )


def rank(
    games: pd.DataFrame, plays: pl.DataFrame, season: int, week: int, record: training.Record,
    known_passers: quarterbacks.Known | None = None,
) -> rankings.Ranked:
    """The teams in a saved model's order entering a week it hasn't seen."""
    if not training.may_predict(record, season, week, training.games_from(games, season, week)):
        raise ValueError("This model has already seen results from this week.")
    trained = training.load_model(LEAGUE, record)
    known = known_passers if trained.adjusted else None
    return rankings.nfl_ranked(games, plays, season, week, record.settings_of(LEAGUE), trained.model, known)
