"""The NFL week behind both NFL pages and the phone data file: fresh data, last trained model.

No page code here.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import time

import joblib
import pandas as pd
import polars as pl

import nfl_data
import nfl_model
import training
from training import NflTraining

log = logging.getLogger(__name__)

LEAGUE = "nfl"
# Past weeks' held-out predictions, about 60 for one season and set of settings.
KEEP_WEEKS = 600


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


def _known_weeks() -> dict:
    """Held-out predictions from earlier training. They can always be worked out again."""
    try:
        return joblib.load(training.MODELS_DIR / LEAGUE / "held_out.weeks")
    except FileNotFoundError:
        return {}
    except Exception as error:  # A damaged pickle can raise nearly anything.
        log.warning("Ignoring the unreadable held-out predictions (%s).", error)
        return {}


def _keep_weeks(known: dict) -> None:
    path = training.MODELS_DIR / LEAGUE / "held_out.weeks"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".new")
    joblib.dump(dict(list(known.items())[-KEEP_WEEKS:]), temporary)
    temporary.replace(path)


def train(
    games: pd.DataFrame, plays: pl.DataFrame, season: int, week: int, settings: NflTraining,
    previous: training.Record | None = None, progress=None,
) -> training.Record:
    """Train for this week and save the model. Only the Train button calls this."""
    start = time.perf_counter()
    prepared = nfl_model.prepare(games, plays, season, week, settings)
    known = _known_weeks()
    had = len(known)
    try:
        trained = nfl_model.train(prepared, known, progress)
    finally:
        # Also when stopped partway: the finished weeks needn't be done again.
        if len(known) > had:
            _keep_weeks(known)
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
