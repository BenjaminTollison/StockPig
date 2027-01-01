"""The college week behind every college page: fresh data, last trained model.

No page code here.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import time

import pandas as pd

import held_out
import predictor_core_gpu as predictor
import rankings
import survival_plan
import training
from training import CollegeTraining

LEAGUE = "college"


@dataclass
class CollegeWeek:
    # Every SEC game from this week on, played or not, with expected scores.
    games: pd.DataFrame
    # This week's games in detail, with each team's inputs.
    matchups: pd.DataFrame
    # Held-out errors and accuracy, without the forest.
    bundle: predictor.ModelBundle
    importance: pd.DataFrame
    average_points: float
    learned_from: str
    record: training.Record
    # What changed since the model was trained; empty when it is up to date.
    changes: list[str]
    # The newest week in the teams' inputs.
    stats_through: str
    seconds: dict[str, float]
    # The 16 SEC teams in the model's order.
    ranked: rankings.Ranked


def first_season(settings: CollegeTraining, season: int) -> int:
    """Training always has at least the season before."""
    return min(settings.first_season, int(season) - 1)


def _rows(data: predictor.CollegeData, season: int, week: int, settings: CollegeTraining) -> pd.DataFrame:
    return predictor.build_historical_training_rows(
        data, first_season(settings, season), season, week, settings.lookback_games
    )


def _results(data: predictor.CollegeData, rows: pd.DataFrame) -> dict[str, str]:
    games = data.schedule[data.schedule["game_id"].isin(rows["game_id"])]
    return training.known_results(games.rename(columns={"home_score": "home", "away_score": "away"}))


def _week_of(row) -> str:
    return f"{int(row['season'])} Week {int(row['week'])}"


def train(
    data: predictor.CollegeData, season: int, week: int, settings: CollegeTraining,
    previous: training.Record | None = None, progress=None,
) -> training.Record:
    """Train for this week and save the model. Only the Train button calls this."""
    start = time.perf_counter()
    rows = _rows(data, season, week, settings)
    with held_out.Kept(LEAGUE) as known:
        bundle = predictor.train_and_validate_model(rows, known, progress)
    return training.save_model(
        LEAGUE, season, week, settings,
        {
            "bundle": bundle, "average_points": float(rows["actual_points"].mean()),
            "learned_from": _week_of(rows.iloc[0]),
        },
        previous=previous, seconds=time.perf_counter() - start, rows=len(rows), through=_week_of(rows.iloc[-1]),
        accuracy={
            "MAE": bundle.mae, "RMSE": bundle.rmse, "R²": bundle.r2,
            "Games": int(bundle.validation_results.query("shown")["game_id"].nunique()),
        },
        results=_results(data, rows),
    )


def make(
    data: predictor.CollegeData, season: int, week: int, settings: CollegeTraining, record: training.Record
) -> CollegeWeek:
    """Predict with a saved model. Team inputs are fresh, worked out the way the model learned them."""
    season, week = int(season), int(week)
    if not training.may_predict(record, season, week, training.games_from(data.schedule, season, week)):
        raise ValueError("This model has already seen results from this week.")
    clock = time.perf_counter()
    saved = training.load_model(LEAGUE, record)
    bundle, lookback = saved["bundle"], record.settings_of(LEAGUE).lookback_games
    loaded = time.perf_counter()
    ratings = predictor.Ratings(data.schedule, season, week)
    last_week = int(data.schedule.loc[data.schedule["season"] == season, "week"].max())
    games = survival_plan.predict_remaining_games(
        data.context, ratings, data.schedule, bundle.model, season, week, last_week, lookback
    )
    matchups = predictor.add_current_predictions(
        predictor.get_sec_week_games(data.schedule, season, week), data.context, ratings, bundle.model,
        season=season, week=week, lookback_games=lookback,
    )
    done = time.perf_counter()
    rows = _rows(data, season, week, settings)
    return CollegeWeek(
        games=games, matchups=matchups,
        bundle=replace(bundle, model=None),
        importance=pd.DataFrame({
            "Feature": predictor.FEATURE_COLUMNS, "Importance": bundle.model.feature_importances_,
        }).sort_values("Importance", ascending=False).reset_index(drop=True),
        average_points=saved["average_points"],
        learned_from=saved["learned_from"],
        record=record,
        changes=training.out_of_date(LEAGUE, record, settings, _results(data, rows)),
        stats_through=_week_of(rows.iloc[-1]),
        seconds={
            "Train and test the model (when trained)": record.seconds,
            "Load the saved model": loaded - clock,
            "Predict the remaining games": done - loaded,
        },
        ranked=survival_plan.teams_ranked(data.context, ratings, season, week, lookback, bundle.model),
    )


def group_errors(record: training.Record, groups: dict[str, list[int]]) -> pd.DataFrame:
    """How well a saved model's method did on past games of each group of teams."""
    return rankings.group_errors(training.load_model(LEAGUE, record)["bundle"].validation_results, groups)


def rank(data: predictor.CollegeData, season: int, week: int, record: training.Record, teams=survival_plan.SEC_TEAMS) -> rankings.Ranked:
    """Top-division teams, the SEC's unless others are given, in a saved model's order entering a week it hasn't seen."""
    if not training.may_predict(record, season, week, training.games_from(data.schedule, season, week)):
        raise ValueError("This model has already seen results from this week.")
    forest = training.load_model(LEAGUE, record)["bundle"].model
    ratings = predictor.Ratings(data.schedule, season, week)
    return survival_plan.teams_ranked(data.context, ratings, season, week, record.settings_of(LEAGUE).lookback_games, forest, teams)
