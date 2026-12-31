"""Write the phone app's weekly data file: both leagues' predictions in one small JSON file.

    python phone_data.py week.json
    python phone_data.py week.json --college 2026 7     # replay an earlier week

The app works out plans, win chances and score ranges itself (blood/), so the file holds
expected scores and past errors, not results of the user's choices. If one league can't be
built, the file has the other one and the app keeps what it had.

This never trains. It uses the last model trained with the Train button in the desktop app,
and says so in the file.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import pickem
import training

# Raise this when a change would confuse apps already installed: they refuse newer versions.
VERSION = 1
EASTERN = ZoneInfo("America/New_York")
SCORE_MODEL_LABELS = {
    "is_home": "Playing at home",
    "off_epa_per_play": "Offence: expected points added per play",
    "off_pass_epa_per_play": "Offence: per pass play",
    "off_rush_epa_per_play": "Offence: per rush",
    "off_success_rate": "Offence: share of plays that gained expected points",
    "off_pass_rate": "Offence: share of plays that were passes",
    "off_turnover_rate": "Offence: turnovers per play",
    "off_points_per_game": "Offence: points per game",
    "off_plays_per_game": "Offence: plays per game",
    "def_epa_allowed_per_play": "Defence: expected points allowed per play",
    "def_pass_epa_allowed_per_play": "Defence: per pass play",
    "def_rush_epa_allowed_per_play": "Defence: per rush",
    "def_success_rate_allowed": "Defence: share of plays that gained expected points",
    "def_sack_rate": "Defence: sacks per pass play",
    "def_turnover_forced_rate": "Defence: turnovers won per play",
    "def_points_allowed_per_game": "Defence: points allowed per game",
}


def _number(value):
    return None if value is None or pd.isna(value) else float(value)


def _records(frame: pd.DataFrame) -> list[dict]:
    return [
        {key: _number(value) if isinstance(value, (float, np.floating)) else
         value.item() if isinstance(value, np.generic) else value for key, value in row.items()}
        for row in frame.to_dict("records")
    ]


def _final(home, away) -> list[float] | None:
    return None if pd.isna(home) or pd.isna(away) else [float(home), float(away)]


def _python_plan_ms(probabilities: pd.DataFrame, rules: pickem.Rules, week: int) -> float | None:
    """How long Python takes for the season plan the app makes with Blood."""
    times = []
    for _ in range(5):
        start = time.perf_counter()
        try:
            pickem.optimize_plan(probabilities, rules, week, rules.last_week, set())
        except ValueError:
            return None
        times.append(time.perf_counter() - start)
    return 1000 * sorted(times)[2]


def _model(league: str, season: int, week: int, schedule: pd.DataFrame) -> training.Record:
    record = training.find_model(league, season, week, training.load_settings(league), training.games_from(schedule, season, week))
    if record is None:
        raise LookupError(f"no model has been trained for {season} week {week}; press Train in the desktop app")
    return record


def _training(league: str, made) -> dict:
    """Which model the numbers come from, in the words the desktop pages use."""
    return {
        "line": made.record.line(league), "trained_at": made.record.trained_at, "through": made.record.through,
        "stats_through": made.stats_through, "changes": made.changes, "settings": made.record.settings,
    }


# =============================================================================
# NFL
# =============================================================================

def _nfl_kickoff(day, clock) -> str | None:
    """Kickoffs are published in Eastern time; the file holds UTC."""
    if pd.isna(day):
        return None
    known = isinstance(clock, str) and ":" in clock
    local = datetime.fromisoformat(f"{day} {clock if known else '13:00'}").replace(tzinfo=EASTERN)
    return local.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")


def nfl(season: int | None = None, week: int | None = None) -> dict:
    import nfl_data
    import nfl_model
    import nfl_report

    schedule = nfl_data.load_games()
    replay = season is not None
    season = int(season or schedule["season"].max())
    week = int(week or nfl_model.default_week(schedule, season))
    record = _model("nfl", season, week, schedule)
    used = record.settings_of("nfl")
    made = nfl_report.make(
        schedule, nfl_report.load_plays(season, used), season, week, training.load_settings("nfl"), record
    )
    result = made.forecast

    kinds = schedule.set_index("game_id")["game_type"]
    games = [
        {
            "week": int(game.week), "game_id": game.game_id, "home": game.home, "away": game.away,
            "neutral": game.location == "Neutral", "regular": bool(kinds[game.game_id] == "REG"),
            "kickoff": _nfl_kickoff(game.gameday, game.gametime),
            "expected": [float(game.expected_home), float(game.expected_away)],
            # Points the home team is favoured by, and both teams' points together.
            "line": [_number(game.spread_line), _number(game.total_line)],
            "final": None if replay else _final(game.home_score, game.away_score),
        }
        for game in result.games.sort_values(["week", "gameday", "gametime", "game_id"]).itertuples()
    ]
    inputs = [name for name in nfl_model.FEATURES if name not in ("home", "rating")]
    listed = schedule[schedule["season"] == season]
    rules = pickem.load_rules("nfl")
    return {
        "season": season, "week": week, "replay": replay, "training": _training("nfl", made),
        "week_names": {str(w): nfl_model.week_name(season, w) for w in sorted(listed["week"].unique())},
        "last_plan_week": int(listed.loc[listed["game_type"] == "REG", "week"].max()),
        "rules": asdict(rules),
        "teams": [{"id": team, "name": name, "short": team} for team, name in sorted(nfl_model.TEAMS.items())],
        "games": games,
        "errors": result.errors.paired_residuals[["home_residual", "away_residual"]].to_numpy().tolist(),
        "accuracy": _records(result.accuracy),
        "by_season": _records(nfl_model.accuracy_by_season(result.tested)),
        "calibration": _records(result.calibration),
        "range_held": _number(result.range_held),
        "input_names": [
            *(nfl_model.FEATURES[name].replace("Opponent defence", "Defence") for name in inputs),
            "Rating: attack (points above average)", "Rating: defence (points saved)",
        ],
        "inputs": {
            team: [_number(value) for value in row]
            for team, row in zip(result.team_stats.index, result.team_stats[[*inputs, "attack", "defence"]].to_numpy())
        },
        "importance": [
            [row["Input"], float(row["Points per typical change"])] for _, row in result.effects.iterrows()
        ],
        "model": {
            "ridge_penalty": nfl_model.RIDGE_PENALTY, "history_games": used.history_games,
            "half_life_games": used.half_life_games, "scores": result.training["scores"],
            "from": f"{result.training['from'][0]} {nfl_model.week_name(*result.training['from'])}",
            "to": f"{result.training['to'][0]} {nfl_model.week_name(*result.training['to'])}",
            "average_points": result.training["average_points"],
        },
        "published": nfl_data.published(),
        "seconds": result.seconds,
        "python_plan_ms": _python_plan_ms(
            nfl_model.pick_chances(result.games[result.games["game_id"].map(kinds) == "REG"]), rules, week
        ),
    }


# =============================================================================
# College (SEC)
# =============================================================================

def college(season: int | None = None, week: int | None = None) -> dict:
    import college_report
    import predictor_core_gpu as predictor
    import survival_plan
    import team_stats

    replay = season is not None
    season = int(season or predictor.DEFAULT_SEASON)
    settings = training.load_settings("college")
    schedule = predictor.load_schedule([season], predictor.normalize_schedule)
    week = int(predictor.get_default_week(schedule, season) if week is None else week)
    record = _model("college", season, week, schedule)
    lookback = record.settings_of("college").lookback_games
    start = time.perf_counter()
    first = min(college_report.first_season(used, season) for used in (settings, record.settings_of("college")))
    data = predictor.load_college_data(first, season)
    loaded = time.perf_counter()
    made = college_report.make(data, season, week, settings, record)
    bundle, predicted = made.bundle, made.games
    ranking_start = time.perf_counter()
    rankings = survival_plan.build_sec_rankings(data.context, season, week, settings.lookback_games)
    seconds = {
        "Load games and plays": loaded - start, **made.seconds, "Rank the SEC": time.perf_counter() - ranking_start,
    }
    listed = data.schedule[data.schedule["season"] == season]
    last_week = int(listed["week"].max())

    about = listed.drop_duplicates("game_id").set_index("game_id")
    games, others = [], {}
    for game in predicted.itertuples():
        info = about.loc[game.game_id]
        for team, name in ((game.home_id, game.home_team), (game.away_id, game.away_team)):
            if team not in survival_plan.SEC_TEAMS:
                others[str(team)] = name
        start = info["start_date"]
        done = bool(info["completed"]) and not replay
        games.append({
            "week": int(game.week), "game_id": str(game.game_id), "home": str(game.home_id), "away": str(game.away_id),
            "neutral": False, "regular": game.week <= pickem.DEFAULTS["college"].last_week,
            "kickoff": None if pd.isna(start) else pd.Timestamp(start).tz_convert("UTC").strftime("%Y-%m-%dT%H:%MZ"),
            "expected": [float(game.expected_home), float(game.expected_away)],
            "line": None,
            "final": _final(info["home_score"], info["away_score"]) if done else None,
        })
    games.sort(key=lambda game: (game["week"], game["kickoff"] or "", game["game_id"]))

    # The same held-out scores, guessed with the average of the games before them.
    held = bundle.validation_results
    actual = held["actual_points"].to_numpy(float)
    accuracy = []
    for name, guess in (("This model", held["predicted_points"].to_numpy(float)), ("League average", np.full(len(actual), made.baseline))):
        error = actual - guess
        accuracy.append({
            "Prediction": name, "MAE": float(np.abs(error).mean()), "RMSE": math.sqrt((error ** 2).mean()),
            "R²": float(1 - (error ** 2).sum() / ((actual - actual.mean()) ** 2).sum()),
            "Games": int(held["game_id"].nunique()),
        })

    stats = [name for name in predictor.FEATURE_COLUMNS if name != "is_home"]
    inputs = {}
    for team in survival_plan.SEC_TEAMS:
        numbers = {
            **team_stats.get_team_offense(data.context, team, season, week, lookback),
            **team_stats.get_team_defense(data.context, team, season, week, lookback),
        }
        inputs[str(team)] = [_number(numbers[name]) for name in stats]
    rules = pickem.load_rules("college")
    chances = survival_plan.win_probability_table(predicted[predicted["week"] <= rules.last_week], bundle)
    return {
        "season": season, "week": week, "replay": replay, "training": _training("college", made),
        "week_names": {str(w): f"Week {w}" for w in range(week, last_week + 1)},
        "last_plan_week": pickem.DEFAULTS["college"].last_week,
        "rules": asdict(rules),
        "teams": [
            {"id": str(team), "name": name, "short": short}
            for team, (name, short) in sorted(survival_plan.SEC_TEAMS.items())
        ],
        "others": others,
        "games": games,
        "errors": bundle.paired_residuals[["home_residual", "away_residual"]].to_numpy().tolist(),
        "all_errors": [] if len(bundle.paired_residuals) >= 20 else bundle.all_residuals.tolist(),
        "accuracy": accuracy,
        "rankings": _records(rankings),
        "input_names": [SCORE_MODEL_LABELS[name] for name in stats],
        "inputs": inputs,
        "importance": [
            [SCORE_MODEL_LABELS[name], float(value)]
            for name, value in zip(made.importance["Feature"], made.importance["Importance"])
        ],
        "model": {
            "lookback_games": lookback, "scores": record.rows, "from": made.learned_from, "to": record.through,
            "average_points": made.average_points,
        },
        "seconds": seconds,
        "python_plan_ms": _python_plan_ms(chances, rules, week) if week <= rules.last_week and len(chances) else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file", type=Path)
    for league in ("nfl", "college"):
        parser.add_argument(f"--{league}", type=int, nargs=2, metavar=("SEASON", "WEEK"), default=(None, None))
    wanted = parser.parse_args()

    data = {"version": VERSION, "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    for league, make in (("nfl", nfl), ("college", college)):
        try:
            data[league] = make(*getattr(wanted, league))
        except Exception as error:  # one league's trouble must not hold back the other
            data[league] = None
            print(f"{league}: not included ({type(error).__name__}: {error})", file=sys.stderr)
    if data["nfl"] is None and data["college"] is None:
        sys.exit("Neither league could be built, so nothing was written.")
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    temporary = wanted.file.with_name(wanted.file.name + ".new")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(wanted.file)
    parts = ", ".join(f"{name} {data[name]['season']} week {data[name]['week']}" for name in ("nfl", "college") if data[name])
    print(f"Wrote {wanted.file} ({len(text.encode()) / 1024:.0f} KB): {parts}")


if __name__ == "__main__":
    main()
