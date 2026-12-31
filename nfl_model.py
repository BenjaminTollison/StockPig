"""NFL score predictions from play-by-play, using only games before the chosen week.

Each team's points are predicted from its own recent offence, the opponent's recent
defence, home field, and opponent-adjusted ratings, with a ridge regression. In
walk-forward tests that did as well as or better than the random forest the college
pages use, and it is quick enough to refit for every past week. Those week-by-week
refits give the honest errors behind the win chances and score ranges.

No page code and no downloads here: see nfl_data.py and pages/nfl_scores.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time

import numpy as np
import pandas as pd
import polars as pl

import blood_stats
import score_outcomes

# Chosen by walk-forward error on 2023-2025. An earlier, rougher comparison (ridge against
# random forest, and how many games to look back) also included 2026. Most alternatives
# were within 0.05 points of each other, so none of these values is critical.
TRAIN_SEASONS = 3            # earlier seasons each fit learns from, plus the season so far
TEST_SEASONS = 2             # earlier seasons with held-out predictions, plus the season so far
HISTORY_GAMES = 24           # most games behind a team's recent form
HALF_LIFE_GAMES = 6.0        # a game counts half as much as one this many games later
MIN_HISTORY_GAMES = 4
RIDGE_PENALTY = 300.0
RATING_PENALTY = 4.0
RATING_HALF_LIFE_WEEKS = 10.0
LAST_WEEK = 22               # the Super Bowl
FIRST_SEASON = 2010

TEAMS = {
    "ARI": "Arizona Cardinals", "ATL": "Atlanta Falcons", "BAL": "Baltimore Ravens",
    "BUF": "Buffalo Bills", "CAR": "Carolina Panthers", "CHI": "Chicago Bears",
    "CIN": "Cincinnati Bengals", "CLE": "Cleveland Browns", "DAL": "Dallas Cowboys",
    "DEN": "Denver Broncos", "DET": "Detroit Lions", "GB": "Green Bay Packers",
    "HOU": "Houston Texans", "IND": "Indianapolis Colts", "JAX": "Jacksonville Jaguars",
    "KC": "Kansas City Chiefs", "LA": "Los Angeles Rams", "LAC": "Los Angeles Chargers",
    "LV": "Las Vegas Raiders", "MIA": "Miami Dolphins", "MIN": "Minnesota Vikings",
    "NE": "New England Patriots", "NO": "New Orleans Saints", "NYG": "New York Giants",
    "NYJ": "New York Jets", "PHI": "Philadelphia Eagles", "PIT": "Pittsburgh Steelers",
    "SEA": "Seattle Seahawks", "SF": "San Francisco 49ers", "TB": "Tampa Bay Buccaneers",
    "TEN": "Tennessee Titans", "WAS": "Washington Commanders",
}
# The schedule keeps a moved team's old abbreviation; the plays use today's.
MOVED = {"OAK": "LV", "SD": "LAC", "STL": "LA"}
ROUNDS = ["Wild Card", "Divisional", "Conference", "Super Bowl"]

FEATURES = {
    "home": "Playing at home",
    "off_epa": "Offence: expected points added per play",
    "off_pass_epa": "Offence: per pass play",
    "off_rush_epa": "Offence: per rush",
    "off_success": "Offence: share of plays that gained expected points",
    "off_pass_rate": "Offence: share of plays that were passes",
    "off_turnovers": "Offence: turnovers per play",
    "off_points": "Offence: points per game",
    "off_plays": "Offence: plays per game",
    "def_epa": "Opponent defence: expected points allowed per play",
    "def_pass_epa": "Opponent defence: per pass play",
    "def_rush_epa": "Opponent defence: per rush",
    "def_success": "Opponent defence: share of plays that gained expected points",
    "def_sacks": "Opponent defence: sacks per pass play",
    "def_turnovers": "Opponent defence: turnovers won per play",
    "def_points": "Opponent defence: points allowed per game",
    "rating": "Opponent-adjusted scoring rating (points)",
}
OFFENCE = [name for name in FEATURES if name.startswith("off_")]
DEFENCE = [name for name in FEATURES if name.startswith("def_")]
SUMS = ["plays", "epa", "passes", "pass_epa", "rushes", "rush_epa", "gained", "turnovers", "sacks"]


class Errors:
    """Held-out prediction errors, in the shape score_outcomes reads."""

    def __init__(self, tested: pd.DataFrame):
        self.paired_residuals = tested[["game_id", "home_residual", "away_residual"]]
        self.all_residuals = np.r_[tested["home_residual"], tested["away_residual"]]


@dataclass
class Forecast:
    season: int
    week: int
    # One row per game from the chosen week on.
    games: pd.DataFrame
    # Held-out errors behind the win chances and score ranges.
    errors: Errors
    # One row per held-out game: predictions, results and the betting line.
    tested: pd.DataFrame
    accuracy: pd.DataFrame
    calibration: pd.DataFrame
    range_held: float
    # Each team's inputs entering the chosen week, indexed by abbreviation.
    team_stats: pd.DataFrame
    effects: pd.DataFrame
    training: dict
    seconds: dict[str, float] = field(default_factory=dict)


def seasons_needed(season: int) -> list[int]:
    """Test seasons, the seasons their models learn from, and one for early form."""
    return list(range(int(season) - TEST_SEASONS - TRAIN_SEASONS - 1, int(season) + 1))


def default_week(games: pd.DataFrame, season: int) -> int:
    """The first week that still has a game to play, or the last week played."""
    listed = games[games["season"] == int(season)]
    if listed.empty:
        raise ValueError(f"No NFL schedule is available for {season}.")
    waiting = listed[listed["home_score"].isna()]
    return int(waiting["week"].min() if not waiting.empty else listed["week"].max())


def week_name(season: int, week: int) -> str:
    # The regular season grew from 17 weeks to 18 in 2021.
    playoff_round = int(week) - (19 if int(season) >= 2021 else 18)
    return ROUNDS[playoff_round] if playoff_round >= 0 else f"Week {int(week)}"


# =============================================================================
# Team inputs
# =============================================================================

def game_sums(plays: pl.DataFrame) -> pd.DataFrame:
    """Add up each offence's pass and rush plays, one row per game and team."""
    is_pass = pl.col("pass") == 1
    is_rush = pl.col("rush") == 1
    epa = pl.col("epa")
    return (
        plays.lazy()
        .filter(
            (is_pass | is_rush)
            & epa.is_not_null()
            & (pl.col("two_point_attempt").fill_null(0) == 0)
        )
        .group_by("game_id", "posteam")
        .agg(
            plays=pl.len(),
            epa=epa.sum(),
            passes=is_pass.sum(),
            pass_epa=epa.filter(is_pass).sum(),
            rushes=is_rush.sum(),
            rush_epa=epa.filter(is_rush).sum(),
            gained=(epa > 0).sum(),
            turnovers=(
                (pl.col("interception").fill_null(0) == 1)
                | (pl.col("fumble_lost").fill_null(0) == 1)
            ).sum(),
            sacks=(is_pass & (pl.col("sack") == 1)).sum(),
        )
        .sort("game_id", "posteam")
        .collect()
        .to_pandas()
        .set_index(["game_id", "posteam"])[SUMS]
        .astype(float)
    )


def _order(season, week):
    """Weeks in playing order across seasons."""
    return season * LAST_WEEK + week


def team_games(games: pd.DataFrame, sums: pd.DataFrame, season: int, week: int) -> pd.DataFrame:
    """Two rows per game, home then away. Results from the chosen week on are blank."""
    games = games[games["season"].between(seasons_needed(season)[0], int(season))]
    games = games.assign(
        home_team=games["home_team"].replace(MOVED),
        away_team=games["away_team"].replace(MOVED),
        order=_order(games["season"], games["week"]),
    ).sort_values(["order", "game_id"])
    unknown = games["order"] >= _order(int(season), int(week))

    sides = []
    for side, team, other in (("home", "home_team", "away_team"), ("away", "away_team", "home_team")):
        own, against = side + "_score", ("away" if side == "home" else "home") + "_score"
        sides.append(pd.DataFrame({
            "game_id": games["game_id"],
            "season": games["season"],
            "week": games["week"],
            "order": games["order"],
            "is_home": side == "home",
            "team": games[team],
            "opponent": games[other],
            "home": ((side == "home") & (games["location"] == "Home")).astype(float),
            "points": games[own].astype(float).mask(unknown),
            "allowed": games[against].astype(float).mask(unknown),
        }))
    rows = pd.concat(sides).sort_values(["order", "game_id", "is_home"], ascending=[True, True, False])
    rows = rows.reset_index(drop=True)

    for prefix, column in (("o_", "team"), ("d_", "opponent")):
        found = sums.reindex(pd.MultiIndex.from_frame(rows[["game_id", column]]))
        for name in SUMS:
            rows[prefix + name] = np.where(rows["points"].notna(), found[name].to_numpy(), np.nan)
    return rows


def _rates(sums: np.ndarray, offence: bool) -> list[np.ndarray]:
    plays, epa, passes, pass_epa, rushes, rush_epa, gained, turnovers, sacks = sums.T
    passes_or_one, rushes_or_one = np.maximum(passes, 1e-9), np.maximum(rushes, 1e-9)
    return [
        epa / plays,
        pass_epa / passes_or_one,
        rush_epa / rushes_or_one,
        gained / plays,
        passes / plays if offence else sacks / passes_or_one,
        turnovers / plays,
    ]


def _past_average(team, known, played, weights, minimum: int) -> np.ndarray:
    """Weighted averages of each row's team's earlier games, ``weights`` starting at the newest.

    Rows are in playing order. NaN where a team has fewer than ``minimum`` earlier games.
    """
    # The extra row at the end is an empty game.
    empty, length = len(team), len(weights)
    padded = np.vstack([np.where(known[:, None], played, 0.0), np.zeros(played.shape[1])])
    recent = np.full((empty, length), empty)
    for number in np.unique(team):
        indexes = np.flatnonzero(team == number)
        games = np.r_[indexes[known[indexes]], empty]
        before = np.cumsum(known[indexes]) - known[indexes]
        back = before[:, None] - 1 - np.arange(length)
        recent[indexes] = np.where(back >= 0, games[np.maximum(back, 0)], empty)
    there = recent < empty
    enough = there.sum(axis=1) >= minimum
    share = (there * weights)[enough]
    out = np.full(played.shape, np.nan)
    out[enough] = np.einsum("rg,rgc->rc", share / share.sum(axis=1, keepdims=True), padded[recent[enough]])
    return out


def recent_form(rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Each row's own offence and own defence before that game, newest games counting most."""
    columns = [side + name for side in ("o_", "d_") for name in SUMS] + ["points", "allowed"]
    average = (blood_stats.form if blood_stats.available() else _past_average)(
        np.unique(rows["team"].to_numpy(str), return_inverse=True)[1],
        rows[["points", "o_plays", "d_plays"]].notna().all(axis=1).to_numpy(),
        rows[columns].to_numpy(float),
        0.5 ** (np.arange(HISTORY_GAMES) / HALF_LIFE_GAMES),
        MIN_HISTORY_GAMES,
    )
    mine, theirs = average[:, :len(SUMS)], average[:, len(SUMS):2 * len(SUMS)]
    return (
        np.column_stack([*_rates(mine, True), average[:, -2], mine[:, 0]]),
        np.column_stack([*_rates(theirs, False), average[:, -1]]),
    )


def _weekly_ratings(order, home, team, opponent, points, teams: int, target: int, penalty: float, half_life: float):
    n, size = len(order), 2 + 2 * teams
    # Each row's four non-zero columns: average, home field, attack, opponent's defence.
    columns = np.column_stack([np.zeros(n, int), np.ones(n, int), 2 + team, 2 + teams + opponent])
    values = np.ones((n, 4))
    values[:, 1] = home
    pull = np.diag(np.r_[0.0, 1.0, np.full(size - 2, penalty)])
    # Everything from the target week on is rated as of the target week.
    asof = np.minimum(order, target)
    ratings, solution = np.full(n, np.nan), np.zeros(size)
    # The weighted sums behind the fit fade by a constant factor each week, so each week
    # only adds its own games.
    square, side, known, before = np.zeros((size, size)), np.zeros(size), 0, None
    for week in np.unique(asof):
        if before is not None:
            fresh = np.flatnonzero((asof == before) & ~np.isnan(points))
            fade = 0.5 ** ((week - before) / half_life)
            at, x = columns[fresh], values[fresh]
            np.add.at(square, (at[:, :, None], at[:, None, :]), x[:, :, None] * x[:, None, :])
            np.add.at(side, at, x * points[fresh, None])
            square *= fade
            side *= fade
            known += len(fresh)
        before = week
        if known >= 2 * teams:
            solution = np.linalg.solve(square + pull, side)
            now = asof == week
            ratings[now] = (values[now] * solution[columns[now]]).sum(axis=1)
    return ratings, solution


def scoring_ratings(rows: pd.DataFrame, target: int) -> tuple[np.ndarray, pd.DataFrame]:
    """Points each row's team would be expected to score, from results alone.

    Before every week, fit points = average + home field + team's attack +
    opponent's defence to earlier games, with recent weeks counting most.
    Also returns the attack and defence ratings entering the target week.
    """
    teams = np.unique(np.r_[rows["team"].to_numpy(str), rows["opponent"].to_numpy(str)])
    ratings, solution = (blood_stats.ratings if blood_stats.available() else _weekly_ratings)(
        rows["order"].to_numpy(), rows["home"].to_numpy(float),
        np.searchsorted(teams, rows["team"].to_numpy(str)),
        np.searchsorted(teams, rows["opponent"].to_numpy(str)),
        rows["points"].to_numpy(float), len(teams), target, RATING_PENALTY, RATING_HALF_LIFE_WEEKS,
    )
    # Positive is better for both: points scored, and points kept off the board.
    table = pd.DataFrame(
        {"attack": solution[2:2 + len(teams)], "defence": -solution[2 + len(teams):]}, index=teams
    )
    return ratings, table


def build_inputs(rows: pd.DataFrame, target: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The model's inputs for every row, and each team's own numbers entering the target week."""
    offence, defence = recent_form(rows)
    ratings, table = scoring_ratings(rows, target)
    # Rows alternate home, away: the opponent's row is the neighbour.
    neighbour = np.arange(len(rows)) ^ 1
    inputs = pd.DataFrame(
        np.column_stack([rows["home"], offence, defence[neighbour], ratings]),
        columns=list(FEATURES),
    )
    own = pd.DataFrame(np.column_stack([offence, defence]), columns=OFFENCE + DEFENCE)
    own["team"] = rows["team"]
    entering = own[rows["order"].to_numpy() >= target].dropna().drop_duplicates("team")
    return inputs, entering.set_index("team").join(table).sort_index()


# =============================================================================
# Model
# =============================================================================

@dataclass
class Ridge:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    average: float

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray) -> Ridge:
        mean, scale = x.mean(axis=0), x.std(axis=0)
        scale = np.where(scale > 0, scale, 1.0)
        z = (x - mean) / scale
        average = float(y.mean())
        weights = np.linalg.solve(
            z.T @ z + RIDGE_PENALTY * np.eye(x.shape[1]), z.T @ (y - average)
        )
        return cls(mean, scale, weights, average)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.maximum(self.average + ((x - self.mean) / self.scale) @ self.weights, 0.0)


def _learn_from(rows: pd.DataFrame, usable: np.ndarray, season: int, order: int) -> np.ndarray:
    return usable & (rows["order"] < order).to_numpy() & (rows["season"] >= season - TRAIN_SEASONS).to_numpy()


def walk_forward(rows: pd.DataFrame, x: np.ndarray, season: int) -> tuple[np.ndarray, np.ndarray]:
    """Predict every past week from only the weeks before it; also the plain average."""
    points = rows["points"].to_numpy(float)
    ready = ~np.isnan(x).any(axis=1)
    usable = ready & ~np.isnan(points)
    predicted = np.full(len(rows), np.nan)
    average = np.full(len(rows), np.nan)
    tested = usable & (rows["season"] >= season - TEST_SEASONS).to_numpy()
    for (year, _), indexes in rows[tested].groupby(["season", "week"]).groups.items():
        past = _learn_from(rows, usable, year, rows["order"][indexes[0]])
        predicted[indexes] = Ridge.fit(x[past], points[past]).predict(x[indexes])
        average[indexes] = points[past].mean()
    return predicted, average


# =============================================================================
# Forecast
# =============================================================================

def _accuracy(tested: pd.DataFrame) -> pd.DataFrame:
    """The model beside two yardsticks, all on the same held-out games."""
    lined = tested.dropna(subset=["line_home", "line_away"])
    actual = np.r_[lined["home_score"], lined["away_score"]].astype(float)
    margin = (lined["home_score"] - lined["away_score"]).to_numpy(float)
    spread = ((actual - actual.mean()) ** 2).mean()
    out = []
    for name, column in (("This model", "expected"), ("Betting line", "line"), ("League average", "average")):
        home, away = lined[column + "_home"].to_numpy(float), lined[column + "_away"].to_numpy(float)
        error = actual - np.r_[home, away]
        decided = margin != 0
        picks = home != away
        out.append({
            "Prediction": name,
            "MAE": np.abs(error).mean(),
            "RMSE": np.sqrt((error ** 2).mean()),
            "R²": 1 - (error ** 2).mean() / spread,
            "Margin MAE": np.abs(margin - (home - away)).mean(),
            "Higher score won": (
                ((home > away) == (margin > 0))[decided & picks].mean()
                if (decided & picks).any() else np.nan
            ),
            "Games": len(lined),
        })
    return pd.DataFrame(out)


def accuracy_by_season(tested: pd.DataFrame) -> pd.DataFrame:
    """Average points off per team, season by season."""
    out = []
    for season, games in tested.groupby("season"):
        table = _accuracy(games).set_index("Prediction")
        out.append({
            "Season": str(season),
            **table["MAE"],
            "This model's higher score won": table.loc["This model", "Higher score won"],
            "Betting line's higher score won": table.loc["Betting line", "Higher score won"],
            "Games": int(table.loc["This model", "Games"]),
        })
    return pd.DataFrame(out)


def _chances(games: pd.DataFrame, tested: pd.DataFrame, past: np.ndarray) -> np.ndarray:
    """score_outcomes.chances_and_ranges from the first ``past`` held-out errors."""
    return (blood_stats.chances if blood_stats.available() else score_outcomes.chances_and_ranges)(
        games["expected_home"].to_numpy(float), games["expected_away"].to_numpy(float),
        tested["home_residual"].to_numpy(float), tested["away_residual"].to_numpy(float), past,
    )


def _reliability(tested: pd.DataFrame, minimum: int = 200) -> tuple[pd.DataFrame, float]:
    """How often teams given a certain chance won, and how often 80% ranges held.

    Each game is judged only with errors from weeks before it.
    """
    # Games are in playing order: how many came before each game's week.
    week = tested.groupby(["season", "week"], sort=True).ngroup().to_numpy()
    past = np.searchsorted(week, week)
    judged = tested[past >= minimum]
    if judged.empty:
        return pd.DataFrame(columns=["Home win chance", "Average chance", "Actually won", "Games"]), float("nan")
    found = _chances(judged, tested, past[past >= minimum])
    home, away = judged["home_score"].to_numpy(), judged["away_score"].to_numpy()
    chances, results = found[:, 0], (np.sign(home - away) + 1) / 2
    held = np.r_[
        (found[:, 2] <= home) & (home <= found[:, 3]), (found[:, 4] <= away) & (away <= found[:, 5])
    ]
    edges = [0.0, 0.35, 0.5, 0.65, 1.0]
    out = []
    for low, high in zip(edges, edges[1:]):
        inside = (chances >= low) & ((chances < high) | (high == 1.0))
        if inside.any():
            out.append({
                "Home win chance": f"{low:.0%} to {high:.0%}",
                "Average chance": chances[inside].mean(),
                "Actually won": results[inside].mean(),
                "Games": int(inside.sum()),
            })
    return pd.DataFrame(out), float(np.mean(held))


def _wide(rows: pd.DataFrame, **columns: np.ndarray) -> pd.DataFrame:
    """Home and away rows side by side, one row per game."""
    home, away = rows.iloc[0::2], rows.iloc[1::2]
    out = home[["game_id", "season", "week"]].reset_index(drop=True)
    out["home"], out["away"] = home["team"].to_numpy(), away["team"].to_numpy()
    for name, values in columns.items():
        out[name + "_home"], out[name + "_away"] = values[0::2], values[1::2]
    return out


def forecast(games: pd.DataFrame, plays: pl.DataFrame, season: int, week: int) -> Forecast:
    """Predict every listed game from ``week`` to the end of ``season``."""
    season, week = int(season), int(week)
    target = _order(season, week)
    seconds: dict[str, float] = {}
    clock = time.perf_counter()

    def lap(name: str) -> None:
        nonlocal clock
        now = time.perf_counter()
        seconds[name] = now - clock
        clock = now

    sums = game_sums(plays)
    rows = team_games(games, sums, season, week)
    lap("Add up plays by game")
    inputs, team_stats = build_inputs(rows, target)
    x = inputs.to_numpy(float)
    lap("Team form and ratings")

    points = rows["points"].to_numpy(float)
    usable = ~np.isnan(x).any(axis=1) & ~np.isnan(points)
    learn = _learn_from(rows, usable, season, target)
    if learn.sum() < 200:
        raise ValueError(f"There isn't enough NFL history before {season} {week_name(season, week)}.")
    model = Ridge.fit(x[learn], points[learn])
    lap("Fit the model")
    predicted, average = walk_forward(rows, x, season)
    lap("Refit for every past week")

    details = games.set_index("game_id")
    past = _wide(rows, expected=predicted, average=average).dropna().reset_index(drop=True)
    about = details.loc[past["game_id"]]
    past["home_score"] = about["home_score"].to_numpy(float)
    past["away_score"] = about["away_score"].to_numpy(float)
    spread, total = about["spread_line"].to_numpy(float), about["total_line"].to_numpy(float)
    past["line_home"], past["line_away"] = (total + spread) / 2, (total - spread) / 2
    past["home_residual"] = past["home_score"] - past["expected_home"]
    past["away_residual"] = past["away_score"] - past["expected_away"]
    errors = Errors(past)
    if len(past) < score_outcomes.MIN_PAIRED_GAMES:
        raise ValueError(f"There aren't enough tested games before {season} {week_name(season, week)}.")

    ahead = (rows["order"] >= target).to_numpy() & ~np.isnan(x).any(axis=1)
    ahead &= ahead[np.arange(len(rows)) ^ 1]
    coming = _wide(rows[ahead], expected=model.predict(x[ahead]))
    about = details.loc[coming["game_id"]]
    for name in ("gameday", "gametime", "location", "stadium", "home_score", "away_score", "spread_line", "total_line"):
        coming[name] = about[name].to_numpy()
    # Equal scores go to overtime, which almost always settles it: they are split.
    coming[["home_win", "away_win", "home_low", "home_high", "away_low", "away_high"]] = (
        _chances(coming, past, np.full(len(coming), len(past)))
    )
    lap("Win chances and score ranges")
    calibration, held = _reliability(past)
    lap("Check past win chances")

    return Forecast(
        season=season,
        week=week,
        games=coming,
        errors=errors,
        tested=past,
        accuracy=_accuracy(past),
        calibration=calibration,
        range_held=held,
        team_stats=team_stats,
        effects=pd.DataFrame({
            "Input": list(FEATURES.values()),
            "Points per typical change": model.weights,
            "Average": model.mean,
            "Typical change": model.scale,
        }),
        training={
            "scores": int(learn.sum()),
            "from": rows.loc[learn, ["season", "week"]].iloc[0].tolist(),
            "to": rows.loc[learn, ["season", "week"]].iloc[-1].tolist(),
            "average_points": model.average,
        },
        seconds=seconds,
    )


def pick_chances(games: pd.DataFrame) -> pd.DataFrame:
    """One row per team and game, in the shape pickem.optimize_plan reads."""
    sides = []
    for team, other, place in (("home", "away", "Home"), ("away", "home", "Away")):
        sides.append(pd.DataFrame({
            "week": games["week"].astype(int),
            "team_id": games[team],
            "team": games[team].map(TEAMS),
            "opponent": games[other].map(TEAMS),
            "location": np.where(games["location"] == "Neutral", "Neutral", place),
            "game_id": games["game_id"],
            "win_probability": games[team + "_win"],
            "expected_points": games["expected_" + team],
            "opponent_expected_points": games["expected_" + other],
        }))
    return (
        pd.concat(sides)
        .sort_values(["week", "win_probability", "team"], ascending=[True, False, True])
        .reset_index(drop=True)
    )
