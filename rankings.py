"""Teams ranked by the scores the trained model predicts between them, beside their actual standing.

The model predicts every pair of teams at both venues, from each team's numbers entering the
week. No page code, no training and no downloads.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import nfl_model
from training import NflTraining

# Which way is better, for the table that explains a team. How often a team passes and how many plays
# it runs aren't listed: neither way is better. The forest reads them all the same.
NFL_OFFENCE = {
    "off_epa": "higher", "off_pass_epa": "higher", "off_rush_epa": "higher", "off_success": "higher",
    "off_turnovers": "lower", "off_points": "higher", "attack": "higher",
}
NFL_DEFENCE = {
    "def_epa": "lower", "def_pass_epa": "lower", "def_rush_epa": "lower", "def_success": "lower",
    "def_sacks": "higher", "def_turnovers": "higher", "def_points": "lower", "defence": "higher",
}
SEC_OFFENCE = {
    "off_epa_per_play": "higher", "off_pass_epa_per_play": "higher", "off_rush_epa_per_play": "higher",
    "off_success_rate": "higher", "off_turnover_rate": "lower", "off_points_per_game": "higher",
}
SEC_DEFENCE = {
    "def_epa_allowed_per_play": "lower", "def_pass_epa_allowed_per_play": "lower",
    "def_rush_epa_allowed_per_play": "lower", "def_success_rate_allowed": "lower", "def_sack_rate": "higher",
    "def_turnover_forced_rate": "higher", "def_points_allowed_per_game": "lower",
}


# =============================================================================
# The model's order
# =============================================================================

@dataclass
class Ranked:
    # One row per team, from order_teams().
    table: pd.DataFrame
    # Points each team (row) is predicted to score on each opponent (column), averaged over both venues.
    points: pd.DataFrame
    # Each team's own numbers with their ranks and percentiles, from describe().
    inputs: pd.DataFrame


def order_teams(points: pd.DataFrame) -> pd.DataFrame:
    """The model's order: predicted points scored and allowed, averaged over every opponent."""
    value = points.to_numpy(float).copy()
    np.fill_diagonal(value, np.nan)
    table = pd.DataFrame({
        "scored": np.nanmean(value, axis=1), "allowed": np.nanmean(value, axis=0),
        # Comparisons with the empty diagonal are never true.
        "beats": (value.round(9) > value.T.round(9)).sum(axis=1),
    }, index=points.index)
    table["margin"] = table["scored"] - table["allowed"]
    for place, column, higher in (("offence_rank", "scored", True), ("defence_rank", "allowed", False), ("rank", "margin", True)):
        # Rounded first, so that equal averages share a place whatever their last digit.
        table[place] = table[column].round(9).rank(ascending=not higher, method="min").astype(int)
    return table


def describe(values: pd.DataFrame, offence: dict[str, str], defence: dict[str, str]) -> pd.DataFrame:
    """Each input with its "_percentile" and "_rank" among the teams. 100 is best and 1 is first."""
    out = values.copy()
    for name, better in {**offence, **defence}.items():
        out[name + "_percentile"] = 100 * values[name].rank(pct=True, ascending=better == "higher")
        out[name + "_rank"] = values[name].rank(ascending=better == "lower", method="min")
    return out


def nfl_ranked(games: pd.DataFrame, plays, season: int, week: int, settings: NflTraining, forest, known=None) -> Ranked:
    """Every pairing at both homes, added to the week as unplayed games so the model's own code reads them.

    With ``known`` (quarterbacks.Known), each team plays with its usual starter.
    """
    this = games[games["season"] == int(season)]
    teams = sorted({nfl_model.MOVED.get(team, team) for team in set(this["home_team"]) | set(this["away_team"])})
    pairs = pd.DataFrame([
        {"game_id": f"pair_{home}_{away}", "season": int(season), "week": int(week), "home_team": home, "away_team": away, "location": "Home"}
        for home in teams for away in teams if home != away
    ])
    prepared = nfl_model.prepare(
        pd.concat([games, pairs], ignore_index=True), plays, season, week, settings, known, usual=frozenset(pairs["game_id"])
    )
    asked = prepared.rows["game_id"].isin(set(pairs["game_id"])).to_numpy()
    x = prepared.x[asked]
    if np.isnan(x).any():
        raise ValueError("Some teams have too few earlier games to be ranked.")
    found = prepared.rows.loc[asked, ["team", "opponent"]].assign(points=np.maximum(forest.predict(x) + prepared.more.loc[asked, "points"].to_numpy(), 0))
    points = found.groupby(["team", "opponent"])["points"].mean().unstack()
    return Ranked(order_teams(points), points, describe(prepared.team_stats.loc[points.index], NFL_OFFENCE, NFL_DEFENCE))


# =============================================================================
# College groups
# =============================================================================

ALL = "All top-division teams"
# With fewer teams a conference has no ranking of its own.
MIN_GROUP = 6
INDEPENDENT = "FBS Independents"


def college_teams(schedule: pd.DataFrame, season: int) -> pd.DataFrame:
    """A season's top-division teams by id, with the "name" and "conference" its schedule gives them."""
    games = schedule[schedule["season"] == int(season)]
    sides = pd.concat([
        games.loc[games[side + "_fbs"], [side + "_id", side + "_team", side + "_conference"]].set_axis(["id", "name", "conference"], axis=1)
        for side in ("home", "away")
    ])
    return sides[sides["id"] > 0].astype({"id": int}).drop_duplicates("id").set_index("id").sort_index()


def college_groups(teams: pd.DataFrame) -> dict[str, list[int]]:
    """What can be ranked: every top-division team, then the conferences by name. Independents have no standings to compare with."""
    members = {name: list(found.index) for name, found in teams.groupby("conference") if name.strip() and name != INDEPENDENT}
    return {ALL: list(teams.index), **{name: found for name, found in sorted(members.items()) if len(found) >= MIN_GROUP}}


def group_errors(tested: pd.DataFrame, groups: dict[str, list[int]]) -> pd.DataFrame:
    """How far off held-out predictions were, in points per team, in games of each group's teams. ``tested`` is a bundle's validation_results."""
    off = (tested["actual_points"] - tested["predicted_points"]).abs()
    own = {name: tested["team_id"].isin(teams) | tested["opponent_id"].isin(teams) for name, teams in groups.items()}
    return pd.DataFrame({
        "games": {name: tested.loc[mine, "game_id"].nunique() for name, mine in own.items()},
        "error": {name: off[mine].mean() for name, mine in own.items()},
    })


# =============================================================================
# The actual order
# =============================================================================

def standings(results: pd.DataFrame, teams: list) -> pd.DataFrame:
    """Records and places from finished games: home, away, home_score, away_score.

    A tie counts as half a win. Teams with the same win percentage share a place, because
    the leagues' own tie-breakers aren't applied.
    """
    margin = results["home_score"].to_numpy(float) - results["away_score"].to_numpy(float)
    sides = pd.DataFrame({
        "team": np.r_[results["home"].to_numpy(object), results["away"].to_numpy(object)], "margin": np.r_[margin, -margin],
    })
    found = sides.groupby("team")["margin"].agg(
        wins=lambda m: (m > 0).sum(), losses=lambda m: (m < 0).sum(), ties=lambda m: (m == 0).sum(),
    ).reindex(teams, fill_value=0).astype(int)
    played = found["wins"] + found["losses"] + found["ties"]
    found["win_share"] = ((found["wins"] + found["ties"] / 2) / played.where(played > 0)).astype(float)
    found["record"] = [
        f"{w}-{l}" + (f"-{t}" if t else "") for w, l, t in zip(found["wins"], found["losses"], found["ties"])
    ]
    found["place"] = found["win_share"].rank(ascending=False, method="min")
    return found


def nfl_standings(games: pd.DataFrame, season: int, week: int) -> pd.DataFrame:
    """The regular season entering a week."""
    last = 18 if int(season) >= 2021 else 17
    done = games[(games["season"] == int(season)) & (games["week"] < int(week)) & (games["week"] <= last)]
    done = done.dropna(subset=["home_score", "away_score"])
    results = pd.DataFrame({
        "home": done["home_team"].replace(nfl_model.MOVED), "away": done["away_team"].replace(nfl_model.MOVED),
        "home_score": done["home_score"], "away_score": done["away_score"],
    })
    return standings(results, list(nfl_model.TEAMS))


def order_of(ranks: dict, teams: list) -> pd.Series:
    """National ranks turned into the order among these teams. Missing means unranked."""
    return pd.Series({team: ranks.get(team, np.nan) for team in teams}, dtype=float).rank(method="min")


def agreement(model: pd.Series, actual: pd.Series) -> float | None:
    """Spearman's rank correlation over the teams with both ranks, or None if there is no order to compare."""
    both = pd.DataFrame({"model": model, "actual": actual}).dropna()
    ranked = both.rank()
    if len(both) < 3 or ranked["model"].nunique() < 2 or ranked["actual"].nunique() < 2:
        return None
    return float(ranked["model"].corr(ranked["actual"]))
