"""College team stats for the score model, added up once per game.

stat_processing.py defines each statistic and is the reference. Calling it re-reads a
team's plays for every row, which took about 14 seconds for a full history. Here the
plays are added up once per game and team, and a team's last N games are sums of those.
tests/test_team_stats.py checks that both give the same numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields

import numpy as np
import pandas as pd
import polars as pl

from stat_processing import DEFENSIVE_FEATURES, OFFENSIVE_FEATURES

SUMS = [
    "plays", "epa_known", "epa", "passes", "pass_epa_known", "pass_epa",
    "rushes", "rush_epa_known", "rush_epa", "gained", "turnovers", "sacks",
]


@dataclass
class TeamGames:
    """One team's completed games, oldest first."""

    order: np.ndarray            # season and week as one sortable number
    offence: np.ndarray          # one row of SUMS per game
    defence: np.ndarray
    scored: np.ndarray
    allowed: np.ndarray


@dataclass
class FeatureContext:
    teams: dict[int, TeamGames]
    offense_cache: dict[tuple[int, int, int, int], dict[str, float]] = field(default_factory=dict)
    defense_cache: dict[tuple[int, int, int, int], dict[str, float]] = field(default_factory=dict)


def _order(season, week):
    return season * 100 + week


def _add_up(plays: pl.LazyFrame, team: str) -> pl.LazyFrame:
    epa, is_pass, is_rush = pl.col("EPA"), pl.col("pass"), pl.col("rush")
    known = epa.is_not_null()
    return plays.filter(pl.col(team).is_not_null()).group_by("game_id", pl.col(team).alias("team")).agg(
        plays=pl.len(),
        epa_known=known.sum(),
        epa=epa.sum(),
        passes=is_pass.sum(),
        pass_epa_known=(is_pass & known).sum(),
        pass_epa=epa.filter(is_pass).sum(),
        rushes=is_rush.sum(),
        rush_epa_known=(is_rush & known).sum(),
        rush_epa=epa.filter(is_rush).sum(),
        gained=(epa > 0).sum(),
        turnovers=pl.col("turnover_vec").sum(),
        sacks=(is_pass & pl.col("sack")).sum(),
    )


def make_feature_context(pbp: pd.DataFrame) -> FeatureContext:
    """Add up every game. ``pbp`` comes from normalize_pbp_for_stats()."""
    columns = [
        "game_id", "season", "week", "homeTeamId", "awayTeamId", "homeScore", "awayScore",
        "status_type_completed", "pos_team", "def_pos_team", "EPA", "pass", "rush", "sack", "turnover_vec",
    ]
    frame = pl.from_pandas(
        pbp[columns + (["penalty_no_play"] if "penalty_no_play" in pbp.columns else [])], nan_to_null=True
    ).with_columns(
        # Ids arrive as whole numbers or, when any are missing, as floats.
        pl.col("homeTeamId", "awayTeamId", "pos_team", "def_pos_team").cast(pl.Int64)
    )
    games = (
        frame.group_by("game_id").agg(
            pl.col("season", "week", "homeTeamId", "awayTeamId").drop_nulls().first(),
            pl.col("homeScore", "awayScore").max(),
            pl.col("status_type_completed").fill_null(False).any().alias("finished"),
        )
        .filter(
            pl.col("finished") | (pl.col("homeScore").is_not_null() & pl.col("awayScore").is_not_null())
        )
        .drop_nulls(["season", "week", "homeTeamId", "awayTeamId"])
    )
    plays = frame.lazy().with_columns(pl.col("pass", "rush", "sack", "turnover_vec").fill_null(False))
    if "penalty_no_play" in frame.columns:
        plays = plays.filter(~pl.col("penalty_no_play").fill_null(False))
    plays = plays.filter(pl.col("pass") | pl.col("rush"))
    offence, defence = pl.collect_all([_add_up(plays, "pos_team"), _add_up(plays, "def_pos_team")])

    sides = pl.concat([
        games.select("game_id", "season", "week", pl.col(own).alias("team"),
                     pl.col(scored).alias("scored"), pl.col(allowed).alias("allowed"))
        for own, scored, allowed in (
            ("homeTeamId", "homeScore", "awayScore"), ("awayTeamId", "awayScore", "homeScore"),
        )
    ])
    sides = (
        sides.join(offence, on=["game_id", "team"], how="left")
        .join(defence, on=["game_id", "team"], how="left", suffix="_faced")
        .sort("team", "season", "week", "game_id")
    )
    ids = sides["team"].to_numpy()
    order = _order(sides["season"].to_numpy(), sides["week"].to_numpy())
    own = sides.select(pl.col(SUMS).fill_null(0)).to_numpy().astype(float)
    faced = sides.select(pl.col([name + "_faced" for name in SUMS]).fill_null(0)).to_numpy().astype(float)
    scored = sides["scored"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    allowed = sides["allowed"].cast(pl.Float64).fill_null(np.nan).to_numpy()

    teams, starts = np.unique(ids, return_index=True)
    return FeatureContext({
        int(team): TeamGames(order[a:b], own[a:b], faced[a:b], scored[a:b], allowed[a:b])
        for team, a, b in zip(teams, starts, [*starts[1:], len(ids)])
    })


def join_contexts(seasons: list[FeatureContext]) -> FeatureContext:
    """One context from contexts of separate seasons, given oldest first."""
    teams: dict[int, list[TeamGames]] = {}
    for season in seasons:
        for team, games in season.teams.items():
            teams.setdefault(team, []).append(games)
    return FeatureContext({
        team: TeamGames(*(np.concatenate([getattr(part, column.name) for part in parts]) for column in fields(TeamGames)))
        for team, parts in teams.items()
    })


def _recent(context: FeatureContext, team_id: int, season: int, week: int, lookback_games: int):
    """The team's games and which of them are the last ``lookback_games`` before the week."""
    if lookback_games <= 0:
        raise ValueError("lookback_games must be greater than 0")
    games = context.teams.get(int(team_id))
    if games is None:
        return None, None
    end = int(np.searchsorted(games.order, _order(int(season), int(week)), side="left"))
    return games, slice(max(end - int(lookback_games), 0), end)


def _divide(top: float, bottom: float) -> float:
    return float(top / bottom) if bottom else 0.0


def _average(points: np.ndarray) -> float:
    known = points[~np.isnan(points)]
    return float(known.mean()) if known.size else float("nan")


def get_team_offense(
    context: FeatureContext, team_id: int, season: int, week: int, lookback_games: int
) -> dict[str, float]:
    key = (int(team_id), int(season), int(week), int(lookback_games))
    if key not in context.offense_cache:
        games, recent = _recent(context, *key)
        total = dict(zip(SUMS, games.offence[recent].sum(axis=0))) if games else {"plays": 0}
        if not total["plays"]:
            stats = dict.fromkeys(OFFENSIVE_FEATURES, 0.0)
        else:
            stats = {
                "off_epa_per_play": _divide(total["epa"], total["epa_known"]),
                "off_pass_epa_per_play": _divide(total["pass_epa"], total["pass_epa_known"]),
                "off_rush_epa_per_play": _divide(total["rush_epa"], total["rush_epa_known"]),
                "off_success_rate": _divide(total["gained"], total["plays"]),
                "off_pass_rate": _divide(total["passes"], total["plays"]),
                "off_turnover_rate": _divide(total["turnovers"], total["plays"]),
                "off_points_per_game": _average(games.scored[recent]),
                "off_plays_per_game": _divide(total["plays"], recent.stop - recent.start),
            }
        context.offense_cache[key] = stats
    return context.offense_cache[key]


def get_team_defense(
    context: FeatureContext, team_id: int, season: int, week: int, lookback_games: int
) -> dict[str, float]:
    key = (int(team_id), int(season), int(week), int(lookback_games))
    if key not in context.defense_cache:
        games, recent = _recent(context, *key)
        total = dict(zip(SUMS, games.defence[recent].sum(axis=0))) if games else {"plays": 0}
        if not total["plays"]:
            stats = dict.fromkeys(DEFENSIVE_FEATURES, 0.0)
        else:
            stats = {
                "def_epa_allowed_per_play": _divide(total["epa"], total["epa_known"]),
                "def_pass_epa_allowed_per_play": _divide(total["pass_epa"], total["pass_epa_known"]),
                "def_rush_epa_allowed_per_play": _divide(total["rush_epa"], total["rush_epa_known"]),
                "def_success_rate_allowed": _divide(total["gained"], total["plays"]),
                "def_sack_rate": _divide(total["sacks"], total["passes"]),
                "def_turnover_forced_rate": _divide(total["turnovers"], total["plays"]),
                "def_points_allowed_per_game": _average(games.allowed[recent]),
            }
        context.defense_cache[key] = stats
    return context.defense_cache[key]
