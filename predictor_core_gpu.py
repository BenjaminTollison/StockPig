"""Reusable StockPig prediction/model functions.

Generated from predictor_model.py so other Streamlit pages can reuse the same
SportsDataverse normalization, leakage-safe feature engineering, Random Forest
training, week-by-week testing, and exact score outcomes without executing
the predictor page UI.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import os
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from cfb_data import load_pbp, load_schedule
import held_out
import nfl_model
from team_stats import FeatureContext, get_team_defense, get_team_offense, join_contexts, make_feature_context
import stat_processing


# =============================================================================
# Configuration
# =============================================================================



def season_of(day: datetime) -> int:
    """A season runs into January. From July on, the next one is the one to look at."""
    return day.year if day.month >= 7 else day.year - 1


DEFAULT_SEASON = season_of(datetime.now(timezone.utc))
TRAIN_START_SEASON = 2024
LOOKBACK_GAMES = 8
# Chosen on the weeks of 2024 and 2025. More trees gave the same accuracy.
TREES, MIN_LEAF, MAX_FEATURES, RANDOM_SEED = 300, 40, 0.80, 42
RATING_PENALTY, RATING_HALF_LIFE_WEEKS = 1.0, 10.0
WEEKS = 22                   # in a season, bowls and playoffs included
# A past week is only tested when the forest has this many earlier games to learn from.
EARLIER_GAMES = 40
THREADS = min(4, os.cpu_count() or 1)

# Current SEC membership. Numeric ids are ESPN team ids.
# These are used as a fallback when a schedule loader does not expose conference
# names directly.
SEC_TEAM_IDS = {
    333,   # Alabama
    8,     # Arkansas
    2,     # Auburn
    57,    # Florida
    61,    # Georgia
    96,    # Kentucky
    99,    # LSU
    344,   # Mississippi State
    142,   # Missouri
    201,   # Oklahoma
    145,   # Ole Miss
    2579,  # South Carolina
    2633,  # Tennessee
    251,   # Texas
    245,   # Texas A&M
    238,   # Vanderbilt
}

RATING_COLUMNS = ["rating", "opponent_rating"]
FEATURE_COLUMNS = [*stat_processing.MATCHUP_FEATURES, *RATING_COLUMNS]

# What each input is, in words. The defence is the opponent's.
FEATURE_LABELS = {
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
    "rating": "Opponent-adjusted scoring rating (points)",
    "opponent_rating": "The opponent's scoring rating (points)",
}



# =============================================================================
# Data normalization
# =============================================================================


def _first_existing(df: pd.DataFrame, names: Iterable[str]) -> str | None:
    for name in names:
        if name in df.columns:
            return name
    return None


# def _series_or_default(
    # df: pd.DataFrame,
    # names: Iterable[str],
    # default=np.nan,
# ) -> pd.Series:
    # column = _first_existing(df, names)
    # if column is None:
        # return pd.Series(default, index=df.index)
    # return df[column]
    
def _series_or_default(
    df: pd.DataFrame,
    names: Iterable[str],
    default: object = np.nan,
) -> pd.Series:
    column = _first_existing(df, names)

    if column is None:
        return pd.Series(default, index=df.index)

    return df[column]

def _as_pandas(data) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        return data.copy()
    if hasattr(data, "to_pandas"):
        return data.to_pandas()
    return pd.DataFrame(data)


def _coerce_bool_series(series: pd.Series, default: bool = False) -> pd.Series:
    """Coerce common bool/int/string representations without treating "False" as True."""
    if series is None:
        return pd.Series(dtype=bool)

    values = series.copy()

    if pd.api.types.is_bool_dtype(values):
        return values.fillna(default).astype(bool)

    numeric = pd.to_numeric(values, errors="coerce")
    result = pd.Series(default, index=values.index, dtype=bool)

    numeric_mask = numeric.notna()
    result.loc[numeric_mask] = numeric.loc[numeric_mask].ne(0)

    text = values.astype("string").str.strip().str.lower()
    true_values = {"true", "t", "yes", "y", "1", "final", "status_final", "completed"}
    false_values = {"false", "f", "no", "n", "0", "scheduled", "status_scheduled"}

    result.loc[text.isin(true_values)] = True
    result.loc[text.isin(false_values)] = False

    return result


def normalize_schedule(raw_schedule) -> pd.DataFrame:
    """Normalize SportsDataverse schedule variants into one schema."""

    raw = _as_pandas(raw_schedule)
    out = pd.DataFrame(index=raw.index)

    out["game_id"] = pd.to_numeric(
        _series_or_default(raw, ["game_id", "id"]), errors="coerce"
    )
    out["season"] = pd.to_numeric(
        _series_or_default(raw, ["season", "year"]), errors="coerce"
    )
    out["week"] = pd.to_numeric(
        _series_or_default(raw, ["week", "wk"]), errors="coerce"
    )

    out["start_date"] = pd.to_datetime(
        _series_or_default(raw, ["start_date", "game_date", "date"]),
        utc=True,
        errors="coerce",
    )

    out["home_id"] = pd.to_numeric(
        _series_or_default(raw, ["home_id", "home_team_id", "homeTeamId"]),
        errors="coerce",
    )
    out["away_id"] = pd.to_numeric(
        _series_or_default(raw, ["away_id", "away_team_id", "awayTeamId"]),
        errors="coerce",
    )

    out["home_team"] = _series_or_default(
        raw,
        ["home_team", "homeTeamName", "home_location"],
        default="Home",
    ).astype(str)
    out["away_team"] = _series_or_default(
        raw,
        ["away_team", "awayTeamName", "away_location"],
        default="Away",
    ).astype(str)

    out["home_abbreviation"] = _series_or_default(
        raw,
        ["home_abbreviation", "homeTeamAbbrev", "home_team_abbreviation"],
        default="",
    ).astype(str)
    out["away_abbreviation"] = _series_or_default(
        raw,
        ["away_abbreviation", "awayTeamAbbrev", "away_team_abbreviation"],
        default="",
    ).astype(str)

    out["home_score"] = pd.to_numeric(
        _series_or_default(raw, ["home_score", "home_points", "homeScore"]),
        errors="coerce",
    )
    out["away_score"] = pd.to_numeric(
        _series_or_default(raw, ["away_score", "away_points", "awayScore"]),
        errors="coerce",
    )

    # Treat schedule completion as redundant evidence rather than a single
    # point of failure. SportsDataverse exposes both a completion flag and final
    # score columns, and historical releases can differ slightly in which field
    # is populated.
    completed_col = _first_existing(
        raw,
        ["completed", "status_type_completed", "status_completed"],
    )

    explicit_completed = pd.Series(False, index=raw.index, dtype=bool)
    if completed_col is not None:
        explicit_completed = _coerce_bool_series(raw[completed_col])

    score_completed = out["home_score"].notna() & out["away_score"].notna()

    status_col = _first_existing(
        raw,
        ["status", "status_type_name", "status_name"],
    )
    status_completed = pd.Series(False, index=raw.index, dtype=bool)
    if status_col is not None:
        status_text = raw[status_col].astype("string").str.strip().str.upper()
        status_completed = status_text.isin(
            {"FINAL", "STATUS_FINAL", "COMPLETED", "STATUS_COMPLETED"}
        )

    out["completed"] = explicit_completed | score_completed | status_completed

    out["home_conference"] = _series_or_default(
        raw,
        ["home_conference", "home_team_conference"],
        default="",
    ).astype(str)
    out["away_conference"] = _series_or_default(
        raw,
        ["away_conference", "away_team_conference"],
        default="",
    ).astype(str)

    out["neutral_site"] = _series_or_default(
        raw,
        ["neutral_site", "neutralSite"],
        default=False,
    ).fillna(False).astype(bool)

    kind = _series_or_default(raw, ["season_type"], default="").astype(str).str.lower()
    divisions = [_series_or_default(raw, [side + "_division"], default="") for side in ("home", "away")]
    out["home_fbs"], out["away_fbs"] = (division.eq("fbs") for division in divisions)
    # Top-division bowls and playoff games.
    out["bowl"] = kind.eq("postseason") & out["home_fbs"] & out["away_fbs"]

    out = out.dropna(subset=["game_id", "season", "week", "home_id", "away_id"])
    out[["game_id", "season", "week", "home_id", "away_id"]] = out[
        ["game_id", "season", "week", "home_id", "away_id"]
    ].astype(int)

    return out.drop_duplicates("game_id").reset_index(drop=True)


def _fill_from_schedule(
    pbp: pd.DataFrame,
    schedule: pd.DataFrame,
    target: str,
    schedule_column: str,
) -> None:
    mapping = schedule.set_index("game_id")[schedule_column]
    mapped = pbp["game_id"].map(mapping)

    if target not in pbp.columns:
        pbp[target] = mapped
    else:
        pbp[target] = pbp[target].where(pbp[target].notna(), mapped)


def _map_team_values_to_ids(
    pbp: pd.DataFrame,
    column: str,
) -> None:
    """Coerce possession-team fields to ESPN numeric ids when necessary."""

    if column not in pbp.columns:
        return

    original = pbp[column]
    numeric = pd.to_numeric(original, errors="coerce")
    unresolved = numeric.isna() & original.notna()

    if not unresolved.any():
        pbp[column] = numeric
        return

    text = original.astype(str).str.strip().str.upper()

    home_candidates = []
    away_candidates = []

    for candidate in ["home", "homeTeamAbbrev", "homeTeamName", "home_team"]:
        if candidate in pbp.columns:
            home_candidates.append(pbp[candidate].astype(str).str.strip().str.upper())

    for candidate in ["away", "awayTeamAbbrev", "awayTeamName", "away_team"]:
        if candidate in pbp.columns:
            away_candidates.append(pbp[candidate].astype(str).str.strip().str.upper())

    for candidate in home_candidates:
        mask = unresolved & text.eq(candidate)
        numeric.loc[mask] = pd.to_numeric(pbp.loc[mask, "homeTeamId"], errors="coerce")

    for candidate in away_candidates:
        mask = numeric.isna() & original.notna() & text.eq(candidate)
        numeric.loc[mask] = pd.to_numeric(pbp.loc[mask, "awayTeamId"], errors="coerce")

    pbp[column] = numeric


def normalize_pbp_for_stats(raw_pbp, schedule: pd.DataFrame) -> pd.DataFrame:
    """Make PBP compatible with the current stat_processing.py contract.

    The SportsDataverse CFB datasets have changed column names over time. This
    adapter accepts both the newer ESPN-style columns and several legacy loader
    names, then exposes the columns stat_processing.py expects.
    """

    pbp = _as_pandas(raw_pbp)

    game_col = _first_existing(pbp, ["game_id", "id"])
    if game_col is None:
        raise KeyError("PBP is missing game_id")
    if game_col != "game_id":
        pbp["game_id"] = pbp[game_col]
    pbp["game_id"] = pd.to_numeric(pbp["game_id"], errors="coerce")
    pbp = pbp.dropna(subset=["game_id"]).copy()
    pbp["game_id"] = pbp["game_id"].astype(int)

    aliases = {
        "season": ["season", "year"],
        "week": ["week", "wk"],
        "homeTeamId": ["homeTeamId", "home_team_id", "home_id"],
        "awayTeamId": ["awayTeamId", "away_team_id", "away_id"],
        "homeTeamAbbrev": ["homeTeamAbbrev", "home_abbreviation"],
        "awayTeamAbbrev": ["awayTeamAbbrev", "away_abbreviation"],
        "homeScore": ["homeScore", "home_score", "home_points"],
        "awayScore": ["awayScore", "away_score", "away_points"],
        "EPA": ["EPA", "epa"],
        "sack": ["sack", "sack_vec"],
        "turnover_vec": ["turnover_vec", "turnover"],
        "status_type_completed": ["status_type_completed", "completed"],
    }

    for target, candidates in aliases.items():
        source = _first_existing(pbp, candidates)
        if target not in pbp.columns and source is not None:
            pbp[target] = pbp[source]

    # Schedule metadata is authoritative for game-level ids/final scores.
    _fill_from_schedule(pbp, schedule, "homeTeamId", "home_id")
    _fill_from_schedule(pbp, schedule, "awayTeamId", "away_id")
    _fill_from_schedule(pbp, schedule, "homeTeamAbbrev", "home_abbreviation")
    _fill_from_schedule(pbp, schedule, "awayTeamAbbrev", "away_abbreviation")
    _fill_from_schedule(pbp, schedule, "homeScore", "home_score")
    _fill_from_schedule(pbp, schedule, "awayScore", "away_score")
    _fill_from_schedule(pbp, schedule, "status_type_completed", "completed")

    if "season" not in pbp.columns:
        _fill_from_schedule(pbp, schedule, "season", "season")
    if "week" not in pbp.columns:
        _fill_from_schedule(pbp, schedule, "week", "week")

    # ------------------------------------------------------------------
    # Possession-team identity
    # ------------------------------------------------------------------
    # Newer ESPN-derived SportsDataverse PBP already exposes numeric team
    # ids at play start. Prefer those over fuzzy/name-based mapping.
    #
    # Legacy cfbfastR/CFBD PBP instead exposes character pos_team and
    # def_pos_team values, so we retain the name-mapping fallback below.

    direct_pos_id = _first_existing(
        pbp,
        [
            "start.pos_team.id",
            "start_pos_team_id",
            "pos_team_id",
            "posteam_id",
        ],
    )
    direct_def_id = _first_existing(
        pbp,
        [
            "start.def_pos_team.id",
            "start_def_pos_team_id",
            "def_pos_team_id",
            "defteam_id",
        ],
    )

    if direct_pos_id is not None:
        pbp["pos_team"] = pd.to_numeric(pbp[direct_pos_id], errors="coerce")
    elif "pos_team" not in pbp.columns:
        source = _first_existing(
            pbp,
            [
                "posteam",
                "possession_team",
                "offense_team",
                "start.pos_team.name",
            ],
        )
        if source is not None:
            pbp["pos_team"] = pbp[source]

    if direct_def_id is not None:
        pbp["def_pos_team"] = pd.to_numeric(pbp[direct_def_id], errors="coerce")
    elif "def_pos_team" not in pbp.columns:
        source = _first_existing(
            pbp,
            [
                "defteam",
                "defense_team",
                "start.def_pos_team.name",
            ],
        )
        if source is not None:
            pbp["def_pos_team"] = pbp[source]

    # If the direct numeric ids were not available (legacy CFBD/cfbfastR),
    # map team names/abbreviations to the schedule's ESPN numeric team ids.
    _map_team_values_to_ids(pbp, "pos_team")
    _map_team_values_to_ids(pbp, "def_pos_team")

    # ESPN PBP also contains an is_home/start.is_home possession flag.
    # Use it as a final deterministic fallback for any rows whose team name
    # could not be mapped exactly.
    possession_is_home_col = _first_existing(
        pbp,
        ["start.is_home", "is_home"],
    )
    if possession_is_home_col is not None:
        possession_is_home = _coerce_bool_series(pbp[possession_is_home_col])

        pos_missing = pbp["pos_team"].isna()
        pbp.loc[pos_missing & possession_is_home, "pos_team"] = pbp.loc[
            pos_missing & possession_is_home, "homeTeamId"
        ]
        pbp.loc[pos_missing & ~possession_is_home, "pos_team"] = pbp.loc[
            pos_missing & ~possession_is_home, "awayTeamId"
        ]

        def_missing = pbp["def_pos_team"].isna()
        pbp.loc[def_missing & possession_is_home, "def_pos_team"] = pbp.loc[
            def_missing & possession_is_home, "awayTeamId"
        ]
        pbp.loc[def_missing & ~possession_is_home, "def_pos_team"] = pbp.loc[
            def_missing & ~possession_is_home, "homeTeamId"
        ]

    pbp["pos_team"] = pd.to_numeric(pbp["pos_team"], errors="coerce")
    pbp["def_pos_team"] = pd.to_numeric(pbp["def_pos_team"], errors="coerce")

    # If the name/id conversion fails badly, every historical feature row
    # will be zero. Fail early with useful context.
    pos_mapped = pbp["pos_team"].notna().mean() if len(pbp) else 0.0
    def_mapped = pbp["def_pos_team"].notna().mean() if len(pbp) else 0.0
    if pos_mapped < 0.50 or def_mapped < 0.50:
        raw_pos = _as_pandas(raw_pbp)
        examples = []
        for col in ["pos_team", "def_pos_team", "home", "away"]:
            if col in raw_pos.columns:
                vals = raw_pos[col].dropna().astype(str).unique()[:5].tolist()
                examples.append(f"{col}={vals}")
        raise ValueError(
            "Could not map CFB possession-team names to ESPN team ids. "
            f"Mapped pos_team={pos_mapped:.1%}, def_pos_team={def_mapped:.1%}. "
            + " | ".join(examples)
        )

    # Construct turnover flag if this version of the data does not expose one.
    if "turnover_vec" not in pbp.columns:
        interception = (
            pbp["int"].fillna(False).astype(bool)
            if "int" in pbp.columns
            else pd.Series(False, index=pbp.index)
        )
        fumble_lost = (
            pbp["fumble_lost"].fillna(False).astype(bool)
            if "fumble_lost" in pbp.columns
            else pd.Series(False, index=pbp.index)
        )
        pbp["turnover_vec"] = interception | fumble_lost

    required = [
        "game_id",
        "season",
        "week",
        "homeTeamId",
        "awayTeamId",
        "homeScore",
        "awayScore",
        "pos_team",
        "def_pos_team",
        "EPA",
        "pass",
        "rush",
        "sack",
        "turnover_vec",
    ]
    missing = [column for column in required if column not in pbp.columns]
    if missing:
        raise KeyError(
            "PBP could not be normalized for stat_processing.py. Missing: "
            + ", ".join(missing)
        )

    for column in [
        "season",
        "week",
        "homeTeamId",
        "awayTeamId",
        "homeScore",
        "awayScore",
        "pos_team",
        "def_pos_team",
        "EPA",
    ]:
        pbp[column] = pd.to_numeric(pbp[column], errors="coerce")

    for column in ["pass", "rush", "sack", "turnover_vec"]:
        pbp[column] = _coerce_bool_series(pbp[column])

    if "penalty_no_play" in pbp.columns:
        pbp["penalty_no_play"] = pbp["penalty_no_play"].fillna(False).astype(bool)

    # A historical game is usable when the explicit completion flag is true OR
    # both final scores are present. This avoids throwing away valid historical
    # PBP because one release has a missing/stale status flag.
    score_completed = pbp["homeScore"].notna() & pbp["awayScore"].notna()

    if "status_type_completed" in pbp.columns:
        pbp["status_type_completed"] = (
            _coerce_bool_series(pbp["status_type_completed"]) | score_completed
        )
    else:
        pbp["status_type_completed"] = score_completed

    return pbp


# =============================================================================
# SportsDataverse loaders
# =============================================================================


@dataclass(frozen=True)
class CollegeData:
    """What the model needs from the plays: each team's added-up games, and the schedule."""

    context: FeatureContext
    schedule: pd.DataFrame
    pbp_game_ids: frozenset[int]


def college_seasons(first_training_season: int, target_season: int) -> list[int]:
    return list(range(int(first_training_season) - 1, int(target_season) + 1))


def load_college_data(first_training_season: int, target_season: int, check: bool = True) -> CollegeData:
    """Also loads the season before the first, so its early weeks have games to look back on."""
    seasons = college_seasons(first_training_season, target_season)
    schedule = load_schedule(seasons, normalize_schedule, check)
    contexts, games = [], set()
    for pbp in load_pbp(seasons, schedule, normalize_pbp_for_stats, check):
        contexts.append(make_feature_context(pbp))
        games.update(pbp["game_id"].unique().tolist())
        del pbp  # before the next season is read
    return CollegeData(join_contexts(contexts), schedule, frozenset(games))


class Ratings:
    """Points every team would be expected to score, from the scores before each week alone.

    As nfl_model.scoring_ratings does for the NFL, over every game with a top-division team.
    Teams of the lower divisions, which play few of these games, are rated as one team, by the
    division they were in at the time: nothing here may depend on later weeks.
    """

    def __init__(self, schedule: pd.DataFrame, season: int, week: int):
        games = games_before_target(schedule, season, week)
        games = games[(games["home_fbs"] | games["away_fbs"]) & games["home_score"].notna() & games["away_score"].notna()]
        games = games.assign(order=games["season"] * WEEKS + games["week"]).sort_values(["order", "game_id"])
        # Two rows per game, home then away.
        home, away = (
            [self._name(team, top) for team, top in zip(games[side + "_id"], games[side + "_fbs"])] for side in ("home", "away")
        )
        teams = np.unique(np.array([*home, *away], dtype=str))
        self.place = {team: i for i, team in enumerate(teams)}
        ours = np.array([[self.place[h], self.place[a]] for h, a in zip(home, away)], int).reshape(-1, 2)
        at_home = np.column_stack([~games["neutral_site"].to_numpy(bool), np.zeros(len(games), bool)])
        target = int(season) * WEEKS + int(week)
        # The last row has no score: it takes the fit on to the target week, past the newest results.
        found, self.solution = nfl_model.weekly_ratings(
            np.r_[np.repeat(games["order"].to_numpy(int), 2), target], np.r_[at_home.ravel().astype(float), 0.0],
            np.r_[ours.ravel(), 0], np.r_[ours[:, ::-1].ravel(), 0],
            np.r_[games[["home_score", "away_score"]].to_numpy(float).ravel(), np.nan], max(len(teams), 1), target,
            RATING_PENALTY, RATING_HALF_LIFE_WEEKS,
        )
        # Before each past game: the home and the away team's expected points. Not in the first season,
        # when the week the ratings begin depends on how many teams turn up later.
        first = games["season"].min()
        self.before = {
            int(game): (float(h), float(a))
            for game, year, (h, a) in zip(games["game_id"], games["season"], found[:-1].reshape(-1, 2)) if year > first
        }

    @staticmethod
    def _name(team, top) -> str:
        return str(int(team)) if top else "other"

    def _points(self, team: str, opponent: str, home: bool) -> float:
        teams, us, them = len(self.place), self.place.get(team), self.place.get(opponent)
        attack = 0.0 if us is None else self.solution[2 + us]
        defence = 0.0 if them is None else self.solution[2 + teams + them]
        return float(self.solution[0] + (self.solution[1] if home else 0.0) + attack + defence)

    def matchup(self, home_team, away_team, neutral=False, home_top=True, away_top=True) -> tuple[float, float]:
        """Expected points entering the target week. ``top``: whether each team is in the top division."""
        home, away = self._name(home_team, home_top), self._name(away_team, away_top)
        return self._points(home, away, not neutral), self._points(away, home, False)


def build_feature_row(
    context: FeatureContext,
    offense_team: int,
    defense_team: int,
    is_home: bool,
    season: int,
    week: int,
    lookback_games: int,
    expected: tuple[float, float],
) -> dict[str, float]:
    """Build exactly the X row requested by the model. ``expected``: the ratings' points for and against."""

    offense = get_team_offense(
        context,
        offense_team,
        season,
        week,
        lookback_games,
    )
    defense = get_team_defense(
        context,
        defense_team,
        season,
        week,
        lookback_games,
    )

    row = {
        "is_home": float(bool(is_home)),
        **offense,
        **defense,
        **dict(zip(RATING_COLUMNS, expected)),
    }

    return {column: float(row[column]) for column in FEATURE_COLUMNS}


def is_sec_game(row: pd.Series) -> bool:
    home_conf = str(row.get("home_conference", "")).strip().upper()
    away_conf = str(row.get("away_conference", "")).strip().upper()

    if home_conf == "SEC" or away_conf == "SEC":
        return True

    return int(row["home_id"]) in SEC_TEAM_IDS or int(row["away_id"]) in SEC_TEAM_IDS


def is_predicted_game(row: pd.Series) -> bool:
    """Every SEC game, and every top-division bowl and playoff game whose teams are known. The model learns from everyone's games."""
    names = {str(row["home_team"]).upper(), str(row["away_team"]).upper()}
    if min(row["home_id"], row["away_id"]) <= 0 or names & {"TBD", "TBA"}:
        return False
    return is_sec_game(row) or bool(row.get("bowl", False))


def games_before_target(
    schedule: pd.DataFrame,
    target_season: int,
    target_week: int,
) -> pd.DataFrame:
    return schedule[
        (schedule["season"] < target_season)
        | ((schedule["season"] == target_season) & (schedule["week"] < target_week))
    ].copy()


def build_historical_training_rows(
    data: CollegeData,
    first_training_season: int,
    target_season: int,
    target_week: int,
    lookback_games: int,
) -> pd.DataFrame:
    """Create two leakage-safe score rows per past game with a top-division team.

    ``tested`` marks the games whose errors count: between two top-division teams, or with an SEC team.
    ``shown`` marks those the app predicts, on which its accuracy is reported.
    """

    context = data.context
    ratings = Ratings(data.schedule, target_season, target_week)
    eligible = games_before_target(data.schedule, target_season, target_week)

    diagnostic_counts = {
        "schedule_rows_before_target": int(len(eligible)),
    }

    # Scores are authoritative evidence that a historical game was actually
    # played. Keep the explicit completion flag too, but do not let a stale
    # status flag erase a game whose final scores are present.
    score_completed = eligible["home_score"].notna() & eligible["away_score"].notna()
    completed_mask = eligible["completed"].fillna(False).astype(bool) | score_completed

    eligible = eligible[
        completed_mask
        & (eligible["season"] >= first_training_season)
        & score_completed
    ].copy()
    diagnostic_counts["completed_scored_rows"] = int(len(eligible))

    # Games against lower-division teams stay in: without them, SEC games were predicted worse.
    eligible = eligible[eligible["home_fbs"] | eligible["away_fbs"]]
    diagnostic_counts["top_division_rows"] = int(len(eligible))
    eligible["shown"] = [is_predicted_game(row) for _, row in eligible.iterrows()]
    eligible["tested"] = eligible["shown"] | (eligible["home_fbs"] & eligible["away_fbs"])

    eligible = eligible[eligible["game_id"].isin(data.pbp_game_ids)]
    diagnostic_counts["schedule_pbp_matched_rows"] = int(len(eligible))

    eligible = eligible.sort_values(["season", "week", "start_date", "game_id"])

    rows: list[dict] = []

    for game in eligible.itertuples(index=False):
        home_id = int(game.home_id)
        away_id = int(game.away_id)
        season = int(game.season)
        week = int(game.week)
        expected = ratings.before.get(int(game.game_id), (np.nan, np.nan))

        home_features = build_feature_row(
            context,
            offense_team=home_id,
            defense_team=away_id,
            is_home=not game.neutral_site,
            season=season,
            week=week,
            lookback_games=lookback_games,
            expected=expected,
        )
        away_features = build_feature_row(
            context,
            offense_team=away_id,
            defense_team=home_id,
            is_home=False,
            season=season,
            week=week,
            lookback_games=lookback_games,
            expected=expected[::-1],
        )

        # Rows with absolutely no historical signal usually mean the team has
        # no prior-season/current-season PBP in the loaded window. The first weeks
        # of all have no ratings either.
        plays = [c for c in FEATURE_COLUMNS if c not in ("is_home", *RATING_COLUMNS)]
        rated = not np.isnan(expected).any()
        home_signal = rated and sum(abs(home_features[c]) for c in plays)
        away_signal = rated and sum(abs(away_features[c]) for c in plays)

        if home_signal > 0:
            rows.append(
                {
                    "game_id": int(game.game_id),
                    "season": season,
                    "week": week,
                    "start_date": game.start_date,
                    # At a neutral site both teams count as playing away: is_home is 0 for both.
                    "home_side": True,
                    "team_id": home_id,
                    "opponent_id": away_id,
                    "team_name": game.home_team,
                    "opponent_name": game.away_team,
                    "actual_points": float(game.home_score),
                    "tested": game.tested,
                    "shown": game.shown,
                    **home_features,
                }
            )

        if away_signal > 0:
            rows.append(
                {
                    "game_id": int(game.game_id),
                    "season": season,
                    "week": week,
                    "start_date": game.start_date,
                    "home_side": False,
                    "team_id": away_id,
                    "opponent_id": home_id,
                    "team_name": game.away_team,
                    "opponent_name": game.home_team,
                    "actual_points": float(game.away_score),
                    "tested": game.tested,
                    "shown": game.shown,
                    **away_features,
                }
            )

    if not rows:
        # Give enough information to identify whether the schedule filter,
        # SEC filter, PBP join, or feature builder is responsible.
        diagnostic_counts["pbp_unique_games"] = len(data.pbp_game_ids)
        diagnostic_counts["eligible_games_entering_feature_loop"] = int(len(eligible))

        details = ", ".join(f"{key}={value}" for key, value in diagnostic_counts.items())
        raise ValueError(
            "No historical training rows could be created. "
            + details
        )

    return pd.DataFrame(rows).sort_values(
        ["season", "week", "start_date", "game_id", "home_side"]
    ).reset_index(drop=True)


# =============================================================================
# Regression model + out-of-sample residuals
# =============================================================================


@dataclass
class ModelBundle:
    model: RandomForestRegressor
    # Every tested team score, with the forest's prediction and the plain average before that week.
    validation_results: pd.DataFrame
    paired_residuals: pd.DataFrame
    all_residuals: np.ndarray
    mae: float
    rmse: float
    r2: float


def grow_forest(x, y) -> RandomForestRegressor:
    forest = RandomForestRegressor(
        TREES, min_samples_leaf=MIN_LEAF, max_features=MAX_FEATURES, random_state=RANDOM_SEED, n_jobs=THREADS
    ).fit(x, y)
    # Threads add up the trees in any order, which changes the last digits from run to run.
    forest.n_jobs = 1
    return forest


def train_and_validate_model(training_rows: pd.DataFrame, known: dict | None = None, progress=None) -> ModelBundle:
    """Fit on all history, and again before every past week to see how far off it would have been.

    ``training_rows`` are in date order. Accuracy is over the games the app predicts, errors over all
    tested ones. held_out.predict() explains ``known`` and ``progress``.
    """
    games = training_rows["game_id"].nunique()
    if games < EARLIER_GAMES + 20:
        raise ValueError(
            f"Only {games} historical games are available; choose an earlier first season."
        )
    x = training_rows[FEATURE_COLUMNS].astype(float)
    y = training_rows["actual_points"].to_numpy(float)
    model = grow_forest(x, y)

    order = (training_rows["season"] * 100 + training_rows["week"]).to_numpy()
    test = training_rows["tested"].to_numpy(bool)
    picked, weeks, average = [], [], []
    for week in np.unique(order):
        past, now = order < week, np.flatnonzero((order == week) & test)
        if len(now) and training_rows.loc[past, "game_id"].nunique() >= EARLIER_GAMES:
            picked.append(now)
            average.append(np.full(len(now), y[past].mean()))
            weeks.append((x.to_numpy()[past], y[past], x.to_numpy()[now]))
    predicted = np.concatenate(held_out.predict(
        weeks, (TREES, MIN_LEAF, MAX_FEATURES, RANDOM_SEED), grow_forest, {} if known is None else known, progress
    ))

    tested = training_rows.iloc[np.concatenate(picked)][[
        "game_id", "season", "week", "team_id", "opponent_id", "team_name", "opponent_name", "home_side", "shown", "actual_points",
    ]].reset_index(drop=True)
    tested["predicted_points"] = predicted
    tested["average_points"] = np.concatenate(average)
    tested["residual"] = tested["actual_points"] - predicted

    # Both teams' errors in the same game belong together.
    paired = tested.pivot(index="game_id", columns="home_side", values="residual").rename(
        columns={False: "away_residual", True: "home_residual"}
    )[["home_residual", "away_residual"]].dropna().reset_index()
    shown = tested[tested["shown"]]
    actual, predicted = shown["actual_points"], shown["predicted_points"]
    return ModelBundle(
        model=model, validation_results=tested, paired_residuals=paired,
        all_residuals=tested["residual"].to_numpy(dtype=float),
        mae=float(mean_absolute_error(actual, predicted)),
        rmse=float(np.sqrt(mean_squared_error(actual, predicted))),
        r2=float(r2_score(actual, predicted)),
    )


# =============================================================================
# Current-week SEC predictions
# =============================================================================


def get_default_week(schedule: pd.DataFrame, season: int) -> int:
    games = schedule[schedule["season"] == season].dropna(subset=["week"]).copy()
    if games.empty:
        raise ValueError(f"No schedule data is available for {season}.")

    now = pd.Timestamp.now(tz="UTC")

    if games["start_date"].notna().any():
        week_dates = games.groupby("week")["start_date"].agg(["min", "max"])

        for week, row in week_dates.iterrows():
            if pd.notna(row["min"]) and pd.notna(row["max"]):
                if row["min"] - pd.Timedelta(days=2) <= now <= row["max"] + pd.Timedelta(days=2):
                    return int(week)

        midpoint = week_dates["min"] + (week_dates["max"] - week_dates["min"]) / 2
        return int((midpoint - now).abs().idxmin())

    return int(games["week"].max())


def get_sec_week_games(schedule: pd.DataFrame, season: int, week: int) -> pd.DataFrame:
    games = schedule[(schedule["season"] == season) & (schedule["week"] == week)].copy()
    if games.empty:
        return games
    mask = games.apply(is_predicted_game, axis=1)
    return games[mask].sort_values(["start_date", "game_id"]).reset_index(drop=True)


def add_current_predictions(
    games: pd.DataFrame,
    context: FeatureContext,
    ratings: Ratings,
    model: RandomForestRegressor,
    season: int,
    week: int,
    lookback_games: int,
) -> pd.DataFrame:
    """Build matchup features, then score every team in one model.predict call."""
    pending = []
    feature_rows = []

    for game in games.itertuples(index=False):
        expected = ratings.matchup(game.home_id, game.away_id, game.neutral_site, game.home_fbs, game.away_fbs)
        home_features = build_feature_row(
            context,
            offense_team=int(game.home_id),
            defense_team=int(game.away_id),
            is_home=not game.neutral_site,
            season=season,
            week=week,
            lookback_games=lookback_games,
            expected=expected,
        )
        away_features = build_feature_row(
            context,
            offense_team=int(game.away_id),
            defense_team=int(game.home_id),
            is_home=False,
            season=season,
            week=week,
            lookback_games=lookback_games,
            expected=expected[::-1],
        )

        pending.append((game._asdict(), home_features, away_features))
        feature_rows.extend((home_features, away_features))

    if not pending:
        return pd.DataFrame()

    # sklearn RandomForest remains CPU-based, but one batched call avoids many
    # tiny DataFrame allocations and predict() calls.
    X = pd.DataFrame(feature_rows, columns=FEATURE_COLUMNS)
    predicted = np.maximum(model.predict(X).astype(float), 0.0).reshape(-1, 2)

    output_rows = []
    for index, (game_dict, home_features, away_features) in enumerate(pending):
        output_rows.append(
            {
                **game_dict,
                "expected_home_score": float(predicted[index, 0]),
                "expected_away_score": float(predicted[index, 1]),
                "home_features": home_features,
                "away_features": away_features,
            }
        )

    return pd.DataFrame(output_rows)
