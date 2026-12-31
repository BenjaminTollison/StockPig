"""Small on-disk copies of the SportsDataverse files StockPig reads.

The play-by-play release has more than 600 columns per season and StockPig uses
about 30, so only those are downloaded. Each season is kept under
``data/sportsdataverse/``. A season that had finished when it was last checked is
never fetched again; the current season is checked at most every five minutes and
fetched again only when the remote file has changed. Delete that folder to force a fresh download.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from collections.abc import Iterator
from datetime import datetime, timezone
import logging
from pathlib import Path

import pandas as pd
import polars as pl

import release_files

log = logging.getLogger(__name__)

CACHE_DIR = Path(__file__).resolve().parent / "data" / "sportsdataverse"
RELEASES = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
URLS = {
    "pbp": RELEASES + "/espn_cfb_pbp/play_by_play_{season}.parquet",
    "schedule": RELEASES + "/cfb_schedules/cfb_schedules_{season}.parquet",
}

# Every play-by-play column normalize_pbp_for_stats() or stat_processing.py looks
# for, including the names older releases used. Which of these exist decides which
# fallback is taken, so a name the code tests for must be listed here even when
# today's release does not have it (tests/test_cfb_data.py checks this).
PBP_COLUMNS = (
    "game_id", "id",
    "season", "year",
    "week", "wk",
    "homeTeamId", "home_team_id", "home_id",
    "awayTeamId", "away_team_id", "away_id",
    "homeTeamAbbrev", "home_abbreviation",
    "awayTeamAbbrev", "away_abbreviation",
    "homeTeamName", "home_team", "home",
    "awayTeamName", "away_team", "away",
    "homeScore", "home_score", "home_points",
    "awayScore", "away_score", "away_points",
    "status_type_completed", "completed",
    "start.pos_team.id", "start_pos_team_id", "pos_team_id", "posteam_id",
    "pos_team", "posteam", "possession_team", "offense_team", "start.pos_team.name",
    "start.def_pos_team.id", "start_def_pos_team_id", "def_pos_team_id", "defteam_id",
    "def_pos_team", "defteam", "defense_team", "start.def_pos_team.name",
    "start.is_home", "is_home",
    "EPA", "epa",
    "pass", "rush",
    "sack", "sack_vec",
    "turnover_vec", "turnover", "int", "fumble_lost",
    "penalty_no_play",
)

# Also kept, only for SportsDataverse's own team ratings (rating_data.py).
RATING_COLUMNS = (
    "wp_before", "punt", "text", "type.text", "drive.id", "start.adj_TimeSecsRem", "cleaned_text", "kneel_down",
)


def season_finished(season: int, now: datetime) -> bool:
    """The last game of a season is played in the following January."""
    return now >= datetime(int(season) + 1, 2, 1, tzinfo=timezone.utc)


def _season_file(kind: str, season: int, now: datetime, check: bool = True) -> Path | None:
    """Make sure one season is on disk and current. None if it isn't published."""
    return release_files.refresh(
        CACHE_DIR / f"{kind}_{season}.parquet",
        URLS[kind].format(season=season),
        PBP_COLUMNS + RATING_COLUMNS if kind == "pbp" else None,
        season_finished(season, now),
        check,
    )


def _column(raw: pd.DataFrame, names: tuple[str, ...]) -> str | None:
    return next((name for name in names if name in raw.columns), None)


def place_postseason(raw: pd.DataFrame) -> pd.DataFrame:
    """Number bowl and playoff weeks after the regular season.

    SportsDataverse labels every bowl Week 1, which put a season's last games
    before its first ones. Lower-division playoffs already carry the week they
    are played in and keep it. The others count on from the last regular week,
    one week for every seven days since the first of them.
    """
    week = _column(raw, ("week", "wk"))
    day = _column(raw, ("start_date", "game_date", "date"))
    kind = _column(raw, ("season_type", "seasonType", "season_type_id"))
    if raw.empty or week is None or day is None or kind is None:
        return raw

    weeks = pd.to_numeric(raw[week], errors="coerce")
    days = pd.to_datetime(raw[day], utc=True, errors="coerce")
    # Ids arrive as 2.0 and 3.0 when any are missing.
    names = raw[kind].astype(str).str.lower()
    ids = pd.to_numeric(raw[kind], errors="coerce")
    regular = names.eq("regular") | ids.eq(2)
    postseason = names.eq("postseason") | ids.eq(3)
    if not regular.any():
        return raw

    # Mislabelled: played more than two weeks after that regular week began.
    began = weeks.map(days[regular].groupby(weeks[regular]).min())
    late = postseason & (days - began > pd.Timedelta(days=14))
    if not late.any():
        return raw

    out = raw.copy()
    since_first = (days[late] - days[late].min()).dt.days
    out[week] = weeks.where(~late, weeks[regular].max() + 1 + since_first // 7)
    return out


def _read(kind: str, path: Path) -> pl.DataFrame:
    if kind != "pbp":
        return pl.read_parquet(path)
    return pl.scan_parquet(path).select(pl.col("^.*$").exclude(RATING_COLUMNS)).collect()


def published_frames(kind: str, seasons: list[int]) -> pl.DataFrame:
    """The copies on disk as published, with only the kept columns. Fetches a missing one."""
    now = datetime.now(timezone.utc)
    paths = [_season_file(kind, season, now, check=False) for season in seasons]
    frames = [pl.read_parquet(path) for path in paths if path is not None]
    return pl.concat(frames, how="diagonal_relaxed") if frames else pl.DataFrame()


def files(seasons: list[int]) -> list[Path]:
    return [CACHE_DIR / f"{kind}_{season}.parquet" for kind in URLS for season in seasons]


def refresh(seasons: list[int]) -> None:
    """Fetch whatever has changed, at most as often as release_files allows."""
    now = datetime.now(timezone.utc)
    for kind in URLS:
        for season in seasons:
            _season_file(kind, season, now)


def _each(kind: str, seasons: list[int], normalize, check: bool) -> Iterator[pd.DataFrame]:
    now = datetime.now(timezone.utc)
    seasons = [int(season) for season in seasons]
    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(lambda season: _season_file(kind, season, now, check), seasons))

    missing = [season for season, path in zip(seasons, paths) if path is None]
    if missing:
        log.warning("No %s data is published for season(s) %s; skipped.", kind, missing)

    # Column names have changed between releases. Normalize each season by itself:
    # in a combined frame one season's names would hide another's.
    found = [path for path in paths if path is not None]
    if not found:
        yield normalize(pd.DataFrame())
    for path in found:
        yield normalize(_read(kind, path).to_pandas())


def conference_games(season: int, conference: str) -> frozenset:
    """Ids of a season's games that count in the conference standing, so not its championship game."""
    raw = pl.read_parquet(CACHE_DIR / f"schedule_{int(season)}.parquet", columns=[
        "game_id", "home_conference", "away_conference", "conference_game", "notes",
    ])
    return frozenset(raw.filter(
        (pl.col("home_conference") == conference) & (pl.col("away_conference") == conference)
        & pl.col("conference_game") & ~pl.col("notes").fill_null("").str.contains("Championship")
    )["game_id"].cast(pl.Int64))


def load_schedule(seasons: list[int], normalize, check: bool = True) -> pd.DataFrame:
    """Schedules for the given seasons, each passed through ``normalize``."""
    frames = _each("schedule", seasons, lambda raw: normalize(place_postseason(raw)), check)
    return pd.concat(frames, ignore_index=True)


def load_pbp(
    seasons: list[int], schedule: pd.DataFrame, normalize, check: bool = True
) -> Iterator[pd.DataFrame]:
    """Play-by-play, limited to PBP_COLUMNS, each season passed through ``normalize``.

    One season at a time: a season takes about 200 MB in pandas.

    Weeks come from ``schedule`` (from load_schedule), where the postseason is in
    its real place; the plays carry the same Week 1 label for bowls.
    """
    week_of = schedule.set_index("game_id")["week"]

    def with_schedule_weeks(raw: pd.DataFrame) -> pd.DataFrame:
        game = _column(raw, ("game_id", "id"))
        week = _column(raw, ("week", "wk"))
        if game is not None and week is not None:
            scheduled = pd.to_numeric(raw[game], errors="coerce").map(week_of)
            raw = raw.assign(**{week: scheduled.fillna(raw[week])})
        return normalize(raw, schedule)

    return _each("pbp", seasons, with_schedule_weeks, check)
