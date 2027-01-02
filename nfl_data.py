"""NFL schedule, results, betting lines, plays and quarterbacks from nflverse, kept under data/nflverse/."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import logging
from pathlib import Path

import pandas as pd
import polars as pl

import quarterbacks
import release_files

log = logging.getLogger(__name__)

CACHE_DIR = Path(__file__).resolve().parent / "data" / "nflverse"
RELEASES = "https://github.com/nflverse/nflverse-data/releases/download"
GAMES_URL = RELEASES + "/schedules/games.parquet"
PLAYS_URL = RELEASES + "/pbp/play_by_play_{season}.parquet"
PASSING_URL = RELEASES + "/stats_player/stats_player_week_{season}.parquet"
CHARTS_URL = RELEASES + "/depth_charts/depth_charts_{season}.parquet"
INJURIES_URL = RELEASES + "/injuries/injuries_{season}.parquet"
PLAY_COLUMNS = (
    "game_id", "posteam", "epa", "pass", "rush", "sack",
    "interception", "fumble_lost", "two_point_attempt",
)
PASSING_COLUMNS = (
    "player_id", "player_display_name", "position", "season", "week", "attempts", "sacks_suffered", "passing_epa",
)
# Depth charts are dated since 2025. Before, there was one a week.
CHART_COLUMNS = ("dt", "team", "player_name", "gsis_id", "pos_abb", "pos_rank")
WEEKLY_CHART_COLUMNS = ("week", "club_code", "full_name", "gsis_id", "position", "formation", "depth_team")
INJURY_COLUMNS = ("season", "week", "team", "gsis_id", "position", "report_status")
# The old abbreviations the quarterback files use, beside nfl_model.MOVED.
MOVED = {"OAK": "LV", "SD": "LAC", "STL": "LA", "LAR": "LA"}


def season_finished(season: int, now: datetime) -> bool:
    """The Super Bowl is played in February."""
    return now >= datetime(int(season) + 1, 3, 1, tzinfo=timezone.utc)


def load_games(check: bool = True) -> pd.DataFrame:
    """Every game since 1999, played or scheduled: one published file."""
    path = release_files.refresh(CACHE_DIR / "games.parquet", GAMES_URL, None, False, check)
    if path is None:
        raise FileNotFoundError("The NFL schedule is not published at the moment.")
    return pl.read_parquet(path).to_pandas()


def load_plays(seasons: list[int], check: bool = True) -> pl.DataFrame:
    """The play columns the model reads. A season with no plays yet is skipped."""
    now = datetime.now(timezone.utc)

    def fetch(season: int) -> Path | None:
        return release_files.refresh(
            CACHE_DIR / f"plays_{season}.parquet",
            PLAYS_URL.format(season=season),
            PLAY_COLUMNS,
            season_finished(season, now),
            check,
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = [path for path in pool.map(fetch, seasons) if path is not None]
    if not paths:
        raise FileNotFoundError("No NFL play-by-play is published for these seasons.")
    return pl.concat([pl.read_parquet(path) for path in paths], how="vertical_relaxed")


def quarterback_files(season: int) -> list[tuple[Path, str, tuple[str, ...], int]]:
    """Every file quarterbacks.py reads for a season's predictions: path, address, columns and its own season."""
    out = [
        (CACHE_DIR / f"passing_{year}.parquet", PASSING_URL.format(season=year), PASSING_COLUMNS, year)
        for year in range(int(season) - quarterbacks.SEASONS, int(season) + 1)
    ]
    # Starters are only assumed for the tested seasons and this one.
    for year in range(int(season) - 2, int(season) + 1):
        columns = CHART_COLUMNS if year >= 2025 else WEEKLY_CHART_COLUMNS
        out.append((CACHE_DIR / f"charts_{year}.parquet", CHARTS_URL.format(season=year), columns, year))
        out.append((CACHE_DIR / f"injuries_{year}.parquet", INJURIES_URL.format(season=year), INJURY_COLUMNS, year))
    return out


def load_quarterbacks(season: int, check: bool = True) -> quarterbacks.Known:
    """Passing, depth charts and injury reports. A file that can't be had is left out: the predictions work without it."""
    now = datetime.now(timezone.utc)

    def fetch(file) -> Path | None:
        path, url, columns, year = file
        try:
            return release_files.refresh(path, url, columns, season_finished(year, now), check)
        except Exception as error:
            log.warning("Going on without %s (%s).", path.stem, error)
            return None

    wanted = quarterback_files(season)
    with ThreadPoolExecutor(max_workers=4) as pool:
        found = {path.stem: path for path in pool.map(fetch, wanted) if path is not None}

    def read(kind: str, columns: tuple[str, ...]) -> pd.DataFrame:
        frames = [pl.read_parquet(path) for name, path in found.items() if name.startswith(kind)]
        return pl.concat(frames, how="vertical_relaxed").to_pandas() if frames else pd.DataFrame(columns=list(columns))

    charts = {}
    for name, path in found.items():
        if name.startswith("charts"):
            chart = pl.scan_parquet(path)
            position = "pos_abb" if "pos_abb" in chart.collect_schema() else "position"
            charts[int(name[-4:])] = chart.filter(pl.col(position) == "QB").collect().to_pandas()
    return quarterbacks.read(read("passing", PASSING_COLUMNS), charts, read("injuries", INJURY_COLUMNS), MOVED)


def files(seasons: list[int]) -> list[Path]:
    return [
        CACHE_DIR / "games.parquet", *(CACHE_DIR / f"plays_{season}.parquet" for season in seasons),
        *(path for path, *_ in (quarterback_files(max(seasons)) if seasons else [])),
    ]


def refresh(seasons: list[int]) -> None:
    """Fetch whatever has changed, at most as often as release_files allows."""
    now = datetime.now(timezone.utc)
    release_files.refresh(CACHE_DIR / "games.parquet", GAMES_URL, None, False)
    for season in seasons:
        release_files.refresh(
            CACHE_DIR / f"plays_{season}.parquet", PLAYS_URL.format(season=season), PLAY_COLUMNS,
            season_finished(season, now),
        )
    if seasons:
        load_quarterbacks(max(seasons))


def published() -> dict[str, str | None]:
    """When the newest files on disk were published."""
    plays = sorted(CACHE_DIR.glob("plays_*.parquet"))
    return {
        "schedule": release_files.published(CACHE_DIR / "games.parquet"),
        "plays": release_files.published(plays[-1]) if plays else None,
    }
