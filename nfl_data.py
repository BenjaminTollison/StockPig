"""NFL schedule, results, betting lines and plays from nflverse, kept under data/nflverse/."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import polars as pl

import release_files

CACHE_DIR = Path(__file__).resolve().parent / "data" / "nflverse"
RELEASES = "https://github.com/nflverse/nflverse-data/releases/download"
GAMES_URL = RELEASES + "/schedules/games.parquet"
PLAYS_URL = RELEASES + "/pbp/play_by_play_{season}.parquet"
PLAY_COLUMNS = (
    "game_id", "posteam", "epa", "pass", "rush", "sack",
    "interception", "fumble_lost", "two_point_attempt",
)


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


def files(seasons: list[int]) -> list[Path]:
    return [CACHE_DIR / "games.parquet", *(CACHE_DIR / f"plays_{season}.parquet" for season in seasons)]


def refresh(seasons: list[int]) -> None:
    """Fetch whatever has changed, at most as often as release_files allows."""
    now = datetime.now(timezone.utc)
    release_files.refresh(CACHE_DIR / "games.parquet", GAMES_URL, None, False)
    for season in seasons:
        release_files.refresh(
            CACHE_DIR / f"plays_{season}.parquet", PLAYS_URL.format(season=season), PLAY_COLUMNS,
            season_finished(season, now),
        )


def published() -> dict[str, str | None]:
    """When the newest files on disk were published."""
    plays = sorted(CACHE_DIR.glob("plays_*.parquet"))
    return {
        "schedule": release_files.published(CACHE_DIR / "games.parquet"),
        "plays": release_files.published(plays[-1]) if plays else None,
    }
