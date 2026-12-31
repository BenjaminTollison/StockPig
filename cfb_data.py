"""Small on-disk copies of the SportsDataverse files StockPig reads.

The play-by-play release has more than 600 columns per season and StockPig uses
about 30, so only those are downloaded. Each season is kept under
``data/sportsdataverse/``. A season that had finished when it was last checked is
never fetched again; the current season is fetched again only when the remote
file has changed. Delete that folder to force a fresh download.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import tempfile
import urllib.error
import urllib.request

import pandas as pd
import polars as pl

log = logging.getLogger(__name__)

CACHE_DIR = Path(__file__).resolve().parent / "data" / "sportsdataverse"
RELEASES = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
URLS = {
    "pbp": RELEASES + "/espn_cfb_pbp/play_by_play_{season}.parquet",
    "schedule": RELEASES + "/cfb_schedules/cfb_schedules_{season}.parquet",
}
TIMEOUT_SECONDS = 20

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


def season_finished(season: int, now: datetime) -> bool:
    """The last game of a season is played in the following January."""
    return now >= datetime(int(season) + 1, 2, 1, tzinfo=timezone.utc)


def _remote_file(url: str) -> tuple[str, dict[str, str | None]] | None:
    """Return the file's direct address and version, or None if not published."""
    request = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            return response.geturl(), {
                "etag": response.headers.get("ETag"),
                "last_modified": response.headers.get("Last-Modified"),
            }
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise


def _fetch(address: str, wanted: tuple[str, ...] | None) -> pl.DataFrame:
    frame = pl.scan_parquet(address)
    if wanted is not None:
        available = set(frame.collect_schema().names())
        frame = frame.select([name for name in wanted if name in available])
    return frame.collect()


def _replace(path: Path, write) -> None:
    """Write beside the target and swap it in, so readers never see half a file."""
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.stem, suffix=".tmp")
    os.close(handle)
    try:
        write(temporary)
        os.replace(temporary, path)
    except BaseException:
        os.unlink(temporary)
        raise


def _read_meta(path: Path) -> dict:
    try:
        meta = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return meta if isinstance(meta, dict) else {}


def _season_file(kind: str, season: int, now: datetime) -> Path | None:
    """Make sure one season is on disk and current. None if it isn't published."""
    data_path = CACHE_DIR / f"{kind}_{season}.parquet"
    meta_path = CACHE_DIR / f"{kind}_{season}.json"
    wanted = PBP_COLUMNS if kind == "pbp" else None
    columns = list(wanted) if wanted is not None else None

    meta = _read_meta(meta_path)
    cached = data_path.exists() and bool(meta) and meta.get("columns") == columns
    if cached and meta.get("finished"):
        return data_path

    url = URLS[kind].format(season=season)
    try:
        remote = _remote_file(url)
        if remote is None:
            if not cached:
                return None
            log.warning(
                "%s %s is no longer published; using the copy already on disk.",
                kind, season,
            )
            return data_path

        address, version = remote
        has_version = any(version.values())
        unchanged = cached and has_version and all(
            meta.get(key) == value for key, value in version.items()
        )
        finished = season_finished(season, now)
        if unchanged and not finished:
            return data_path

        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        if not unchanged:
            frame = _fetch(address, wanted)
            _replace(data_path, frame.write_parquet)
        text = json.dumps({**version, "columns": columns, "finished": finished})
        _replace(meta_path, lambda target: Path(target).write_text(text))
    except Exception as error:
        if not cached:
            raise
        log.warning(
            "Could not refresh %s %s (%s); using the copy already on disk.",
            kind, season, error,
        )
    return data_path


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


def _load(kind: str, seasons: list[int], normalize) -> pd.DataFrame:
    now = datetime.now(timezone.utc)
    seasons = [int(season) for season in seasons]
    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(lambda season: _season_file(kind, season, now), seasons))

    missing = [season for season, path in zip(seasons, paths) if path is None]
    if missing:
        log.warning("No %s data is published for season(s) %s; skipped.", kind, missing)

    # Column names have changed between releases. Normalize each season by itself:
    # in a combined frame one season's names would hide another's.
    frames = [
        normalize(pl.read_parquet(path).to_pandas())
        for path in paths
        if path is not None
    ]
    if not frames:
        return normalize(pd.DataFrame())
    return pd.concat(frames, ignore_index=True)


def load_schedule(seasons: list[int], normalize) -> pd.DataFrame:
    """Schedules for the given seasons, each passed through ``normalize``."""
    return _load("schedule", seasons, lambda raw: normalize(place_postseason(raw)))


def load_pbp(seasons: list[int], schedule: pd.DataFrame, normalize) -> pd.DataFrame:
    """Play-by-play, limited to PBP_COLUMNS, each season passed through ``normalize``.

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

    return _load("pbp", seasons, with_schedule_weeks)
