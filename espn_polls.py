"""The playoff committee's ranking and the AP poll as they stood entering a week, from ESPN.

Each week is one small file on disk. A past week is kept for good; the newest is asked about
at most once an hour, and less often after ESPN refuses. A page works without any of this.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path
import urllib.request

import release_files

log = logging.getLogger(__name__)

FOLDER = Path(__file__).resolve().parent / "data" / "espn"
ADDRESS = "https://site.api.espn.com/apis/site/v2/sports/football/college-football/rankings"
CHECK_SECONDS = 3600
# A page waits for the answer, so not for long.
TIMEOUT_SECONDS = 8
# The committee ranks on Tuesdays and the writers on Sundays, so a week's file is complete by then.
SETTLED = timedelta(days=9)
POLLS = {"cfp": "Playoff committee", "ap": "AP Top 25"}


@dataclass(frozen=True)
class Poll:
    name: str
    # When it was published.
    date: datetime
    # National rank by ESPN team id. A team that isn't here is unranked.
    ranks: dict[int, int]


# Week 1 follows the preseason poll, which only this address has. Number 1 is the AP's.
PRESEASON = (
    "https://sports.core.api.espn.com/v2/sports/football/leagues/college-football/"
    "seasons/{season}/types/1/weeks/1/rankings/1"
)


def _ask(address: str) -> dict:
    with urllib.request.urlopen(address, timeout=TIMEOUT_SECONDS) as response:
        return json.load(response)


def _checked(kind: str, poll: dict) -> Poll:
    """Raises when a poll isn't what it should be, so a bad answer never replaces a good one."""
    date = datetime.fromisoformat(poll["date"])
    ranks = {int(team): int(rank) for team, rank in poll["ranks"].items()}
    if date.tzinfo is None or not ranks or not all(1 <= rank <= 200 for rank in ranks.values()):
        raise ValueError(f"ESPN's {POLLS[kind]} isn't usable")
    return Poll(POLLS[kind], date, ranks)


def _polls(answer: dict, season: int, week: int) -> dict:
    found = {}
    for poll in answer.get("rankings", []):
        if poll.get("type") in POLLS and poll["season"]["year"] == season and poll["occurrence"]["number"] == week:
            found[poll["type"]] = {
                "date": poll["date"], "ranks": {str(row["team"]["id"]): int(row["current"]) for row in poll["ranks"]},
            }
    return found


def _preseason(answer: dict) -> dict:
    if answer.get("type") != "ap":
        return {}
    # Teams are links here: ".../teams/61?lang=en".
    ranks = {row["team"]["$ref"].split("/teams/")[1].split("?")[0]: int(row["current"]) for row in answer["ranks"]}
    return {"ap": {"date": answer["date"], "ranks": ranks}}


def _download(season: int, week: int) -> dict:
    """What to keep for a week. ESPN numbers a poll by the week it goes into."""
    if week <= 1:
        return {"polls": _preseason(_ask(PRESEASON.format(season=season)))}
    answer = _ask(f"{ADDRESS}?seasons={season}&types=2&weeks={week}")
    found = _polls(answer, season, week)
    # The bowls are played after the last numbered week, so its polls are the ones that stood.
    last = next((int(c["weekCount"]) for c in answer.get("weekCounts", []) if str(c["type"]) == "2"), week)
    return {"same_as": last} if not found and 1 < last < week else {"polls": found}


def _path(season: int, week: int) -> Path:
    return FOLDER / f"polls_{int(season)}_{int(week):02d}.json"


def refresh(season: int, week: int, kickoff: datetime) -> None:
    """Fetch one week's polls if they aren't kept already and it is time to ask."""
    path = _path(season, week)
    kept = release_files._read_meta(path)
    if "same_as" in kept:
        return refresh(season, kept["same_as"], kickoff)
    if kept.get("settled"):
        return
    with release_files._one_at_a_time(path):
        note = release_files._read_meta(release_files._check_path(path))
        now = release_files._now()
        if release_files._read_meta(path).get("settled") or 0 < float(note.get("next", 0)) - now <= 24 * 3600:
            return
        failures = int(note.get("failures", 0))
        try:
            found = _download(int(season), int(week))
            for kind, poll in found.get("polls", {}).items():
                _checked(kind, poll)
        except Exception as error:
            wait = release_files._wait_after(error, failures, CHECK_SECONDS)
            release_files._note(path, checked=note.get("checked"), next=now + wait, failures=failures + 1, error=str(error))
            log.warning("The polls for %s Week %s couldn't be checked (%s).", season, week, error)
            return
        if any(found.values()):
            settled = datetime.fromtimestamp(now, timezone.utc) > kickoff + SETTLED
            text = json.dumps({**found, "settled": settled})
            release_files._replace(path, lambda target: Path(target).write_text(text))
        release_files._note(path, checked=now, next=now + CHECK_SECONDS, failures=0)
    if "same_as" in found:
        refresh(season, found["same_as"], kickoff)


def load(season: int, week: int, kickoff: datetime) -> dict[str, Poll]:
    """What is on disk, without anything published after the week's first kickoff."""
    kept = release_files._read_meta(_path(season, week))
    if "same_as" in kept:
        return load(season, kept["same_as"], kickoff)
    out = {}
    for kind in POLLS:
        try:
            poll = _checked(kind, kept["polls"][kind])
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
        if poll.date < kickoff:
            out[kind] = poll
    return out
