"""Keeps a page's data fresh while it is open, without making the page wait.

Checks run in the background; release_files decides whether a file may be asked about
again. When a file has changed, the page reloads itself with the new data. Nothing here
trains a model.
"""

from __future__ import annotations

import logging
import threading

import streamlit as st

import cfb_data
import nfl_data
import release_files

log = logging.getLogger(__name__)

SOURCES = {"nfl": nfl_data, "college": cfb_data}
NAMES = {
    "nfl": "[nflverse](https://github.com/nflverse/nflverse-data)",
    "college": "[SportsDataverse](https://github.com/sportsdataverse/sportsdataverse-data)",
}
# How often an open page looks at the files on disk. The servers are asked far less often.
LOOK_SECONDS = 15

_running: set[str] = set()
_lock = threading.Lock()


def _start_check(league: str, seasons: tuple[int, ...]) -> None:
    with _lock:
        if league in _running:
            return
        _running.add(league)

    def check() -> None:
        try:
            SOURCES[league].refresh(list(seasons))
        except Exception as error:
            log.warning("The %s data couldn't be checked: %s", league, error)
        finally:
            with _lock:
                _running.discard(league)

    threading.Thread(target=check, daemon=True, name=f"check-{league}").start()


def data_version(league: str, seasons: list[int]) -> tuple[int, ...]:
    """Pass this to cached loaders, so they reload when a file has been replaced."""
    return release_files.version(SOURCES[league].files(seasons))


def first_seen(before: tuple[int, ...], now: tuple[int, ...]) -> tuple[int, ...]:
    """The version a page used: files it had to download itself count as they are now."""
    return tuple(new if old == 0 else old for old, new in zip(before, now))


@st.fragment(run_every=LOOK_SECONDS)
def data_line(league: str, seasons: tuple[int, ...], shown: tuple[int, ...]) -> None:
    """Say how fresh the data is and keep it so. ``shown`` is the version the page used."""
    if data_version(league, seasons) != shown:
        st.rerun(scope="app")
    _start_check(league, seasons)
    files = SOURCES[league].files(seasons)
    checked, published = release_files.last_checked(files), release_files.last_published(files)
    said = f"Data checked {checked:%H:%M}" if checked else "Data not checked yet"
    retry = release_files.failed_until(files)
    if retry:
        said += f" (the last check failed; next try after {retry:%H:%M})"
    if published:
        said += f", published {published:%b} {published.day} at {published:%H:%M}"
    st.caption(f"{said}. Source: {NAMES[league]}. New results load by themselves.")
