"""What the NFL pages share: fresh data, the Train button and one cached report."""

from __future__ import annotations

import time

import pandas as pd
import streamlit as st

import nfl_data
import nfl_model
import nfl_report
from data_watch import data_line, data_version, first_seen
from training_box import model_panel, show_changes


@st.cache_data(show_spinner=False, max_entries=2)
def _games(version) -> pd.DataFrame:
    return nfl_data.load_games(check=False)


@st.cache_resource(show_spinner=False, max_entries=2)
def _plays(seasons: tuple[int, ...], version):
    return nfl_data.load_plays(list(seasons), check=False)


@st.cache_data(show_spinner=False, max_entries=8)
def _report(season: int, week: int, settings, version, _record, model: str) -> nfl_report.NflWeek:
    seasons = tuple(nfl_model.seasons_needed(season, _record.settings_of("nfl")))
    return nfl_report.make(_games(version[:1]), _plays(seasons, version), season, week, settings, _record)


def load_games() -> pd.DataFrame:
    return _games(data_version("nfl", []))


def nfl_week(season: int, week: int, settings) -> nfl_report.NflWeek | None:
    """This week from the last trained model, or None if it hasn't been trained."""
    seasons = tuple(nfl_model.seasons_needed(season, settings))
    version = data_version("nfl", seasons)

    def train(previous, progress):
        progress(10, "Loading the plays...")
        plays = _plays(seasons, version)
        progress(5, "Growing the forest...")
        started = None

        def tested(done: int, total: int) -> None:
            nonlocal started
            started = started or time.monotonic()
            left = "" if done < 2 else f", about {(time.monotonic() - started) / done * (total - done):.0f} seconds left"
            progress(5 + 95 * done // max(total, 1), f"Testing it on past weeks: {done} of {total}{left}")

        nfl_report.train(_games(version[:1]), plays, season, week, settings, previous, tested)

    record = model_panel("nfl", season, week, nfl_model.week_name(season, week), settings, load_games(), train)
    made = None
    if record is not None:
        try:
            with st.spinner("Working out the predictions..."):
                made = _report(season, week, settings, version, record, record.name)
            show_changes("nfl", made.changes, record, made.stats_through)
        except Exception as error:
            st.error(f"The predictions could not be made: {error}")
            st.stop()
    data_line("nfl", seasons, first_seen(version, data_version("nfl", seasons)))
    return made
