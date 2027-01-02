from __future__ import annotations

import pandas as pd
import streamlit as st

import nfl_model
import nfl_report
import paper
import ranking_page
import rankings
from data_watch import data_line, data_version, first_seen
from nfl_page import load_games, load_quarterbacks, load_season_plays
from ranking_page import Yardstick
from training_box import training_box

st.set_page_config(layout="wide")

LABELS = {
    **{name: text.replace("Opponent defence", "Defence") for name, text in nfl_model.FEATURES.items()},
    "attack": "Rating: attack (points above average)", "defence": "Rating: defence (points saved)",
}


@st.cache_data(show_spinner="Predicting every pairing...", max_entries=20)
def ranked_teams(season: int, week: int, version, _record, model: str) -> rankings.Ranked:
    plays = load_season_plays(tuple(nfl_model.seasons_needed(season, _record.settings_of("nfl"))), version)
    return nfl_report.rank(load_games(), plays, season, week, _record, load_quarterbacks(season, version))


head = paper.start("NFL Team Rankings")
training_box("nfl")
try:
    games = load_games()
except Exception as error:
    st.error(f"The NFL schedule could not be loaded: {error}")
    st.stop()

season_column, week_column = st.columns(2)
seasons = [s for s in sorted(games["season"].unique(), reverse=True) if s >= nfl_model.FIRST_SEASON]
season = int(season_column.selectbox("Season", seasons))
weeks = sorted(games.loc[games["season"] == season, "week"].unique())
week = int(week_column.selectbox(
    "Entering", weeks, index=weeks.index(nfl_model.default_week(games, season)),
    format_func=lambda number: nfl_model.week_name(season, number), key=f"nfl_rank_week_{season}",
))
name = nfl_model.week_name(season, week)
title = f"NFL Team Rankings entering {nfl_model.week_title(season, week)}"
head.write(title)
record = ranking_page.trained_model("nfl", season, week, name, games, "NFL Scores")

needed = tuple(nfl_model.seasons_needed(season, record.settings_of("nfl")))
version = data_version("nfl", needed)
try:
    ranked = ranked_teams(season, week, version, record, record.name)
except Exception as error:
    st.error(f"The teams could not be ranked: {error}")
    st.stop()
data_line("nfl", needed, first_seen(version, data_version("nfl", needed)))

actual = rankings.nfl_standings(games, season, week)


shown = actual["place"].map(lambda place: "" if pd.isna(place) else f"{place:.0f}")
said = ranking_page.show(ranked, nfl_model.TEAMS, {
    "Standings": Yardstick(
        "standings", actual["place"], shown,
        f"Standings are by win percentage in regular-season games before {name}. A tie counts as half a win. Teams with "
        "the same percentage share a place; the league's own tie-breakers and playoff seeds aren't applied.",
    ),
}, pd.DataFrame({"Record": actual["record"]}), "The model beside the standings")

best = nfl_model.TEAMS[ranked.table["margin"].idxmax()]
head.write(title, (
    f"We rank the 32 NFL teams by the scores our model predicts between them, using only games before {name}. "
    f"The top team is {best}. {said}"
))

ranking_page.show_team(ranked, nfl_model.TEAMS, LABELS, rankings.NFL_OFFENCE, rankings.NFL_DEFENCE)
ranking_page.show_method(32, "teams", (
    "Recent games count most in the team numbers, so a team can rank well above a record it earned early in the season."
))
