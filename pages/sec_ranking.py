from __future__ import annotations

import pandas as pd
import streamlit as st

import cfb_data
import espn_polls
import paper
import predictor_core_gpu as predictor
import ranking_page
import rankings
from college_page import load_schedule_only, sec_ranked
from ranking_page import Yardstick
from survival_plan import SEC_TEAMS
from training_box import training_box

st.set_page_config(layout="wide")

NAMES = {team: name for team, (name, _) in SEC_TEAMS.items()}

head = paper.start("SEC Team Rankings")
training_box("college")
season_column, week_column = st.columns(2)
season = int(season_column.number_input("Season", 2020, predictor.DEFAULT_SEASON + 1, predictor.DEFAULT_SEASON, step=1))
try:
    with st.spinner("Loading the schedule..."):
        schedule = load_schedule_only(season)
except Exception as error:
    st.error(f"The schedule could not be loaded: {error}")
    st.stop()
games = schedule[schedule["season"] == season]
weeks = sorted(games["week"].dropna().astype(int).unique())
if not weeks:
    st.error(f"No schedule is available for {season}.")
    st.stop()
current = predictor.get_default_week(schedule, season)
week = int(week_column.selectbox("Entering", weeks, index=weeks.index(current) if current in weeks else 0, format_func="Week {}".format))
title = f"SEC Team Rankings entering Week {week}, {season}"
head.write(title)
record = ranking_page.trained_model("college", season, week, f"Week {week}", schedule, "Score Predictor")
try:
    ranked = sec_ranked(season, week, record)
except Exception as error:
    st.error(f"The teams could not be ranked: {error}")
    st.stop()

# The actual order, with nothing from this week or later.
teams = list(SEC_TEAMS)
done = games[(games["week"] < week) & games["completed"]].dropna(subset=["home_score", "away_score"])
done = done.rename(columns={"home_id": "home", "away_id": "away"})
overall = rankings.standings(done, teams)
conference = rankings.standings(done[done["game_id"].isin(cfb_data.conference_games(season, "SEC"))], teams)
own = games[(games["week"] == week) & (games["home_id"].isin(teams) | games["away_id"].isin(teams))]
kickoff = (own if len(own) else games[games["week"] == week])["start_date"].min().to_pydatetime()
with st.spinner("Checking the polls..."):
    espn_polls.refresh(season, week, kickoff)
polls = espn_polls.load(season, week, kickoff)

yardsticks = {
    "SEC standing": Yardstick(
        "SEC standings", conference["place"], conference["place"].map(lambda place: "" if pd.isna(place) else f"{place:.0f}"),
        f"The standing is by win percentage in SEC games before Week {week}, without the championship game. Teams with the "
        "same percentage share a place; the conference's own tie-breakers aren't applied.",
    ),
}
notes = []
for kind, (short, where) in {"cfp": ("Committee", "playoff committee's ranking"), "ap": ("AP poll", "AP poll")}.items():
    if kind not in polls:
        notes.append(f"There is no {where} on file for Week {week}." + (
            " The committee first ranks teams in November." if kind == "cfp" else ""
        ))
        continue
    poll = polls[kind]
    order = rankings.order_of(poll.ranks, teams)
    day = f"{poll.date:%B} {poll.date.day}, {poll.date.year}"
    yardsticks[short] = Yardstick(where, order, pd.Series({
        team: "unranked" if pd.isna(order[team]) else f"{order[team]:.0f} (no. {poll.ranks[team]} nationally)" for team in teams
    }), f"The {where} of {day}. The comparison uses the ranked teams' order within the SEC; unranked teams have no place.")

national = {
    label: pd.Series({team: str(polls[kind].ranks.get(team, "unranked")) for team in teams})
    for kind, label in (("cfp", "Committee, national"), ("ap", "AP, national")) if kind in polls
}
said = ranking_page.show(
    ranked, NAMES, yardsticks,
    pd.DataFrame({"SEC record": conference["record"], "All games": overall["record"], **national}), "The model beside the actual rankings",
)
if polls:
    notes.append("Polls: " + "; ".join(
        f"{poll.name} of {poll.date:%b} {poll.date.day}, {poll.date.year}" for poll in polls.values()
    ) + ". Source: ESPN.")
st.caption(" ".join(notes))
head.write(title, (
    f"We rank the 16 SEC teams by the scores our model predicts between them, using only games before Week {week}. "
    f"The top team is {NAMES[ranked.table['margin'].idxmax()]}. {said}"
))

ranking_page.show_team(ranked, NAMES, predictor.FEATURE_LABELS, rankings.SEC_OFFENCE, rankings.SEC_DEFENCE)
ranking_page.show_method(16, "SEC teams", (
    "The team numbers aren't adjusted for the strength of past opponents, so a team with an easy recent schedule can rank too high."
))
