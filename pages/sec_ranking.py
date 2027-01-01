from __future__ import annotations

import pandas as pd
import streamlit as st

import cfb_data
import espn_polls
import paper
import predictor_core_gpu as predictor
import ranking_page
import rankings
from college_page import group_errors, load_schedule_only, teams_ranked
from ranking_page import Yardstick
from survival_plan import SEC_TEAMS
from training_box import training_box

st.set_page_config(layout="wide")

# The choice stays while the person looks at other pages.
CHOICE = "_college_ranking_group"

head = paper.start("College Team Rankings")
training_box("college")
season_column, week_column, group_column = st.columns(3)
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
listed = rankings.college_teams(schedule, season)
groups = rankings.college_groups(listed)
choices, wanted = list(groups), st.session_state.get(CHOICE, "SEC")
group = group_column.selectbox(
    "Teams", choices, index=choices.index(wanted if wanted in choices else "SEC" if "SEC" in choices else rankings.ALL),
    format_func=lambda name: f"{name} ({len(groups[name])})", key=f"college_ranking_{season}",
)
st.session_state[CHOICE] = group
everyone, teams = group == rankings.ALL, groups[group]
names = {**listed["name"].to_dict(), **{team: name for team, (name, _) in SEC_TEAMS.items()}}
kind_of_team = "top-division" if everyone else group

title = f"{'College' if everyone else group} Team Rankings entering Week {week}, {season}"
head.write(title)
record = ranking_page.trained_model("college", season, week, f"Week {week}", schedule, "Score Predictor")
try:
    ranked = teams_ranked(season, week, teams, record)
except Exception as error:
    st.error(f"The teams could not be ranked: {error}")
    st.stop()

# The actual order, with nothing from this week or later.
done = games[(games["week"] < week) & games["completed"]].dropna(subset=["home_score", "away_score"])
done = done.rename(columns={"home_id": "home", "away_id": "away"})
overall = rankings.standings(done, teams)


def first_kickoff(members):
    """The week's first game with one of these teams, or anyone's."""
    now = games[games["week"] == week]
    own = now[now["home_id"].isin(members) | now["away_id"].isin(members)]
    return (own if len(own) else now)["start_date"].min().to_pydatetime()


with st.spinner("Checking the polls..."):
    espn_polls.refresh(season, week, first_kickoff(SEC_TEAMS))
# Only polls from before these teams began to play.
polls = espn_polls.load(season, week, first_kickoff(teams))

yardsticks, notes, records = {}, [], {}
if not everyone:
    conference = rankings.standings(done[done["game_id"].isin(cfb_data.conference_games(season, group))], teams)
    records[f"{group} record"] = conference["record"]
    yardsticks[f"{group} standing"] = Yardstick(
        f"{group} standings", conference["place"], conference["place"].map(lambda place: "" if pd.isna(place) else f"{place:.0f}"),
        f"The standing is by win percentage in {group} games before Week {week}, without the championship game. Teams with the "
        "same percentage share a place; the conference's own tie-breakers aren't applied.",
    )
else:
    records["Conference"] = listed["conference"].replace(rankings.INDEPENDENT, "Independent")
for kind, (short, where) in {"cfp": ("Committee", "playoff committee's ranking"), "ap": ("AP poll", "AP poll")}.items():
    if kind not in polls:
        notes.append(f"There is no {where} on file for Week {week}." + (
            " The committee first ranks teams in November." if kind == "cfp" else ""
        ))
        continue
    poll = polls[kind]
    order = pd.Series(poll.ranks, dtype=float).reindex(teams) if everyone else rankings.order_of(poll.ranks, teams)
    day = f"{poll.date:%B} {poll.date.day}, {poll.date.year}"
    yardsticks[short] = Yardstick(where, order, pd.Series({
        team: "unranked" if pd.isna(order[team]) else str(poll.ranks[team]) if everyone else f"{order[team]:.0f} (no. {poll.ranks[team]} nationally)"
        for team in teams
    }), f"The {where} of {day}. " + (
        "Teams it doesn't rank are unranked and aren't compared." if everyone else
        f"The comparison uses the ranked teams' order within the {group}; unranked teams have no place."
    ))
if everyone:
    yardsticks["Overall record"] = Yardstick(
        "overall records", overall["place"], overall["record"].where(overall["place"].notna(), ""),
        f"Places are by win percentage in all games before Week {week}, whoever the opponents were. Teams with the same "
        "percentage share a place.",
    )

national = {} if everyone else {
    label: pd.Series({team: str(polls[kind].ranks.get(team, "unranked")) for team in teams})
    for kind, label in (("cfp", "Committee, national"), ("ap", "AP, national")) if kind in polls
}
said = ranking_page.show(
    ranked, names, yardsticks,
    pd.DataFrame({**records, "All games": overall["record"], **national}, index=teams), "The model beside the actual rankings",
)
if polls:
    notes.append("Polls: " + "; ".join(
        f"{poll.name} of {poll.date:%b} {poll.date.day}, {poll.date.year}" for poll in polls.values()
    ) + ". Source: ESPN.")
st.caption(" ".join(notes))
head.write(title, (
    f"We rank the {len(teams)} {kind_of_team} teams by the scores our model predicts between them, using only games before Week {week}. "
    f"The top team is {names[ranked.table['margin'].idxmax()]}. {said}"
))

ranking_page.show_team(ranked, names, predictor.FEATURE_LABELS, rankings.SEC_OFFENCE, rankings.SEC_DEFENCE)

errors = group_errors(record, record.name, groups)
if group != "SEC" and errors.loc[group, "games"] and "SEC" in errors.index and errors.loc["SEC", "games"]:
    paper.section("How well these teams are predicted")
    apart = errors.loc[group, "error"] - errors.loc["SEC", "error"]
    against = "the same as" if abs(apart) < 0.05 else f"{abs(apart):.1f} points {'more' if apart > 0 else 'less'} than"
    st.markdown(
        f"In {errors.loc[group, 'games']:,} tested games of {kind_of_team} teams, a team's score was off by "
        f"{errors.loc[group, 'error']:.1f} points on average. That is {against} in the {errors.loc['SEC', 'games']:,} games of SEC teams."
    )
    shown = pd.concat([errors.loc[[rankings.ALL]], errors.drop(index=rankings.ALL).sort_values("error")])
    paper.table(
        pd.DataFrame({"Conference": shown.index, "Games": shown["games"].to_numpy(), "Off by": shown["error"].to_numpy()}),
        "Error on past games by conference, in points per team. Lower is better. Conferences have this season's teams, and a game "
        "between two of them counts for both.", **{"Games": ",", "Off by": ".1f"},
    )
    st.caption(
        "Every past week was predicted by a forest grown only from the games before it. Small differences between conferences can be chance."
    )
ranking_page.show_method(len(teams), f"{kind_of_team} teams", (
    "The team numbers aren't adjusted for the strength of past opponents, so a team with an easy recent schedule can rank too high."
))
