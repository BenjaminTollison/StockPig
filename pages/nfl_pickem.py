from __future__ import annotations

import pandas as pd
import streamlit as st

import nfl_model
import paper
import score_outcomes
from nfl_page import load_games, nfl_week
from pickem import optimize_plan, recommendation_table
from pickem_settings import settings_box
from training_box import training_box

st.set_page_config(layout="wide")


head = paper.start("NFL Pick'em Planner")
rules = settings_box("nfl", 18)
settings = training_box("nfl")

try:
    with st.spinner("Checking the NFL schedule..."):
        all_games = load_games()
except Exception as error:
    st.error(f"The NFL schedule could not be loaded: {error}")
    st.stop()

season_column, week_column, goal_column = st.columns(3)
seasons = [s for s in sorted(all_games["season"].unique(), reverse=True) if s >= nfl_model.FIRST_SEASON]
season = int(season_column.selectbox("Season", seasons))
# Regular season only: who plays in a later playoff round gives away earlier results.
regular = all_games[(all_games["season"] == season) & (all_games["game_type"] == "REG")]
weeks = [week for week in rules.weeks if week in set(regular["week"])]
if not weeks:
    st.info("None of this league's weeks are on the schedule yet.")
    st.stop()


def name(week: int) -> str:
    return nfl_model.week_name(season, week) + (" (two picks)" if rules.picks(week) == 2 else "")


current = nfl_model.default_week(all_games, season)
start = min(max(current, weeks[0]), weeks[-1])
# A new key when the rules change, so a week outside the new season isn't kept.
week = int(week_column.selectbox(
    "Plan from", weeks, index=weeks.index(start), format_func=name, key=f"plan_from_{season}_{rules}"
))
later = [w for w in weeks if w >= week]
goal = int(goal_column.selectbox(
    "Goal week", later, index=min(3, len(later) - 1), format_func=name, key=f"goal_{season}_{week}_{rules}"
))

used: list[str] = []
if rules.once_only and week > rules.first_week:
    used = st.multiselect(
        "Teams already used", sorted(nfl_model.TEAMS, key=nfl_model.TEAMS.get),
        format_func=nfl_model.TEAMS.get, key=f"used_{season}",
    )
    expected = rules.picks_between(rules.first_week, week - 1)
    if used and len(used) != expected:
        st.warning(f"By {name(week)} you'd normally have used {expected} teams. You've chosen {len(used)}.")

title = f"NFL Pick'em Plan from {nfl_model.week_name(season, week)}, {season}"
head.write(title)
report = nfl_week(season, week, settings)
if report is None:
    st.stop()
result = report.forecast

games = result.games[result.games["week"].isin(weeks)]
finished = games["home_score"].notna()
if season == int(max(seasons)) and week == current:
    # Planning the live week: games already played can't be picked.
    games = games[~finished]
elif finished.any():
    st.caption(f"Replaying {season} from {name(week)}: games already played are treated as upcoming.")
chances = nfl_model.pick_chances(games)

try:
    season_chance, season_plan = optimize_plan(chances, rules, week, weeks[-1], set(used))
    goal_chance, goal_plan = optimize_plan(chances, rules, week, goal, set(used))
except ValueError as error:
    st.error(str(error))
    st.stop()

last_name, goal_name = nfl_model.week_name(season, weeks[-1]), nfl_model.week_name(season, goal)
first_picks = recommendation_table(season_plan, chances)["Recommended Pick(s)"].iloc[0]
head.write(title, (
    f"For {nfl_model.week_name(season, week)} we recommend {first_picks}. The best plan survives through {last_name} with "
    f"probability {paper.percent(season_chance, 1)}"
    + ("." if goal == weeks[-1] else f"; planning only as far as {goal_name}, {paper.percent(goal_chance, 1)}.")
))

paper.section("Recommended plans")
for end, chance, plan, what in (
    (last_name, season_chance, season_plan, "The best plan for the whole season"),
    (goal_name, goal_chance, goal_plan, "The best plan for the goal week"),
)[:1 if goal == weeks[-1] else 2]:
    table = recommendation_table(plan, chances)
    table["Week"] = [nfl_model.week_name(season, w) for w in table["Week"]]
    paper.table(
        table.drop(columns=["Picks Required", "Week Survival %"]).rename(columns={
            "Recommended Pick(s)": "Pick", "Opponent(s)": "Opponent", "Win Probability": "Win chance",
            "Cumulative Survival %": "Still alive %",
        }).pipe(paper.percents),
        f"{what}: it survives through {end} with probability {paper.percent(chance, 1)}.",
    )
st.caption(
    "Plans cover the regular season. Later weeks use each team's form as it stands now. Survival multiplies the weekly win chances, "
    "which assumes games don't affect each other. "
    + score_outcomes.precision_note(result.errors.paired_residuals, result.errors.all_residuals)
)

paper.section("Every team, every week")
grid = chances.pivot(index="team", columns="week", values="win_probability")
grid = grid.sort_values(grid.columns[0], ascending=False)
grid.columns = [nfl_model.week_name(season, w) for w in grid.columns]
paper.table(
    grid.map(lambda chance: "" if pd.isna(chance) else paper.percent(chance)).rename_axis("Team").reset_index(),
    "Win chance by week. A blank is a bye, or a game that's already over.",
)
