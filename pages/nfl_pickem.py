from __future__ import annotations

import pandas as pd
import streamlit as st

import nfl_data
import nfl_model
import score_outcomes
from pickem import optimize_plan, recommendation_table
from pickem_settings import settings_box

st.set_page_config(layout="wide")


@st.cache_data(ttl=3600, show_spinner=False)
def load_games() -> pd.DataFrame:
    return nfl_data.load_games()


@st.cache_data(ttl=3600, show_spinner=False, max_entries=6)
def make_forecast(season: int, week: int) -> nfl_model.Forecast:
    return nfl_model.forecast(
        load_games(), nfl_data.load_plays(nfl_model.seasons_needed(season)), season, week
    )


st.title("NFL Pick'em Planner")
rules = settings_box("nfl", 18)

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

try:
    with st.spinner("Working out the plan..."):
        result = make_forecast(season, week)
except Exception as error:
    st.error(f"The predictions could not be made: {error}")
    st.stop()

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

left, right = st.columns(2)
for column, title, end, chance, plan in (
    (left, "Whole season", weeks[-1], season_chance, season_plan),
    (right, "Goal week", goal, goal_chance, goal_plan),
):
    column.metric(f"{title}: survive through {nfl_model.week_name(season, end)}", f"{chance:.1%}")
    table = recommendation_table(plan, chances)
    table["Week"] = [nfl_model.week_name(season, w) for w in table["Week"]]
    column.dataframe(
        table.drop(columns=["Picks Required", "Week Survival %"]).rename(columns={
            "Recommended Pick(s)": "Pick", "Opponent(s)": "Opponent", "Win Probability": "Win chance",
            "Cumulative Survival %": "Still alive",
        }),
        hide_index=True, width="stretch", height=35 * (len(table) + 1) + 3,
        column_config={"Still alive": st.column_config.NumberColumn(format="%.1f%%")},
    )
st.caption(
    "Plans cover the regular season. Later weeks use each team's form as it stands now. Survival multiplies the weekly win chances, "
    "which assumes games don't affect each other. "
    + score_outcomes.precision_note(result.errors.paired_residuals, result.errors.all_residuals)
)

st.header("Every team, every week")
grid = chances.assign(chance=100 * chances["win_probability"]).pivot(
    index="team", columns="week", values="chance"
)
grid = grid.sort_values(grid.columns[0], ascending=False)
grid.columns = [nfl_model.week_name(season, w) for w in grid.columns]
st.dataframe(
    grid, width="stretch", height=35 * (len(grid) + 1) + 3,
    column_config={
        "team": "Team",
        **{c: st.column_config.NumberColumn(format="%.0f%%") for c in grid.columns},
    },
)
st.caption("Win chance by week. A blank is a bye, or a game that's already over.")
