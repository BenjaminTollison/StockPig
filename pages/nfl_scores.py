from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import nfl_data
import blood_stats
import nfl_model
import score_outcomes
from nfl_page import load_games, nfl_week
from training_box import training_box

HOME_COLOR, AWAY_COLOR = "#257de0", "#f47230"


st.set_page_config(layout="wide")


def full_table(data: pd.DataFrame, **columns) -> None:
    """A table with every row visible."""
    st.dataframe(
        data, hide_index=True, width="stretch", height=35 * (len(data) + 1) + 3,
        column_config={name: st.column_config.NumberColumn(format=form) for name, form in columns.items()},
    )


def kickoff_text(game) -> str:
    return f"{pd.Timestamp(game.gameday):%a %b %-d} {game.gametime or ''}".strip()


def line_text(game) -> str:
    if pd.isna(game.spread_line) or pd.isna(game.total_line):
        return "not posted"
    if game.spread_line == 0:
        return f"Even, total {game.total_line:g}"
    favourite = game.home if game.spread_line > 0 else game.away
    return f"{favourite} by {abs(game.spread_line):g}, total {game.total_line:g}"


def predictions_table(games: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for game in games.itertuples():
        home_favoured = game.home_win >= game.away_win
        row = {
            "Kickoff (ET)": kickoff_text(game),
            "Game": f"{game.away} {'vs' if game.location == 'Neutral' else '@'} {game.home}",
            "Predicted score": f"{game.away} {game.expected_away:.1f}, {game.home} {game.expected_home:.1f}",
            "Likely winner": game.home if home_favoured else game.away,
            "Win chance": f"{max(game.home_win, game.away_win):.0%}",
            "Betting line": line_text(game),
            "80% range": (
                f"{game.away} {game.away_low:.0f} to {game.away_high:.0f}, "
                f"{game.home} {game.home_low:.0f} to {game.home_high:.0f}"
            ),
        }
        if games["home_score"].notna().any():
            row["Final"] = (
                f"{game.away} {game.away_score:.0f}, {game.home} {game.home_score:.0f}"
                if pd.notna(game.home_score) else "not played"
            )
        rows.append(row)
    return pd.DataFrame(rows)


def bands(values, color: str, x_title: str | None, x_domain: list[float], top: float, share: bool):
    """A histogram in three-point bands."""
    counts = pd.Series(values // 3 * 3).value_counts(normalize=share).sort_index()
    name = "Chance" if share else "Team scores"
    sign = "" if share else "+"
    data = pd.DataFrame({
        "left": counts.index + 0.1, "right": counts.index + 2.9, "zero": 0.0,
        name: counts.to_numpy(float),
        "Points": [f"{low:{sign}.0f} to {low + 2:{sign}.0f}" for low in counts.index],
    })
    form = ".0%" if share else "d"
    # Rectangles, because Vega-Lite draws nothing here for bars with ready-made bins.
    return (
        alt.Chart(data)
        .mark_rect(color=color, cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("left:Q", title=x_title, scale=alt.Scale(domain=x_domain, nice=False),
                    axis=alt.Axis(grid=False, tickMinStep=1)),
            x2="right:Q",
            y=alt.Y(f"{name}:Q", title=None, scale=alt.Scale(domain=[0, top]),
                    axis=alt.Axis(format=form, tickCount=4)),
            y2="zero:Q",
            tooltip=["Points", alt.Tooltip(f"{name}:Q", format=".1%" if share else "d")],
        )
    )


def tallest(values, share: bool) -> float:
    return float(pd.Series(values // 3 * 3).value_counts(normalize=share).max())


def score_chart(game, errors) -> alt.VConcatChart:
    """How often each team lands in each three-point band, one panel per team."""
    home, away = score_outcomes.game_outcomes(game.expected_home, game.expected_away, errors)
    right = float(max(home.max(), away.max()) // 3 * 3 + 3)
    top = max(tallest(home, True), tallest(away, True))
    return alt.vconcat(*(
        bands(scores, color, title, [0, right], top, True).properties(
            height=130, width="container", title=alt.Title(nfl_model.TEAMS[team], anchor="start")
        )
        for scores, color, title, team in (
            (away, AWAY_COLOR, None, game.away), (home, HOME_COLOR, "Points", game.home)
        )
    ))


def error_chart(errors) -> alt.Chart:
    values = np.rint(errors.all_residuals)
    ends = [float(values.min() // 3 * 3), float(values.max() // 3 * 3 + 3)]
    return bands(
        values, HOME_COLOR, "Actual points minus predicted points", ends, tallest(values, False), False
    ).properties(height=220)


# =============================================================================
# Page
# =============================================================================

st.title("NFL Scores")
settings = training_box("nfl")

try:
    with st.spinner("Checking the NFL schedule..."):
        all_games = load_games()
except Exception as error:
    st.error(f"The NFL schedule could not be loaded: {error}")
    st.stop()

season_column, week_column = st.columns(2)
seasons = [s for s in sorted(all_games["season"].unique(), reverse=True) if s >= nfl_model.FIRST_SEASON]
season = int(season_column.selectbox("Season", seasons))
weeks = sorted(all_games.loc[all_games["season"] == season, "week"].unique())
current = nfl_model.default_week(all_games, season)
week = int(week_column.selectbox(
    "Week", weeks, index=weeks.index(current), format_func=lambda number: nfl_model.week_name(season, number), key=f"nfl_week_{season}"
))

report = nfl_week(season, week, settings)
if report is None:
    listed = all_games[(all_games["season"] == season) & (all_games["week"] == week)]
    listed = listed.rename(columns={"home_team": "home", "away_team": "away"}).sort_values(["gameday", "gametime"])
    full_table(pd.DataFrame([
        {
            "Kickoff (ET)": kickoff_text(game),
            "Game": f"{game.away} {'vs' if game.location == 'Neutral' else '@'} {game.home}",
            "Betting line": line_text(game),
            "Final": (
                f"{game.away} {game.away_score:.0f}, {game.home} {game.home_score:.0f}"
                if pd.notna(game.home_score) else ""
            ),
        }
        for game in listed.itertuples()
    ]))
    st.stop()
result = report.forecast
# How the model was trained, which can differ from the settings saved since.
settings = result.settings
published = nfl_data.published()

games = result.games[result.games["week"] == week].sort_values(["gameday", "gametime", "game_id"])
if games.empty:
    st.info("No games in this week can be predicted yet.")
    st.stop()

st.markdown(
    f"Predicted only from games played before {nfl_model.week_name(season, week)}, {season}."
)
full_table(predictions_table(games))
model_row, line_row, average_row = (result.accuracy.iloc[i] for i in range(3))
st.caption(
    f"In {int(model_row['Games'])} past games predicted the same way, a team's score was off by "
    f"{model_row['MAE']:.1f} points on average. The betting line was off by {line_row['MAE']:.1f}, "
    f"and guessing the league average every time by {average_row['MAE']:.1f}. In a near coin-flip, "
    "the likelier winner can be the team with the slightly lower predicted score."
)

st.header("One game in detail")
labels = {f"{g.away} {'vs' if g.location == 'Neutral' else '@'} {g.home}": g for g in games.itertuples()}
game = labels[st.selectbox("Game", list(labels))]
away_column, home_column = st.columns(2)
for column, abbreviation, points, chance, low, high in (
    (away_column, game.away, game.expected_away, game.away_win, game.away_low, game.away_high),
    (home_column, game.home, game.expected_home, game.home_win, game.home_low, game.home_high),
):
    column.metric(nfl_model.TEAMS[abbreviation], f"{points:.1f} points")
    column.markdown(f"Wins **{chance:.0%}** of the time. Scores {low:.0f} to {high:.0f} in 80% of outcomes.")
st.altair_chart(score_chart(game, result.errors), width="stretch")
st.caption(
    "Each past prediction error is applied to this game once. "
    + score_outcomes.precision_note(result.errors.paired_residuals, result.errors.all_residuals)
)

names = [name for name in nfl_model.FEATURES if name not in ("home", "rating")]
if {game.home, game.away} <= set(result.team_stats.index):
    st.subheader("What the model knows about each team")
    compared = result.team_stats.loc[[game.away, game.home], [*names, "attack", "defence"]].T
    compared.insert(0, "Statistic", [
        *(nfl_model.FEATURES[n].replace("Opponent defence", "Defence") for n in names),
        "Rating: attack (points above average)", "Rating: defence (points saved)",
    ])
    full_table(compared, **{game.away: "%.3f", game.home: "%.3f"})

st.header("How it works")
st.markdown("Each team's expected points come from a ridge regression on $k = 17$ standardised inputs:")
st.latex(r"\hat{y} = \max\!\Big(0,\; \bar{y} + \sum_{j=1}^{k} \beta_j\,\frac{x_j - \mu_j}{\sigma_j}\Big),"
         r"\qquad \beta = (Z^{\top}Z + \lambda I)^{-1} Z^{\top}(y - \bar{y}),\quad \lambda = %g" % nfl_model.RIDGE_PENALTY)
st.markdown(
    f"Team form uses each team's last {settings.history_games} games at most. "
    f"A game counts half as much as one played {settings.half_life_games:g} games later:"
)
st.latex(r"w_g = 2^{-g/%g}, \qquad g = 0, 1, 2, \dots \text{ games ago}" % settings.half_life_games)
st.markdown(
    "Win chances use every held-out error pair $(e^h_i, e^a_i)$ from past games, "
    "with equal scores split between the teams:"
)
st.latex(r"P(\text{home}) = \frac{1}{n}\sum_{i=1}^{n}\Big(\mathbf{1}[H_i > A_i] + \tfrac12\,\mathbf{1}[H_i = A_i]\Big)")
st.latex(r"H_i = \max\big(0, \mathrm{round}(\hat{y}^h + e^h_i)\big),\;"
         r"A_i = \max\big(0, \mathrm{round}(\hat{y}^a + e^a_i)\big)")

st.header("How accurate it is")
st.markdown(
    "Every past week was predicted using only the weeks before it. "
    "All three rows cover the same games, and betting lines are the last ones published before "
    "kickoff. *Higher score won* is how often the team with the higher predicted score won, "
    "leaving out tied games and even predictions."
)
accuracy = result.accuracy.copy()
accuracy["Higher score won"] = [
    "never higher" if pd.isna(share) else f"{share:.1%}" for share in accuracy["Higher score won"]
]
full_table(accuracy, **{"MAE": "%.2f", "RMSE": "%.2f", "Margin MAE": "%.2f", "R²": "%.3f"})
st.markdown("**Season by season** (average points off per team)")
by_season = nfl_model.accuracy_by_season(result.tested)
for column in ("This model's higher score won", "Betting line's higher score won"):
    by_season[column] = [f"{share:.1%}" for share in by_season[column]]
full_table(by_season, **{"This model": "%.2f", "Betting line": "%.2f", "League average": "%.2f"})
st.caption(
    "The model's settings were chosen using the 2023 to 2025 seasons, so its results there are not "
    "independent tests and may flatter it. 2026 is the fairest check, though an early rough "
    "comparison of model types included it too."
)
st.altair_chart(error_chart(result.errors), width="stretch")

if not result.calibration.empty:
    st.subheader("Do the win chances hold up?")
    shown = result.calibration.copy()
    shown[["Average chance", "Actually won"]] *= 100
    full_table(shown, **{"Average chance": "%.1f%%", "Actually won": "%.1f%%"})
    st.markdown(f"The 80% score ranges held the real score {result.range_held:.0%} of the time. Scores are whole numbers, so about 80% is as close as they can aim.")

st.subheader("What moves the prediction")
st.markdown(
    "Points added when an input is one typical change (one standard deviation) higher than average. "
    "Many inputs overlap, so read them together rather than one at a time."
)
effects = result.effects.sort_values("Points per typical change", key=abs, ascending=False)
full_table(effects, **{"Points per typical change": "%+.2f", "Average": "%.3f", "Typical change": "%.3f"})

st.subheader("Data and run time")
first, last = result.training["from"], result.training["to"]
st.markdown(
    f"- Learned from {result.training['scores']:,} team scores, "
    f"{first[0]} {nfl_model.week_name(*first)} to {last[0]} {nfl_model.week_name(*last)}\n"
    f"- Average score in those games: {result.training['average_points']:.1f} points\n"
    f"- Schedule and lines published: {published['schedule'] or 'unknown'}\n"
    f"- Newest plays published: {published['plays'] or 'unknown'}\n"
    "- Source: [nflverse](https://github.com/nflverse/nflverse-data)"
)
full_table(
    pd.DataFrame({"Step": list(result.seconds), "Seconds": list(result.seconds.values())}),
    **{"Seconds": "%.3f"},
)
st.caption(
    "Team form, ratings and win chances ran in Blood; the rest in Python." if blood_stats.available()
    else "Everything ran in Python. Building the Blood library speeds up some steps: see the README."
)
