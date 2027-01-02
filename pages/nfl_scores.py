from __future__ import annotations

import pandas as pd
import streamlit as st

import nfl_data
import blood_stats
import charts
import nfl_model
import paper
import quarterbacks
import score_outcomes
from nfl_page import load_games, load_quarterbacks, nfl_week
from data_watch import data_version
from training_box import training_box

st.set_page_config(layout="wide")


def kickoff_text(game) -> str:
    return f"{pd.Timestamp(game.gameday):%a %b %-d}\n{game.gametime or ''}".strip()


def line_text(game) -> str:
    if pd.isna(game.spread_line) or pd.isna(game.total_line):
        return "not posted"
    if game.spread_line == 0:
        return f"Even\ntotal {game.total_line:g}"
    favourite = game.home if game.spread_line > 0 else game.away
    return f"{favourite} by {abs(game.spread_line):g}\ntotal {game.total_line:g}"


def predictions_table(games: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for game in games.itertuples():
        home_favoured = game.home_win >= game.away_win
        row = {
            "Kickoff (ET)": kickoff_text(game),
            "Game": f"{game.away} {'vs' if game.location == 'Neutral' else '@'} {game.home}",
            "Predicted score": f"{game.away} {game.expected_away:.1f}\n{game.home} {game.expected_home:.1f}",
            "Likely winner": game.home if home_favoured else game.away,
            "Win chance": paper.percent(max(game.home_win, game.away_win)),
            "Betting line": line_text(game),
            "80% range": (
                f"{game.away} {game.away_low:.0f} to {game.away_high:.0f}\n"
                f"{game.home} {game.home_low:.0f} to {game.home_high:.0f}"
            ),
        }
        if games["home_score"].notna().any():
            row["Final"] = (
                f"{game.away} {game.away_score:.0f}\n{game.home} {game.home_score:.0f}"
                if pd.notna(game.home_score) else "not played"
            )
        rows.append(row)
    return pd.DataFrame(rows)


# =============================================================================
# Page
# =============================================================================

head = paper.start("NFL Score Predictions")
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

name = nfl_model.week_name(season, week)
title = f"NFL Predictions for {nfl_model.week_title(season, week)}"
report = nfl_week(season, week, settings)
if report is None:
    head.write(title)
    listed = all_games[(all_games["season"] == season) & (all_games["week"] == week)]
    listed = listed.rename(columns={"home_team": "home", "away_team": "away"}).sort_values(["gameday", "gametime"])
    paper.table(pd.DataFrame([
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
    ]), f"The {name} schedule. Predictions appear here after training.")
    st.stop()
result = report.forecast
# How the model was trained, which can differ from the settings saved since.
settings = result.settings
published = nfl_data.published()

games = result.games[result.games["week"] == week].sort_values(["gameday", "gametime", "game_id"])
if games.empty:
    st.info("No games in this week can be predicted yet.")
    st.stop()

model_row, line_row, average_row = (result.accuracy.iloc[i] for i in range(3))
chances = games[["home_win", "away_win"]].max(axis=1)
surest, closest = games.loc[chances.idxmax()], games.loc[chances.idxmin()]
winner, loser = (surest.home, surest.away) if surest.home_win >= surest.away_win else (surest.away, surest.home)
head.write(title, (
    f"We predict {len(games)} NFL games from play-by-play data, using only games played before {name}. "
    f"The surest winner is {nfl_model.TEAMS[winner]} over {nfl_model.TEAMS[loser]} ({paper.percent(chances.max())}); the closest "
    f"game is {nfl_model.TEAMS[closest.away]} against {nfl_model.TEAMS[closest.home]}. In "
    f"{int(model_row['Games'])} past games predicted the same way, a team's score was off by {model_row['MAE']:.1f} "
    f"points on average, against {line_row['MAE']:.1f} for the betting line and {average_row['MAE']:.1f} for always "
    "guessing the league average."
))

paper.section("Predicted scores")
paper.table(predictions_table(games), (
    f"Predicted scores for {name}. In a near coin-flip, the likelier winner can be the team with the "
    "slightly lower predicted score."
))

paper.section("One game in detail")
labels = {f"{g.away} {'vs' if g.location == 'Neutral' else '@'} {g.home}": g for g in games.itertuples()}
game = labels[st.selectbox("Game", list(labels))]
away_column, home_column = st.columns(2)
for column, abbreviation, points, chance, low, high in (
    (away_column, game.away, game.expected_away, game.away_win, game.away_low, game.away_high),
    (home_column, game.home, game.expected_home, game.home_win, game.home_low, game.home_high),
):
    column.metric(nfl_model.TEAMS[abbreviation], f"{points:.1f} points")
    column.markdown(f"Wins **{paper.percent(chance)}** of the time. Scores {low:.0f} to {high:.0f} in 80% of outcomes.")
if result.adjusted:
    passer_names = load_quarterbacks(season, data_version("nfl", tuple(nfl_model.seasons_needed(season, settings)))).names
    called = lambda passer: passer_names.get(passer, "the last starter") if passer else "Another backup"

    def choose(key: str, game_id: str, side: int, assumed: str) -> None:
        kept = st.session_state.setdefault("starters", {})
        pair = list(kept.pop(game_id, (None, None)))
        pair[side] = None if st.session_state[key] == assumed else st.session_state[key]
        if pair != [None, None]:
            kept[game_id] = tuple(pair)

    for column, side, team in ((away_column, "away", game.away), (home_column, "home", game.home)):
        passer, assumed, points = (getattr(game, f"passer{part}_{side}") for part in ("", "_assumed", "_points"))
        said = "no points" if abs(points) < 0.05 else f"{points:+.1f} points"
        if pd.isna(game.home_score):
            options = [*getattr(game, f"passer_others_{side}"), ""]
            key = f"starter_{game.game_id}_{side}"
            column.selectbox(
                "Quarterback", options, index=options.index(passer or ""), key=key, on_change=choose,
                args=(key, game.game_id, 0 if side == "home" else 1, assumed or ""),
                format_func=lambda who, usual=assumed or "": called(who) + (" (assumed)" if who == usual else ""),
            )
            column.caption(said + ("" if passer == assumed else ", your choice"))
        else:
            column.caption(f"Assumed quarterback: {called(passer)}, {said}")
    st.caption(
        "The points say how this quarterback compares with those behind the team's recent games. The first healthy one on the "
        "depth chart is assumed. Another choice changes the predictions at once, until the game is over or this page is closed."
    )
home_scores, away_scores = score_outcomes.game_outcomes(game.expected_home, game.expected_away, result.errors)
paper.figure(charts.team_scores([
    (nfl_model.TEAMS[game.away], away_scores), (nfl_model.TEAMS[game.home], home_scores),
]), (
    "How often each team lands in each three-point band. "
    "Each past prediction error is applied to this game once. "
    + score_outcomes.precision_note(result.errors.paired_residuals, result.errors.all_residuals)
))

names = [name for name in nfl_model.FEATURES if name not in ("home", "rating")]
if {game.home, game.away} <= set(result.team_stats.index):
    compared = result.team_stats.loc[[game.away, game.home], [*names, "attack", "defence"]].T
    compared.insert(0, "Statistic", [
        *(nfl_model.FEATURES[n].replace("Opponent defence", "Defence") for n in names),
        "Rating: attack (points above average)", "Rating: defence (points saved)",
    ])
    paper.table(compared, "What the model knows about each team.", **{game.away: ".3f", game.home: ".3f"})

paper.section("Method")
st.markdown(
    f"Each team's expected points come from a random forest: the average of $B = {nfl_model.TREES}$ decision trees on "
    f"$k = {len(nfl_model.FEATURES)}$ inputs. Each tree is grown on its own random sample of past team scores, drawn with "
    f"replacement. Every split looks at {max(int(nfl_model.MAX_FEATURES * len(nfl_model.FEATURES)), 1)} randomly chosen "
    f"inputs, and every leaf keeps at least {nfl_model.MIN_LEAF} scores, so no prediction rests on a few odd games:"
)
st.latex(r"\hat{y}(x) = \frac{1}{B}\sum_{b=1}^{B} T_b(x), \qquad "
         r"T_b(x) = \text{the average score in the leaf of tree } b \text{ that } x \text{ falls into}")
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

if result.adjusted:
    st.markdown(
        "The forest doesn't know when another quarterback starts, so that is added afterwards. Each passer's rating $r$ is the "
        "expected points his pass plays added, per play, in his own games before this one. A game counts half as much as one "
        f"{quarterbacks.HALF_LIFE:g} games later, and {quarterbacks.PULL:g} plays at a replacement's level are mixed in, so that a few "
        "good games don't count for much. With $q$ the assumed starter and $\\bar{r}$ the ratings behind the team's recent form, "
        "weighted the same way, the team gets"
    )
    st.latex(r"%g \cdot %g \cdot (r_q - \bar{r})" % (quarterbacks.SHARE, quarterbacks.PLAYS))
    st.markdown(
        f"more points: {quarterbacks.PLAYS:g} pass plays a game, of which scores have followed about half. Starters come from nflverse's "
        "depth charts, as they stood three hours before kickoff since 2025 and by week before that, and from each week's final "
        "injury report, whose time isn't on file. Rankings use each team's usual starter."
    )

paper.section("Accuracy")
st.markdown(
    "Every past week was predicted by a forest of the same size, grown using only the weeks before it. "
    "All three rows cover the same games, and betting lines are the last ones published before "
    "kickoff. *Higher score won* is how often the team with the higher predicted score won, "
    "leaving out tied games and even predictions."
)
accuracy = result.accuracy.copy()
accuracy["Higher score won"] = [
    "never higher" if pd.isna(share) else f"{share:.1%}" for share in accuracy["Higher score won"]
]
paper.table(accuracy, "Errors in points on held-out games.", **{"MAE": ".2f", "RMSE": ".2f", "Margin MAE": ".2f", "R²": ".3f"})
by_season = nfl_model.accuracy_by_season(result.tested)
for column in ("This model's higher score won", "Betting line's higher score won"):
    by_season[column] = [f"{share:.1%}" for share in by_season[column]]
paper.table(
    by_season, "Average points off per team, season by season.",
    **{"This model": ".2f", "Betting line": ".2f", "League average": ".2f"},
)
st.caption(
    "These seasons are a good test, but not an untouched one. The forest's leaf size and inputs per split were chosen on "
    "2017 to 2023. An earlier rough check of three forests had used some games from 2024 to 2026, the settings for team form "
    "and ratings were chosen on 2023 to 2025, and the number of trees was raised after seeing how much chance moved the "
    "2026 Week 17 predictions."
    + (" The points for a quarterback were fitted on 2016 to 2023. But rating him was picked after an earlier design, which only "
       "marked backups, had failed on 2024 to 2026, so these errors may flatter the model a little." if result.adjusted else "")
)
paper.figure(charts.errors(result.errors.all_residuals), "Held-out errors, in three-point bands.")

if not result.calibration.empty:
    shown = result.calibration.copy()
    paper.table(
        shown, "Do the win chances hold up? Each game is judged only with errors from earlier weeks.",
        **{"Average chance": ".1%", "Actually won": ".1%"},
    )
    st.markdown(f"The 80% score ranges held the real score {result.range_held:.0%} of the time. Scores are whole numbers, so about 80% is as close as they can aim.")

paper.section("What matters most")
st.markdown(
    "*Importance* is the share of the forest's improvement that came from splitting on an input. *Points* is how far the "
    "average prediction moves when an input rises from half a typical change (standard deviation) below its average to half "
    "above. Many inputs overlap, so read them together rather than one at a time."
)
paper.table(
    result.effects.sort_values("Importance", ascending=False).rename(columns={"Points per typical change": "Points"}),
    "What the forest splits on, most important first.",
    **{"Importance": ".3f", "Points": "+.2f", "Average": ".3f", "Typical change": ".3f"},
)

paper.section("Data and run time")
first, last = result.training["from"], result.training["to"]
st.markdown(
    f"- Learned from {result.training['scores']:,} team scores, "
    f"{first[0]} {nfl_model.week_name(*first)} to {last[0]} {nfl_model.week_name(*last)}\n"
    f"- Average score in those games: {result.training['average_points']:.1f} points\n"
    f"- Schedule and lines published: {published['schedule'] or 'unknown'}\n"
    f"- Newest plays published: {published['plays'] or 'unknown'}\n"
    "- Source: [nflverse](https://github.com/nflverse/nflverse-data)"
)
paper.table(
    pd.DataFrame({"Step": list(result.seconds), "Seconds": list(result.seconds.values())}),
    "Time per step. " + (
        "Team form, ratings and win chances ran in Blood; the rest in Python." if blood_stats.available()
        else "Everything ran in Python. Building the Blood library speeds up some steps: see the README."
    ),
    Seconds=".3f",
)
