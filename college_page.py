"""What the college pages share: one cached report, the score page and the pick'em page."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

import charts
import college_report
import paper
import predictor_core_gpu as predictor
import rankings as ranking_maths
import score_outcomes
from cfb_data import load_schedule
from data_watch import data_line, data_version, first_seen
from pickem import optimize_plan, recommendation_table
from pickem_settings import settings_box
from survival_plan import SEC_TEAMS, TEAM_NAME_TO_ID, win_probability_table
from training_box import model_panel, show_changes, training_box, week_progress


RANKING_CAPTION = (
    "The 16 SEC teams in the model's order: average predicted points scored and allowed against each of the others, "
    "at home and away. “Would beat” counts the opponents it is predicted to outscore."
)


def load_schedule_only(season: int) -> pd.DataFrame:
    return _schedule(season, data_version("college", [season]))


@st.cache_data(show_spinner=False, max_entries=4)
def _schedule(season: int, version) -> pd.DataFrame:
    return load_schedule([int(season)], predictor.normalize_schedule, check=False)


# Only each team's added-up games are kept, not the plays.
@st.cache_resource(show_spinner=False, max_entries=2)
def _data(first_season: int, season: int, version) -> predictor.CollegeData:
    return predictor.load_college_data(first_season, season, check=False)


@st.cache_data(show_spinner=False, max_entries=8)
def _report(season: int, week: int, settings, first: int, version, _record, model: str) -> college_report.CollegeWeek:
    return college_report.make(_data(first, season, version), season, week, settings, _record)


def college_week(season: int, week: int, settings) -> college_report.CollegeWeek | None:
    """This week from the last trained model, or None if it hasn't been trained."""
    first = college_report.first_season(settings, season)
    seasons = tuple(predictor.college_seasons(first, season))
    version = data_version("college", seasons)

    def train(previous, progress):
        progress(2, "Loading games and plays...")
        data = _data(first, season, version)
        progress(5, "Growing the forest...")
        college_report.train(data, season, week, settings, previous, week_progress(progress))

    record = model_panel("college", season, week, f"Week {week}", settings, load_schedule_only(season), train)
    made = None
    if record is not None:
        try:
            with st.spinner("Preparing the predictions..."):
                made = _report(season, week, settings, first, version, record, record.name)
            show_changes("college", made.changes, record, made.stats_through)
        except Exception as error:
            st.error(f"The predictions could not be made: {error}")
            st.stop()
    data_line("college", seasons, first_seen(version, data_version("college", seasons)))
    return made


def season_data(season: int) -> predictor.CollegeData:
    """This season and the one before, for pages that need no model."""
    seasons = tuple(predictor.college_seasons(season, season))
    version = data_version("college", seasons)
    data = _data(season, season, version)
    data_line("college", seasons, first_seen(version, data_version("college", seasons)))
    return data


@st.cache_data(show_spinner="Predicting every pairing...", max_entries=20)
def _ranked(season: int, week: int, teams: tuple, first: int, version, _record, model: str) -> ranking_maths.Ranked:
    return college_report.rank(_data(first, season, version), season, week, _record, teams)


@st.cache_data(show_spinner=False, max_entries=8)
def group_errors(_record, model: str, groups: dict) -> pd.DataFrame:
    return college_report.group_errors(_record, groups)


def teams_ranked(season: int, week: int, teams: list[int], record) -> ranking_maths.Ranked:
    """Some top-division teams in the trained model's order, from the newest data."""
    first = college_report.first_season(record.settings_of("college"), season)
    seasons = tuple(predictor.college_seasons(first, season))
    version = data_version("college", seasons)
    ranked = _ranked(season, week, tuple(teams), first, version, record, record.name)
    data_line("college", seasons, first_seen(version, data_version("college", seasons)))
    return ranked


def untrained_week(season: int, week: int, settings) -> None:
    """What can be shown before a model has been trained."""
    schedule = load_schedule_only(season)
    games = predictor.get_sec_week_games(schedule, season, week)
    paper.section(f"SEC games in Week {week}")
    paper.table(
        pd.DataFrame({
            "Away": games["away_team"], "Home": games["home_team"],
            "Kickoff (UTC)": games["start_date"].dt.strftime("%a %b %-d %H:%M"),
            "Final": [
                f"{int(a)}-{int(h)}" if pd.notna(a) and pd.notna(h) else "" for a, h in
                zip(games["away_score"], games["home_score"])
            ],
        }),
        "The schedule. Predictions appear here after training.",
    )


def ranking_table(ranking: pd.DataFrame) -> None:
    paper.table(ranking, RANKING_CAPTION, **{"Points scored": ".1f", "Points allowed": ".1f"})


def _season_box(where, minimum: int) -> int:
    return int(where.number_input(
        "Season", min_value=minimum, max_value=predictor.DEFAULT_SEASON + 1, value=predictor.DEFAULT_SEASON, step=1
    ))


# =============================================================================
# Weekly scores
# =============================================================================

def score_page() -> None:
    head = paper.start("SEC Score Predictions")
    settings = training_box("college")
    left, right = st.columns(2)
    season = _season_box(left, 2023)
    with st.spinner("Loading the season schedule..."):
        schedule = load_schedule_only(season)
    weeks = sorted(schedule["week"].dropna().astype(int).unique().tolist())
    if not weeks:
        st.error(f"No weeks were found for the {season} season.")
        st.stop()
    current = predictor.get_default_week(schedule, season)
    week = int(right.selectbox("Week", weeks, index=weeks.index(current) if current in weeks else 0))

    title = f"SEC Predictions for Week {week}, {season}"
    head.write(title)
    made = college_week(season, week, settings)
    if made is None:
        untrained_week(season, week, settings)
        st.stop()
    bundle = made.bundle

    predictions = made.matchups
    if predictions.empty:
        st.warning(f"No SEC-related games were found for {season} Week {week}.")
        st.stop()
    home_win, away_win = np.array([
        score_outcomes.game_probabilities(*score_outcomes.game_outcomes(
            game.expected_home_score, game.expected_away_score, _errors_for(game, bundle)
        ))[:2]
        for game in predictions.itertuples(index=False)
    ]).T
    chances = np.maximum(home_win, away_win)
    surest = int(np.argmax(chances))
    first = predictions.iloc[surest]
    winner, loser = (
        (first["home_team"], first["away_team"]) if home_win[surest] >= away_win[surest]
        else (first["away_team"], first["home_team"])
    )
    head.write(title, (
        f"We predict {len(predictions)} games using a random forest trained on {made.record.rows:,} team "
        f"scores, all from before Week {week}. The surest winner is {winner} over {loser} "
        f"({paper.percent(chances.max())}). {accuracy_line(bundle)}"
    ))

    paper.section("Predicted scores")
    paper.table(
        pd.DataFrame([
            {
                "Away": game.away_team,
                "Home": game.home_team,
                "Away points": float(game.expected_away_score),
                "Home points": float(game.expected_home_score),
                "Away wins": paper.percent(away_win[index], 1),
                "Home wins": paper.percent(home_win[index], 1),
                "Final": (
                    f"{int(game.away_score)}-{int(game.home_score)}"
                    if bool(game.completed) and pd.notna(game.away_score) and pd.notna(game.home_score) else ""
                ),
            }
            for index, game in enumerate(predictions.itertuples(index=False))
        ]),
        f"Expected scores and win chances for Week {week}.", **{"Away points": ".1f", "Home points": ".1f"},
    )

    paper.section("One game in detail")
    labels = {int(row.game_id): f"{row.away_team} @ {row.home_team}" for row in predictions.itertuples(index=False)}
    chosen = st.selectbox("Game", list(labels), format_func=labels.get)
    _matchup(predictions[predictions["game_id"] == chosen].iloc[0], bundle)

    paper.section("Accuracy")
    paper.table(
        pd.DataFrame([{
            "MAE": bundle.mae, "RMSE": bundle.rmse, "R²": bundle.r2,
            "Tested scores": int(bundle.validation_results["shown"].sum()), "Trained on": made.record.rows,
        }]),
        "Errors in points on past SEC games and bowls. The forest was grown again before every week, so it had never seen the scores it "
        "was tested on. This week's predictions come from one forest that learned from every row.",
        **{"MAE": ".2f", "RMSE": ".2f", "R²": ".3f", "Trained on": ","},
    )
    paper.figure(charts.errors(bundle.all_residuals), "Held-out errors, in three-point bands.")
    paper.table(made.importance.replace({"Feature": predictor.FEATURE_LABELS}), "What the forest splits on. Importances add up to 1.", Importance=".3f")
    with st.expander("Every held-out prediction"):
        st.dataframe(
            bundle.validation_results.round({"predicted_points": 1, "residual": 1}), hide_index=True, width="stretch"
        )
    st.caption(
        "These are model probabilities, not sportsbook odds. "
        + score_outcomes.precision_note(bundle.paired_residuals, bundle.all_residuals)
    )


def _errors_for(game, bundle):
    return score_outcomes.both_ways(bundle) if game.bowl and game.neutral_site else bundle


def _matchup(game: pd.Series, bundle) -> None:
    home_scores, away_scores = score_outcomes.game_outcomes(
        float(game["expected_home_score"]), float(game["expected_away_score"]), _errors_for(game, bundle)
    )
    home_win, away_win, tie = score_outcomes.game_probabilities(home_scores, away_scores)
    sides = (
        (game["away_team"], game["expected_away_score"], away_win, away_scores),
        (game["home_team"], game["expected_home_score"], home_win, home_scores),
    )
    for column, (team, expected, win, scores) in zip(st.columns(2), sides):
        column.metric(team, f"{expected:.1f} points")
        column.markdown(
            f"Wins **{paper.percent(win, 1)}** of the time. Scores {score_outcomes.score_percentile(scores, 10):.0f} to "
            f"{score_outcomes.score_percentile(scores, 90):.0f} in 80% of outcomes."
        )
    if tie > 0:
        st.caption(f"The score is level after regulation {100 * tie:.1f}% of the time.")
    paper.figure(
        charts.team_scores([(team, scores) for team, _, _, scores in sides]),
        "How often each team lands in each three-point band. Each held-out error is applied to this game once.",
    )

    finals = score_outcomes.likely_final_scores(home_scores, away_scores)
    paper.table(
        finals.rename(columns={"Away": game["away_team"], "Home": game["home_team"]}),
        "The likeliest exact final scores. Finals with the same probability are listed by score.", Probability=".1%",
    )
    tops = [score_outcomes.score_distribution(scores).sort_values("Probability", ascending=False).head(12)
            for _, _, _, scores in sides]
    paper.table(
        pd.DataFrame({
            name: list(values) + [None] * (12 - len(values))
            for (team, *_), top in zip(sides, tops)
            for name, values in ((team, top["Score"].astype(str)), (f"{team} chance", top["Probability"].map("{:.1%}".format)))
        }).dropna(how="all"),
        "Each team's likeliest exact scores, whatever the other team scores.",
    )
    paper.table(
        pd.DataFrame({
            "Input": [predictor.FEATURE_LABELS[f] for f in predictor.FEATURE_COLUMNS],
            game["away_team"]: [float(game["away_features"][f]) for f in predictor.FEATURE_COLUMNS],
            game["home_team"]: [float(game["home_features"][f]) for f in predictor.FEATURE_COLUMNS],
        }),
        "What the model knows about each side: its own offence and its opponent's defence.",
        **{game["away_team"]: ".3f", game["home_team"]: ".3f"},
    )


# =============================================================================
# Season plan
# =============================================================================

def pickem_page() -> None:
    head = paper.start("SEC Pick'em Plan")
    rules = settings_box("college", 16)
    settings = training_box("college")
    season = _season_box(st, 2024)
    with st.spinner("Loading the season schedule..."):
        schedule = load_schedule_only(season)
    try:
        current = predictor.get_default_week(schedule, season)
    except ValueError:
        current = 1
    current = min(max(int(current), rules.first_week), rules.last_week)
    week = int(st.selectbox(
        "Plan beginning with", [w for w in rules.weeks if w >= current],
        format_func=lambda w: f"Week {w}" + (" (two picks)" if w in rules.double_weeks else ""),
    ))

    used_names = []
    if rules.once_only:
        used_names = st.multiselect(
            "SEC teams already used this season", sorted(name for name, _ in SEC_TEAMS.values()),
            help=(
                "These teams are removed from every future recommendation because "
                "the league only allows each team to be selected once."
            ),
        )
    used = {TEAM_NAME_TO_ID[name] for name in used_names}
    previous = rules.picks_between(rules.first_week, week - 1)
    if rules.once_only and len(used) != previous:
        st.warning(
            f"Entering Week {week}, the league format normally implies {previous} team selections have "
            f"already been used. You currently selected {len(used)}. The optimizer will use your "
            "selected list exactly as entered."
        )

    slots = rules.picks_between(week, rules.last_week)
    remaining = len(SEC_TEAMS) - len(used)
    columns = st.columns(3)
    columns[0].metric("Remaining pick slots", slots)
    columns[1].metric("Unused SEC teams", remaining)
    columns[2].metric("Double-pick weeks remaining", sum(w >= week for w in rules.double_weeks))
    if rules.once_only and remaining < slots:
        st.error(
            "There are fewer unused SEC teams than required remaining pick slots. "
            "Remove one or more teams from the already-used list."
        )
        st.stop()

    title = f"SEC Pick'em Plan from Week {week}, {season}"
    head.write(title)
    made = college_week(season, week, settings)
    if made is None:
        untrained_week(season, week, settings)
        st.stop()
    games = made.games[~made.games["completed"] & (made.games["week"] <= rules.last_week)]
    if games.empty:
        st.info(
            f"Every SEC game from Week {week} to Week {rules.last_week} has been played, so there is nothing "
            "left to plan. The Survival Planner can replay an earlier week."
        )
        st.stop()
    probabilities = win_probability_table(games, made.bundle)
    try:
        survival, plan = optimize_plan(probabilities, rules, week, rules.last_week, used)
    except ValueError as error:
        st.error(str(error))
        st.stop()

    table = recommendation_table(plan, probabilities)
    head.write(title, (
        f"For Week {week} we recommend {table['Recommended Pick(s)'].iloc[0]}. The best remaining plan survives through "
        f"Week {rules.last_week} with probability {paper.percent(survival, 1)}. {accuracy_line(made.bundle)}"
    ))
    paper.section("Recommended plan")
    plan_table(table, "The plan with the highest chance of surviving every remaining week. In a week with two picks, both must win.")
    paper.section("Win chances")
    with st.expander("All modeled SEC win probabilities by week"):
        show_probabilities(probabilities)
    paper.section("Method")
    st.markdown(
        r"""
The plan does not simply take the largest favourite every week. Using a team now removes it from
every later week, so all remaining weeks are searched together, and a strong team may be saved for
a week with worse alternatives. If the chosen win chances are $p_1, p_2, \ldots, p_n$, the plan maximises
        """
    )
    st.latex(r"P(\text{survive}) = \prod_{i=1}^{n} p_i, \qquad \text{found as}\quad \max \sum_{i=1}^{n} \log p_i")
    st.warning(
        "The season-survival calculation treats outcomes in different games "
        "as independent. The model captures prediction-error "
        "uncertainty within each game, but it does not model cross-game "
        "correlation such as shared weather or conference-wide shocks. "
        + score_outcomes.precision_note(made.bundle.paired_residuals, made.bundle.all_residuals)
    )


def accuracy_line(bundle) -> str:
    return (
        f"In {bundle.validation_results['shown'].sum():,} held-out team scores of SEC games and bowls, the prediction was off by {bundle.mae:.2f} points on "
        f"average (RMSE {bundle.rmse:.2f})."
    )


def plan_table(table: pd.DataFrame, caption: str) -> None:
    paper.table(paper.percents(table), caption)


def show_probabilities(probabilities: pd.DataFrame) -> None:
    st.dataframe(
        pd.DataFrame({
            "Week": probabilities["week"],
            "Team": probabilities["team"],
            "Opponent": probabilities["opponent"],
            "Location": probabilities["location"],
            # Kept as numbers so the column sorts; capped because no chance here is certain.
            "Win %": (100 * probabilities["win_probability"]).clip(0.1, 99.9).round(1),
            "Expected Score": probabilities["expected_points"].round(1),
            "Opponent Expected": probabilities["opponent_expected_points"].round(1),
        }),
        hide_index=True, width="stretch",
    )
