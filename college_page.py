"""What the college pages share: one cached report, the score page and the pick'em page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import college_report
import predictor_core_gpu as predictor
import score_outcomes
from cfb_data import load_schedule
from data_watch import data_line, data_version, first_seen
from pickem import optimize_plan, recommendation_table
from pickem_settings import settings_box
from survival_plan import SEC_TEAMS, TEAM_NAME_TO_ID, build_sec_rankings, win_probability_table
from training_box import model_panel, show_changes, training_box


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


@st.cache_data(show_spinner=False, max_entries=8)
def _rankings(season: int, week: int, lookback: int, first: int, version) -> pd.DataFrame:
    return build_sec_rankings(_data(first, season, version).context, season, week, lookback)


def college_week(season: int, week: int, settings) -> college_report.CollegeWeek | None:
    """This week from the last trained model, or None if it hasn't been trained."""
    first = college_report.first_season(settings, season)
    seasons = tuple(predictor.college_seasons(first, season))
    version = data_version("college", seasons)

    def train(previous, progress):
        progress(2, "Loading games and plays...")
        college_report.train(_data(first, season, version), season, week, settings, previous, progress)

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


def rankings(season: int, week: int, settings) -> pd.DataFrame:
    """Needs no training, so it always uses the newest data and the current settings."""
    first = college_report.first_season(settings, season)
    return _rankings(season, week, settings.lookback_games, first, data_version("college", predictor.college_seasons(first, season)))


def untrained_week(season: int, week: int, settings) -> None:
    """What can be shown before a model has been trained."""
    schedule = load_schedule_only(season)
    games = predictor.get_sec_week_games(schedule, season, week)
    st.subheader(f"SEC games in Week {week}")
    st.dataframe(
        pd.DataFrame({
            "Away": games["away_team"], "Home": games["home_team"],
            "Kickoff": games["start_date"].dt.tz_convert(None),
            "Final": [
                f"{int(a)}-{int(h)}" if pd.notna(a) and pd.notna(h) else "" for a, h in
                zip(games["away_score"], games["home_score"])
            ],
        }),
        hide_index=True, width="stretch",
    )
    st.subheader(f"SEC ranking entering Week {week}")
    with st.spinner("Ranking the teams..."):
        st.dataframe(rankings(season, week, settings), hide_index=True, width="stretch")


def _season_box(where, minimum: int) -> int:
    return int(where.number_input(
        "Season", min_value=minimum, max_value=predictor.DEFAULT_SEASON + 1, value=predictor.DEFAULT_SEASON, step=1
    ))


# =============================================================================
# Weekly scores
# =============================================================================

def score_page() -> None:
    st.title("🏈 SEC Weekly Score Probability Model")
    st.caption(
        "Custom regression model trained on SportsDataverse CFB play-by-play features. "
        "Score probabilities use every prediction error on chronologically held-out games."
    )
    settings = training_box("college")
    season = _season_box(st.sidebar, 2023)
    with st.spinner("Loading the season schedule..."):
        schedule = load_schedule_only(season)
    weeks = sorted(schedule["week"].dropna().astype(int).unique().tolist())
    if not weeks:
        st.error(f"No weeks were found for the {season} season.")
        st.stop()
    current = predictor.get_default_week(schedule, season)
    week = int(st.sidebar.selectbox("Week", weeks, index=weeks.index(current) if current in weeks else 0))

    made = college_week(season, week, settings)
    if made is None:
        untrained_week(season, week, settings)
        st.stop()
    bundle = made.bundle

    st.subheader("Model validation")
    columns = st.columns(4)
    columns[0].metric("Validation MAE", f"{bundle.mae:.2f} pts")
    columns[1].metric("Validation RMSE", f"{bundle.rmse:.2f} pts")
    columns[2].metric("Validation R²", f"{bundle.r2:.3f}")
    columns[3].metric("Historical feature rows", f"{made.record.rows:,}")
    st.caption(
        f"Validation used {bundle.validation_rows:,} scoring rows from the newest held-out "
        f"historical games; the model was then refit on all {made.record.rows:,} rows. "
        "Score probabilities use only the held-out residuals, not training errors."
    )
    with st.expander("Feature importance"):
        st.dataframe(made.importance, hide_index=True, width="stretch")
    with st.expander("Validation predictions"):
        st.dataframe(
            bundle.validation_results.round({"predicted_points": 1, "residual": 1}), hide_index=True, width="stretch"
        )

    predictions = made.matchups
    if predictions.empty:
        st.warning(f"No SEC-related games were found for {season} Week {week}.")
        st.stop()
    home_win, away_win, _ = score_outcomes.game_probabilities_batch(*score_outcomes.games_outcomes(
        predictions["expected_home_score"], predictions["expected_away_score"], bundle
    ))
    st.subheader(f"SEC Week {week} predictions")
    st.dataframe(
        pd.DataFrame([
            {
                "Away": game.away_team,
                "Home": game.home_team,
                "Away expected": round(float(game.expected_away_score), 1),
                "Home expected": round(float(game.expected_home_score), 1),
                "Away win %": round(100 * float(away_win[index]), 1),
                "Home win %": round(100 * float(home_win[index]), 1),
                "Completed": bool(game.completed),
                "Actual": (
                    f"{int(game.away_score)}-{int(game.home_score)}"
                    if bool(game.completed) and pd.notna(game.away_score) and pd.notna(game.home_score) else ""
                ),
            }
            for index, game in enumerate(predictions.itertuples(index=False))
        ]),
        hide_index=True, width="stretch",
    )

    labels = {int(row.game_id): f"{row.away_team} @ {row.home_team}" for row in predictions.itertuples(index=False)}
    chosen = st.selectbox("Select matchup", list(labels), format_func=labels.get)
    _matchup(predictions[predictions["game_id"] == chosen].iloc[0], bundle)
    st.caption(
        "These are model probabilities, not sportsbook odds. The regression learns expected points "
        "from historical team/opponent features, and the displayed score probabilities come from "
        "out-of-sample historical prediction errors."
    )
    st.caption(score_outcomes.precision_note(bundle.paired_residuals, bundle.all_residuals))


def _matchup(game: pd.Series, bundle) -> None:
    home_scores, away_scores = score_outcomes.game_outcomes(
        float(game["expected_home_score"]), float(game["expected_away_score"]), bundle
    )
    home_win, away_win, tie = score_outcomes.game_probabilities(home_scores, away_scores)
    sides = (
        (game["away_team"], game["expected_away_score"], away_win, away_scores),
        (game["home_team"], game["expected_home_score"], home_win, home_scores),
    )
    st.header(f'{game["away_team"]} @ {game["home_team"]}')
    columns = st.columns(4)
    for place, (team, expected, win, _) in enumerate(sides):
        columns[place].metric(f"{team} expected score", f"{expected:.1f}")
        columns[place + 2].metric(f"{team} win", f"{100 * win:.1f}%")
    if tie > 0:
        st.caption(f"Regulation-score ties: {100 * tie:.1f}%")

    for column, (team, _, _, scores) in zip(st.columns(2), sides):
        column.subheader(team)
        column.bar_chart(score_outcomes.score_distribution(scores), x="Score", y="Probability")
        column.write(
            f"80% range: {score_outcomes.score_percentile(scores, 10):.0f}–"
            f"{score_outcomes.score_percentile(scores, 90):.0f}"
        )

    st.subheader("Most likely exact team scores")
    for column, (_, _, _, scores) in zip(st.columns(2), sides):
        top = score_outcomes.score_distribution(scores).sort_values("Probability", ascending=False).head(12)
        column.dataframe(
            top.assign(Probability=(100 * top["Probability"]).round(2)), hide_index=True, width="stretch"
        )

    st.subheader("Most likely exact final scores")
    st.caption("Finals with the same probability are listed by score.")
    finals = score_outcomes.likely_final_scores(home_scores, away_scores)
    finals["Probability"] = (100 * finals["Probability"]).round(3)
    st.dataframe(
        finals.rename(columns={
            "Away": f'{game["away_team"]} score', "Home": f'{game["home_team"]} score', "Probability": "Probability %",
        }),
        hide_index=True, width="stretch",
    )
    with st.expander("Features used for this matchup"):
        st.dataframe(
            pd.DataFrame({
                "Feature": predictor.FEATURE_COLUMNS,
                game["away_team"]: [game["away_features"][f] for f in predictor.FEATURE_COLUMNS],
                game["home_team"]: [game["home_features"][f] for f in predictor.FEATURE_COLUMNS],
            }),
            hide_index=True, width="stretch",
        )


# =============================================================================
# Season plan
# =============================================================================

def pickem_page() -> None:
    st.title("🏆 SEC Fantasy Pick'em Optimizer")
    st.caption(
        "Choose the sequence of SEC teams that maximizes the model-estimated "
        "probability of surviving the remaining regular season."
    )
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
        format_func=lambda w: f"Week {w}" + (" — TWO PICKS" if w in rules.double_weeks else ""),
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

    st.divider()
    st.subheader("Optimal remaining pick plan")
    columns = st.columns(4)
    columns[0].metric("Estimated survival", f"{100 * survival:.2f}%")
    columns[1].metric("Validation MAE", f"{made.bundle.mae:.2f} pts")
    columns[2].metric("Validation RMSE", f"{made.bundle.rmse:.2f} pts")
    columns[3].metric("Training rows", f"{made.record.rows:,}")
    st.dataframe(recommendation_table(plan, probabilities), hide_index=True, width="stretch")
    st.caption(
        "The optimizer maximizes the product of the selected team win "
        "probabilities across the remaining season. On two-pick weeks, both "
        "teams must win, so that week's survival probability is the product "
        "of the two modeled win probabilities."
    )
    with st.expander("All modeled SEC win probabilities by week"):
        show_probabilities(probabilities)
    with st.expander("Why this is not a greedy picker"):
        st.markdown(
            r"""
The page does **not** simply take the largest favorite every week.

Using a team this week removes it from every later week. The optimizer therefore
searches the remaining season jointly and may save a very strong team for a
future week where the alternatives are much worse.

If the selected weekly probabilities are $p_1, p_2, \ldots, p_n$, the
estimated probability of surviving the whole plan is:

$$P(\text{survive}) = \prod_{i=1}^{n} p_i$$

The optimizer works with logarithms for numerical stability, which is
mathematically equivalent:

$$\max \sum_{i=1}^{n} \log(p_i)$$
            """
        )
    st.warning(
        "The season-survival calculation treats outcomes in different games "
        "as independent. The model captures prediction-error "
        "uncertainty within each game, but it does not model cross-game "
        "correlation such as shared weather or conference-wide shocks. "
        + score_outcomes.precision_note(made.bundle.paired_residuals, made.bundle.all_residuals)
    )


def show_probabilities(probabilities: pd.DataFrame) -> None:
    st.dataframe(
        pd.DataFrame({
            "Week": probabilities["week"],
            "Team": probabilities["team"],
            "Opponent": probabilities["opponent"],
            "Location": probabilities["location"],
            "Win %": (100 * probabilities["win_probability"]).round(1),
            "Expected Score": probabilities["expected_points"].round(1),
            "Opponent Expected": probabilities["opponent_expected_points"].round(1),
        }),
        hide_index=True, width="stretch",
    )
