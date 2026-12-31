from __future__ import annotations


import pandas as pd
import streamlit as st

import predictor_core as predictor
import score_outcomes
from cfb_data import load_schedule
from pickem import optimize_plan, recommendation_table
from pickem_settings import settings_box
from survival_plan import (
    DEFAULT_LOOKBACK_GAMES,
    SEC_TEAMS,
    TEAM_NAME_TO_ID,
    TRAIN_START_SEASON,
)


# =============================================================================
# Lightweight schedule loading
# =============================================================================

@st.cache_data(ttl=3600, show_spinner=False)
def load_schedule_only(season: int) -> pd.DataFrame:
    return load_schedule([int(season)], predictor.normalize_schedule)


# =============================================================================
# Probability generation
# =============================================================================

def build_weekly_win_probabilities(
    pbp: pd.DataFrame,
    schedule: pd.DataFrame,
    bundle: predictor.ModelBundle,
    season: int,
    planning_start_week: int,
    last_week: int,
    lookback_games: int,
    progress_callback=None,
) -> pd.DataFrame:
    """Create one win-probability row for every SEC team/game from the planning week to the last.

    Team features are frozen at the beginning of planning_start_week. This means
    the optimizer does not pretend to know statistics from future games.
    """

    context = predictor.make_feature_context(pbp)
    rows: list[dict] = []

    weeks = [
        week
        for week in range(int(planning_start_week), int(last_week) + 1)
        if week >= int(planning_start_week)
    ]

    total_weeks = max(len(weeks), 1)

    for week_number, week in enumerate(weeks, start=1):
        games = predictor.get_sec_week_games(
            schedule,
            int(season),
            int(week),
        )

        for game in games.itertuples(index=False):
            # A team cannot be selected after its game is already final.
            if bool(game.completed):
                continue

            home_id = int(game.home_id)
            away_id = int(game.away_id)

            # IMPORTANT: features are frozen "as of" the planning start week,
            # rather than using a different future cutoff for every target week.
            home_features = predictor.build_feature_row(
                context,
                offense_team=home_id,
                defense_team=away_id,
                is_home=True,
                season=int(season),
                week=int(planning_start_week),
                lookback_games=int(lookback_games),
            )

            away_features = predictor.build_feature_row(
                context,
                offense_team=away_id,
                defense_team=home_id,
                is_home=False,
                season=int(season),
                week=int(planning_start_week),
                lookback_games=int(lookback_games),
            )

            home_X = pd.DataFrame(
                [home_features],
                columns=predictor.FEATURE_COLUMNS,
            )
            away_X = pd.DataFrame(
                [away_features],
                columns=predictor.FEATURE_COLUMNS,
            )

            expected_home = max(
                0.0,
                float(bundle.model.predict(home_X)[0]),
            )
            expected_away = max(
                0.0,
                float(bundle.model.predict(away_X)[0]),
            )

            home_scores, away_scores = score_outcomes.game_outcomes(
                expected_home=expected_home,
                expected_away=expected_away,
                bundle=bundle,
            )

            home_win, away_win, tie_prob = score_outcomes.game_probabilities(
                home_scores,
                away_scores,
            )

            # College football games do not end in ties. Our integer
            # outcomes can have equal scores, so split that artifact evenly.
            home_probability = float(home_win + 0.5 * tie_prob)
            away_probability = float(away_win + 0.5 * tie_prob)

            if home_id in SEC_TEAMS:
                rows.append(
                    {
                        "week": int(week),
                        "team_id": home_id,
                        "team": SEC_TEAMS[home_id][0],
                        "opponent_id": away_id,
                        "opponent": (
                            SEC_TEAMS[away_id][0]
                            if away_id in SEC_TEAMS
                            else str(game.away_team)
                        ),
                        "location": "Home",
                        "game_id": int(game.game_id),
                        "win_probability": home_probability,
                        "expected_points": expected_home,
                        "opponent_expected_points": expected_away,
                    }
                )

            if away_id in SEC_TEAMS:
                rows.append(
                    {
                        "week": int(week),
                        "team_id": away_id,
                        "team": SEC_TEAMS[away_id][0],
                        "opponent_id": home_id,
                        "opponent": (
                            SEC_TEAMS[home_id][0]
                            if home_id in SEC_TEAMS
                            else str(game.home_team)
                        ),
                        "location": "Away",
                        "game_id": int(game.game_id),
                        "win_probability": away_probability,
                        "expected_points": expected_away,
                        "opponent_expected_points": expected_home,
                    }
                )

        if progress_callback is not None:
            progress_callback(
                int(100 * week_number / total_weeks),
                (
                    f"Generating weekly win probabilities: "
                    f"Week {week} ({week_number}/{total_weeks})"
                ),
            )

    if not rows:
        return pd.DataFrame(
            columns=[
                "week",
                "team_id",
                "team",
                "opponent_id",
                "opponent",
                "location",
                "game_id",
                "win_probability",
                "expected_points",
                "opponent_expected_points",
            ]
        )

    return (
        pd.DataFrame(rows)
        .sort_values(
            ["week", "win_probability", "team"],
            ascending=[True, False, True],
        )
        .reset_index(drop=True)
    )


# =============================================================================
# Streamlit page
# =============================================================================

st.title("🏆 SEC Fantasy Pick'em Optimizer")

st.caption(
    "Choose the sequence of SEC teams that maximizes the model-estimated "
    "probability of surviving the remaining regular season."
)

rules = settings_box("college", 16)

season = st.number_input(
    "Season",
    min_value=2024,
    max_value=predictor.DEFAULT_SEASON + 1,
    value=predictor.DEFAULT_SEASON,
    step=1,
)

with st.spinner("Loading the season schedule..."):
    schedule_preview = load_schedule_only(int(season))

try:
    current_week = predictor.get_default_week(
        schedule_preview,
        int(season),
    )
except ValueError:
    current_week = 1

current_week = min(max(int(current_week), rules.first_week), rules.last_week)

planning_start_week = st.selectbox(
    "Plan beginning with",
    options=[
        week
        for week in rules.weeks
        if week >= current_week
    ],
    index=0,
    format_func=lambda week: (
        f"Week {week}"
        + (" — TWO PICKS" if week in rules.double_weeks else "")
    ),
)

team_names = [
    SEC_TEAMS[team_id][0]
    for team_id in sorted(
        SEC_TEAMS,
        key=lambda tid: SEC_TEAMS[tid][0],
    )
]

already_used_names = []
if rules.once_only:
    already_used_names = st.multiselect(
        "SEC teams already used this season",
        options=team_names,
        help=(
            "These teams are removed from every future recommendation because "
            "the league only allows each team to be selected once."
        ),
    )

already_used_ids = {
    TEAM_NAME_TO_ID[name]
    for name in already_used_names
}

expected_previous_picks = rules.picks_between(rules.first_week, int(planning_start_week) - 1)

if rules.once_only and len(already_used_ids) != expected_previous_picks:
    st.warning(
        f"Entering Week {int(planning_start_week)}, the league format normally "
        f"implies {expected_previous_picks} team selections have already been "
        f"used. You currently selected {len(already_used_ids)}. The optimizer "
        f"will use your selected list exactly as entered."
    )

lookback_games = st.slider(
    "Recent games used to build team features",
    min_value=3,
    max_value=15,
    value=DEFAULT_LOOKBACK_GAMES,
)

remaining_slots = sum(
    rules.picks(week)
    for week in rules.weeks
    if week >= int(planning_start_week)
)

remaining_teams = len(SEC_TEAMS) - len(already_used_ids)

c1, c2, c3 = st.columns(3)
c1.metric("Remaining pick slots", remaining_slots)
c2.metric("Unused SEC teams", remaining_teams)
c3.metric(
    "Double-pick weeks remaining",
    sum(
        1
        for week in rules.double_weeks
        if week >= int(planning_start_week)
    ),
)

if rules.once_only and remaining_teams < remaining_slots:
    st.error(
        "There are fewer unused SEC teams than required remaining pick slots. "
        "Remove one or more teams from the already-used list."
    )
    st.stop()

run_key = (
    int(season),
    int(planning_start_week),
    int(lookback_games),
    tuple(sorted(already_used_ids)),
    rules,
)

execute = st.button(
    "Execute training & optimize picks",
    type="primary",
    use_container_width=True,
)

if execute:
    st.session_state["_pickem_active_key"] = run_key

    data_progress = st.progress(
        0,
        text="Historical features: preparing...",
    )

    def update_data_progress(value: int, message: str) -> None:
        data_progress.progress(
            min(max(int(value), 0), 100),
            text=message,
        )

    with st.spinner("Loading SportsDataverse play-by-play..."):
        pbp, schedule = predictor.load_model_data(
            TRAIN_START_SEASON,
            int(season),
        )

    # Historical feature rows are expensive. Build them once per model setup,
    # then keep the completed DataFrame in session_state.
    historical_key = (
        TRAIN_START_SEASON,
        int(season),
        int(planning_start_week),
        int(lookback_games),
    )

    historical_cache = st.session_state.setdefault(
        "_pickem_historical_cache",
        {},
    )

    if historical_key in historical_cache:
        training_rows = historical_cache[
            historical_key
        ].copy()

        data_progress.progress(
            100,
            text=(
                f"Historical training data loaded from session cache • "
                f"{len(training_rows):,} rows"
            ),
        )
    else:
        training_rows = predictor.build_historical_training_rows(
            first_training_season=TRAIN_START_SEASON,
            target_season=int(season),
            target_week=int(planning_start_week),
            lookback_games=int(lookback_games),
            progress_callback=update_data_progress,
        )

        historical_cache[
            historical_key
        ] = training_rows.copy()

        data_progress.progress(
            100,
            text=(
                f"Historical training data complete • "
                f"{len(training_rows):,} rows"
            ),
        )

    model_cache = st.session_state.setdefault(
        "_pickem_model_cache",
        {},
    )

    model_progress = st.progress(
        0,
        text="Model training/validation: preparing...",
    )

    def update_model_progress(value: int, message: str) -> None:
        model_progress.progress(
            min(max(int(value), 0), 100),
            text=message,
        )

    if historical_key in model_cache:
        bundle = model_cache[historical_key]
        model_progress.progress(
            100,
            text=(
                f"Trained model loaded from session cache • "
                f"MAE {bundle.mae:.2f} pts"
            ),
        )
    else:
        bundle = predictor.train_and_validate_model(
            training_rows,
            progress_callback=update_model_progress,
        )
        model_cache[historical_key] = bundle

    probability_progress = st.progress(
        0,
        text="Calculating win probabilities for the remaining schedule...",
    )

    def update_probability_progress(
        value: int,
        message: str,
    ) -> None:
        probability_progress.progress(
            min(max(int(value), 0), 100),
            text=message,
        )

    probabilities = build_weekly_win_probabilities(
        pbp=pbp,
        schedule=schedule,
        bundle=bundle,
        season=int(season),
        planning_start_week=int(planning_start_week),
        last_week=rules.last_week,
        lookback_games=int(lookback_games),
        progress_callback=update_probability_progress,
    )

    probability_progress.progress(
        100,
        text=(
            f"Weekly win probabilities complete • "
            f"{len(probabilities):,} SEC team-game probabilities"
        ),
    )

    try:
        season_survival, plan = optimize_plan(
            probabilities=probabilities,
            rules=rules,
            start_week=int(planning_start_week),
            end_week=rules.last_week,
            used_team_ids=already_used_ids,
        )

        recommendations = recommendation_table(
            plan,
            probabilities,
        )

        st.session_state["_pickem_cpu_result"] = {
            "key": run_key,
            "historical_key": historical_key,
            "bundle": bundle,
            "probabilities": probabilities,
            "recommendations": recommendations,
            "season_survival": season_survival,
            "training_rows_count": len(training_rows),
        }

    except ValueError as exc:
        st.session_state.pop("_pickem_cpu_result", None)
        st.error(str(exc))


result = st.session_state.get("_pickem_cpu_result")

if result is not None and result.get("key") == run_key:
    bundle = result["bundle"]
    recommendations = result["recommendations"]
    probabilities = result["probabilities"]
    season_survival = float(result["season_survival"])

    st.divider()
    st.subheader("Optimal remaining pick plan")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Estimated survival",
        f"{100 * season_survival:.2f}%",
    )
    m2.metric(
        "Validation MAE",
        f"{bundle.mae:.2f} pts",
    )
    m3.metric(
        "Validation RMSE",
        f"{bundle.rmse:.2f} pts",
    )
    m4.metric(
        "Training rows",
        f'{int(result["training_rows_count"]):,}',
    )

    st.dataframe(
        recommendations,
        hide_index=True,
        use_container_width=True,
    )

    st.caption(
        "The optimizer maximizes the product of the selected team win "
        "probabilities across the remaining season. On two-pick weeks, both "
        "teams must win, so that week's survival probability is the product "
        "of the two modeled win probabilities."
    )

    with st.expander("All modeled SEC win probabilities by week"):
        display = probabilities.copy()
        display["Win %"] = (
            100 * display["win_probability"]
        ).round(1)
        display["Expected Score"] = display[
            "expected_points"
        ].round(1)
        display["Opponent Expected"] = display[
            "opponent_expected_points"
        ].round(1)

        st.dataframe(
            display[
                [
                    "week",
                    "team",
                    "opponent",
                    "location",
                    "Win %",
                    "Expected Score",
                    "Opponent Expected",
                ]
            ].rename(
                columns={
                    "week": "Week",
                    "team": "Team",
                    "opponent": "Opponent",
                    "location": "Location",
                }
            ),
            hide_index=True,
            use_container_width=True,
        )

    with st.expander("Why this is not a greedy picker"):
        st.markdown(
            r"""
The page does **not** simply take the largest favorite every week.

Using a team this week removes it from every later week. The optimizer therefore
searches the remaining season jointly and may save a very strong team for a
future week where the alternatives are much worse.

If the selected weekly probabilities are $p_1, p_2, \ldots, p_n$, the
estimated probability of surviving the whole plan is:

\[
P(\text{survive}) = \prod_{i=1}^{n} p_i
\]

The optimizer works with logarithms for numerical stability:

\[
\max \sum_{i=1}^{n} \log(p_i)
\]

This is mathematically equivalent to maximizing the product above.
            """
        )

    st.warning(
        "The season-survival calculation treats outcomes in different games "
        "as independent. The model captures prediction-error "
        "uncertainty within each game, but it does not model cross-game "
        "correlation such as shared weather or conference-wide shocks. "
        + score_outcomes.precision_note(
            bundle.paired_residuals,
            bundle.all_residuals,
        )
    )

elif not execute:
    st.caption(
        "Set the already-used teams and lookback window, then click "
        "**Execute training & optimize picks**. The expensive historical "
        "feature data and trained model are retained in this Streamlit session "
        "for the same settings."
    )
