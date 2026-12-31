from __future__ import annotations

import gc

import pandas as pd
import streamlit as st

import predictor_core_gpu as predictor
import score_outcomes
from cfb_data import load_schedule
from pickem import optimize_plan, recommendation_table
from pickem_settings import settings_box
from survival_plan import (
    DEFAULT_LOOKBACK_GAMES,
    SEC_TEAMS,
    TEAM_NAME_TO_ID,
    TRAIN_START_SEASON,
    build_weekly_win_probabilities,
)


# =============================================================================
# Lightweight schedule loading
# =============================================================================

@st.cache_data(ttl=3600, show_spinner=False)
def load_schedule_only(season: int) -> pd.DataFrame:
    return load_schedule([int(season)], predictor.normalize_schedule)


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

# Older versions retained complete RandomForestRegressor bundles in
# session_state. Drop them immediately when this version is loaded.
legacy_model_cache = st.session_state.pop("_pickem_model_cache", None)
legacy_result = st.session_state.get("_pickem_result")
if isinstance(legacy_result, dict) and "bundle" in legacy_result:
    st.session_state.pop("_pickem_result", None)
if legacy_model_cache is not None:
    del legacy_model_cache
gc.collect()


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

    training_rows, feature_store_path, appended_feature_rows = (
        predictor.load_incremental_historical_features(
            first_training_season=TRAIN_START_SEASON,
            target_season=int(season),
            target_week=int(planning_start_week),
            lookback_games=int(lookback_games),
            progress_callback=update_data_progress,
        )
    )

    data_progress.progress(
        100,
        text=(
            f"Historical features ready • {len(training_rows):,} rows • "
            f"{appended_feature_rows:,} new rows persisted"
        ),
    )
    st.caption(f"Persistent feature store: `{feature_store_path}`")

    model_progress = st.progress(
        0,
        text="Model training/validation: preparing...",
    )

    def update_model_progress(value: int, message: str) -> None:
        model_progress.progress(
            min(max(int(value), 0), 100),
            text=message,
        )

    # Train only for this explicit optimization request. The completed
    # RandomForestRegressor is never stored in session_state.
    bundle = predictor.train_and_validate_model(
        training_rows,
        progress_callback=update_model_progress,
    )

    model_progress.progress(
        100,
        text=(
            f"Model ready • MAE {bundle.mae:.2f} pts • "
            "forest will be released after probabilities are generated"
        ),
    )

    validation_metrics = {
        "mae": float(bundle.mae),
        "rmse": float(bundle.rmse),
        "r2": float(bundle.r2),
        "validation_rows": int(bundle.validation_rows),
    }
    precision_note = score_outcomes.precision_note(
        bundle.paired_residuals,
        bundle.all_residuals,
    )
    training_rows_count = int(len(training_rows))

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

        # Persist only the small outputs needed to redraw the page. The
        # Random Forest, historical training frame, raw PBP, and schedule are
        # deliberately excluded.
        st.session_state["_pickem_result"] = {
            "key": run_key,
            "probabilities": probabilities,
            "recommendations": recommendations,
            "season_survival": float(season_survival),
            "training_rows_count": training_rows_count,
            "validation_metrics": validation_metrics,
            "precision_note": precision_note,
            "feature_store_path": str(feature_store_path),
        }

    except ValueError as exc:
        st.session_state.pop("_pickem_result", None)
        st.error(str(exc))

    # Release the production forest, its validation data, the historical
    # feature DataFrame, and raw SportsDataverse frames as soon as all model
    # outputs have been materialized.
    del bundle
    del training_rows
    del pbp
    del schedule

    try:
        predictor.load_model_data.clear()
    except Exception:
        pass

    gc.collect()


result = st.session_state.get("_pickem_result")

if result is not None and result.get("key") == run_key:
    recommendations = result["recommendations"]
    probabilities = result["probabilities"]
    season_survival = float(result["season_survival"])
    metrics = result["validation_metrics"]

    st.divider()
    st.subheader("Optimal remaining pick plan")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Estimated survival",
        f"{100 * season_survival:.2f}%",
    )
    m2.metric(
        "Validation MAE",
        f"{metrics['mae']:.2f} pts",
    )
    m3.metric(
        "Validation RMSE",
        f"{metrics['rmse']:.2f} pts",
    )
    m4.metric(
        "Training rows",
        f'{int(result["training_rows_count"]):,}',
    )

    st.caption(
        f"Persistent feature store: `{result['feature_store_path']}` • "
        "Random Forest released after probability generation"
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

$$
P(\text{survive}) = \prod_{i=1}^{n} p_i
$$

The optimizer works with logarithms for numerical stability:

$$
\max \sum_{i=1}^{n} \log(p_i)
$$

This is mathematically equivalent to maximizing the product above.
            """
        )

    st.warning(
        "The season-survival calculation treats outcomes in different games "
        "as independent. The model captures prediction-error "
        "uncertainty within each game, but it does not model cross-game "
        "correlation such as shared weather or conference-wide shocks. "
        + result["precision_note"]
    )

elif not execute:
    st.caption(
        "Set the already-used teams and lookback window, then click "
        "**Execute training & optimize picks**. Historical features are read "
        "from the persistent Parquet store when available. The Random Forest "
        "is trained only for the explicit optimization run and is released "
        "immediately after the probability table is produced."
    )
