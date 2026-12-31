from __future__ import annotations

from datetime import datetime, timezone
import gc
import html
import math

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
    build_recommended_pick_score_charts,
    build_sec_rankings,
    build_weekly_win_probabilities,
    score_prediction_table,
)


# =============================================================================
# Lightweight setup helpers
# =============================================================================

@st.cache_data(ttl=3600, show_spinner=False)
def load_schedule_only(season: int) -> pd.DataFrame:
    return load_schedule([int(season)], predictor.normalize_schedule)


# =============================================================================
# Recommended-pick score charts
# =============================================================================

def _score_distribution_svg(chart: dict) -> str:
    """Render winner (blue) and loser (red) on one print-safe SVG chart."""
    comparison = chart["comparison_distribution"].copy()
    if comparison.empty:
        return "<p>No score distribution is available.</p>"

    winner_team = str(chart["winner_team"])
    loser_team = str(chart["loser_team"])

    comparison["Score"] = pd.to_numeric(
        comparison["Score"], errors="coerce"
    )
    comparison[winner_team] = pd.to_numeric(
        comparison[winner_team], errors="coerce"
    )
    comparison[loser_team] = pd.to_numeric(
        comparison[loser_team], errors="coerce"
    )
    comparison = comparison.dropna().sort_values("Score")
    if comparison.empty:
        return "<p>No score distribution is available.</p>"

    scores = comparison["Score"].to_numpy(dtype=float)
    winner_probabilities = comparison[winner_team].to_numpy(dtype=float)
    loser_probabilities = comparison[loser_team].to_numpy(dtype=float)

    width = 760.0
    height = 270.0
    left = 46.0
    right = 12.0
    top = 38.0
    bottom = 38.0
    plot_width = width - left - right
    plot_height = height - top - bottom

    score_min = float(scores.min())
    score_max = float(scores.max())
    score_span = max(score_max - score_min + 1.0, 1.0)
    max_probability = max(
        float(winner_probabilities.max()),
        float(loser_probabilities.max()),
        1e-9,
    )

    bucket_width = plot_width / score_span
    bar_width = max(bucket_width * 0.40, 1.0)

    winner_bars = []
    loser_bars = []
    for score, winner_probability, loser_probability in zip(
        scores,
        winner_probabilities,
        loser_probabilities,
    ):
        center_x = (
            left
            + ((float(score) - score_min + 0.5) / score_span)
            * plot_width
        )

        winner_height = (
            float(winner_probability) / max_probability
        ) * plot_height
        winner_y = top + plot_height - winner_height
        winner_bars.append(
            f'<rect x="{center_x - bar_width:.2f}" '
            f'y="{winner_y:.2f}" width="{bar_width:.2f}" '
            f'height="{winner_height:.2f}" fill="#4c78a8" '
            f'fill-opacity="0.90" />'
        )

        loser_height = (
            float(loser_probability) / max_probability
        ) * plot_height
        loser_y = top + plot_height - loser_height
        loser_bars.append(
            f'<rect x="{center_x:.2f}" '
            f'y="{loser_y:.2f}" width="{bar_width:.2f}" '
            f'height="{loser_height:.2f}" fill="#d62728" '
            f'fill-opacity="0.82" />'
        )

    tick_values = []
    start_tick = int(math.floor(score_min / 10.0) * 10)
    end_tick = int(math.ceil(score_max / 10.0) * 10)
    for value in range(start_tick, end_tick + 1, 10):
        if score_min <= value <= score_max:
            tick_values.append(value)
    if not tick_values:
        tick_values = [int(round(score_min)), int(round(score_max))]
    tick_values = sorted(set(tick_values))

    x_ticks = []
    for value in tick_values:
        x = left + (
            (float(value) - score_min + 0.5) / score_span
        ) * plot_width
        x_ticks.append(
            f'<line x1="{x:.2f}" y1="{top + plot_height:.2f}" '
            f'x2="{x:.2f}" y2="{top + plot_height + 4:.2f}" '
            f'stroke="#444" stroke-width="1" />'
            f'<text x="{x:.2f}" y="{height - 12:.2f}" '
            f'text-anchor="middle" font-size="11">{value}</text>'
        )

    y_ticks = []
    for fraction in (0.0, 0.5, 1.0):
        probability = max_probability * fraction
        y = top + plot_height - fraction * plot_height
        y_ticks.append(
            f'<line x1="{left - 4:.2f}" y1="{y:.2f}" '
            f'x2="{width - right:.2f}" y2="{y:.2f}" '
            f'stroke="#ddd" stroke-width="1" />'
            f'<text x="{left - 7:.2f}" y="{y + 4:.2f}" '
            f'text-anchor="end" font-size="10">'
            f'{100 * probability:.1f}%</text>'
        )

    winner_label = html.escape(winner_team)
    loser_label = html.escape(loser_team)
    matchup = html.escape(str(chart["matchup"]))

    legend = (
        f'<rect x="{left:.2f}" y="8" width="11" height="11" '
        f'fill="#4c78a8" />'
        f'<text x="{left + 16:.2f}" y="18" font-size="11">'
        f'{winner_label} — projected winner '
        f'({100 * float(chart["winner_win_probability"]):.1f}%)'
        f'</text>'
        f'<rect x="{left + 300:.2f}" y="8" width="11" height="11" '
        f'fill="#d62728" />'
        f'<text x="{left + 316:.2f}" y="18" font-size="11">'
        f'{loser_label} — projected loser '
        f'({100 * float(chart["loser_win_probability"]):.1f}%)'
        f'</text>'
    )

    return (
        f'<div class="score-chart-block">'
        f'<h3>{matchup} score distributions</h3>'
        f'<p class="muted">'
        f'<strong style="color:#4c78a8">{winner_label}</strong>: '
        f'expected {float(chart["winner_expected_score"]):.1f}, '
        f'80% range {float(chart["winner_p10"]):.0f}–'
        f'{float(chart["winner_p90"]):.0f} &nbsp;|&nbsp; '
        f'<strong style="color:#d62728">{loser_label}</strong>: '
        f'expected {float(chart["loser_expected_score"]):.1f}, '
        f'80% range {float(chart["loser_p10"]):.0f}–'
        f'{float(chart["loser_p90"]):.0f}'
        f'</p>'
        f'<svg viewBox="0 0 {int(width)} {int(height)}" '
        f'role="img" aria-label="{matchup} score distributions">'
        + legend
        + "".join(y_ticks)
        + "".join(winner_bars)
        + "".join(loser_bars)
        + f'<line x1="{left:.2f}" y1="{top + plot_height:.2f}" '
          f'x2="{width - right:.2f}" y2="{top + plot_height:.2f}" '
          f'stroke="#444" stroke-width="1" />'
        + "".join(x_ticks)
        + f'<text x="{left + plot_width / 2:.2f}" y="{height - 1:.2f}" '
          f'text-anchor="middle" font-size="11">Team score</text>'
        + "</svg></div>"
    )


def _recommended_score_charts_html(charts: list[dict]) -> str:
    if not charts:
        return "<p>No recommended-pick score charts are available.</p>"

    rendered = "".join(_score_distribution_svg(chart) for chart in charts)
    return f'<div class="score-chart-grid">{rendered}</div>'


# =============================================================================
# Print-friendly report
# =============================================================================

def _table_html(df: pd.DataFrame) -> str:
    return df.to_html(
        index=False,
        border=0,
        classes="report-table",
        justify="left",
    )


def build_print_report(
    season: int,
    planning_start_week: int,
    goal_week: int,
    last_week: int,
    lookback_games: int,
    already_used_names: list[str],
    rankings: pd.DataFrame,
    score_predictions: pd.DataFrame,
    overall_recommendations: pd.DataFrame,
    goal_recommendations: pd.DataFrame,
    recommended_score_charts: list[dict],
    overall_survival: float,
    goal_survival: float,
    validation_metrics: dict[str, float],
    precision_note: str,
) -> str:
    used_text = (
        ", ".join(html.escape(name) for name in already_used_names)
        if already_used_names
        else "None"
    )
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    score_charts_html = _recommended_score_charts_html(
        recommended_score_charts
    )

    return f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>SEC Pick'em Survival Report</title>
<style>
    :root {{
        font-family: Arial, Helvetica, sans-serif;
        color: #111;
        background: #fff;
    }}
    body {{
        margin: 0 auto;
        max-width: 1100px;
        padding: 28px;
        line-height: 1.30;
    }}
    h1, h2, h3 {{ margin-bottom: 0.35rem; }}
    h3 {{ font-size: 1rem; }}
    .muted {{ color: #555; }}
    .summary {{
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 10px;
        margin: 14px 0 18px;
    }}
    .card {{
        border: 1px solid #bbb;
        border-radius: 8px;
        padding: 10px;
    }}
    .card strong {{
        display: block;
        font-size: 1.25rem;
        margin-top: 3px;
    }}
    .report-table {{
        border-collapse: collapse;
        width: 100%;
        margin: 8px 0 18px;
        font-size: 0.86rem;
    }}
    .report-table th, .report-table td {{
        border: 1px solid #bbb;
        padding: 5px 7px;
        text-align: left;
        vertical-align: top;
    }}
    .report-table th {{ background: #f1f1f1; }}
    .page-break {{
        break-before: page;
        page-break-before: always;
    }}
    .plans-page {{
        break-inside: avoid;
        page-break-inside: avoid;
    }}
    .plans-page .report-table {{
        font-size: 0.75rem;
        margin-bottom: 10px;
    }}
    .plans-page .report-table th,
    .plans-page .report-table td {{
        padding: 3px 5px;
    }}
    .score-chart-grid {{
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 12px;
        align-items: start;
    }}
    .score-chart-grid .score-chart-block:only-child {{
        grid-column: 1 / -1;
        max-width: 760px;
        margin: 0 auto;
        width: 100%;
    }}
    .score-chart-block {{
        border: 1px solid #ccc;
        border-radius: 8px;
        padding: 8px 10px 4px;
        break-inside: avoid;
        page-break-inside: avoid;
    }}
    .score-chart-block p {{
        margin-top: 0;
        font-size: 0.82rem;
    }}
    .score-chart-block svg {{
        display: block;
        width: 100%;
        height: auto;
    }}
    @media print {{
        @page {{ margin: 0.45in; }}
        body {{ max-width: none; padding: 0; }}
        .summary {{ grid-template-columns: repeat(4, 1fr); }}
        h2, h3 {{ break-after: avoid; page-break-after: avoid; }}
        .report-table {{ break-inside: auto; }}
        .report-table tr {{ break-inside: avoid; page-break-inside: avoid; }}
        .plans-page {{
            break-inside: avoid;
            page-break-inside: avoid;
        }}
    }}
</style>
</head>
<body>
<h1>SEC Pick'em Survival Report</h1>
<p class="muted">Generated {generated}</p>

<p>
<strong>Season:</strong> {int(season)} &nbsp;|&nbsp;
<strong>Planning week:</strong> {int(planning_start_week)} &nbsp;|&nbsp;
<strong>Goal survival week:</strong> {int(goal_week)} &nbsp;|&nbsp;
<strong>Lookback:</strong> {int(lookback_games)} games
</p>
<p><strong>Already-used SEC teams:</strong> {used_text}</p>

<div class="summary">
    <div class="card">Overall season survival<strong>{100 * overall_survival:.2f}%</strong></div>
    <div class="card">Survival through Week {int(goal_week)}<strong>{100 * goal_survival:.2f}%</strong></div>
    <div class="card">Validation MAE<strong>{validation_metrics['mae']:.2f} pts</strong></div>
    <div class="card">Validation RMSE<strong>{validation_metrics['rmse']:.2f} pts</strong></div>
</div>

<h2>1. Current SEC Team Ranking</h2>
{_table_html(rankings)}

<div class="page-break"></div>
<section class="plans-page">
<h2>2. Best Overall Survival Plan</h2>
<p>Optimized from Week {int(planning_start_week)} through Week {int(last_week)}.</p>
{_table_html(overall_recommendations)}

<h2>3. Best Plan to Reach Goal Week {int(goal_week)}</h2>
<p>Optimized only through the selected goal horizon.</p>
{_table_html(goal_recommendations)}
</section>

<div class="page-break"></div>
<section class="score-page">
<h2>4. Week {int(planning_start_week)} Score Predictor</h2>
{_table_html(score_predictions)}

<h2>Recommended Pick Score Distribution</h2>
<p class="muted">
Each graph compares both teams in the recommended matchup. Blue is the
model-projected winner and red is the projected loser. Double-pick weeks show
two matchup graphs.
</p>
{score_charts_html}
</section>

<p class="muted">
Probabilities are model estimates. Future-week features are frozen at the
planning week so later results do not leak into the plan. Cross-game outcomes
are treated as independent when multiplying survival probabilities.
{html.escape(precision_note)}
</p>
</body>
</html>
"""



# =============================================================================
# Streamlit page
# =============================================================================

st.title("🛡️ SEC Pick'em Survival Planner")
st.caption(
    "One run produces the current SEC ranking, the planning-week score "
    "predictor, a full-season survival plan, a goal-week survival plan, and a "
    "print-friendly downloadable report."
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
planning_options = rules.weeks

planning_start_week = st.selectbox(
    "Plan beginning with",
    options=planning_options,
    index=planning_options.index(current_week),
    format_func=lambda week: (
        f"Week {week}"
        + (" — TWO PICKS" if week in rules.double_weeks else "")
    ),
)

replay_mode = (
    int(season) < int(predictor.DEFAULT_SEASON)
    or (
        int(season) == int(predictor.DEFAULT_SEASON)
        and int(planning_start_week) <= int(current_week)
    )
)
if replay_mode:
    st.caption(
        "Entering-week replay mode: every game from the selected week onward "
        "is treated as upcoming, even if it has already been completed. Team "
        "features and model training data remain frozen before the selected "
        "planning week, so the replay stays leakage-safe."
    )

goal_options = [
    week
    for week in rules.weeks
    if week >= int(planning_start_week)
]
default_goal_week = min(int(planning_start_week) + 3, rules.last_week)

goal_week = st.selectbox(
    "Goal survival week",
    options=goal_options,
    index=goal_options.index(default_goal_week),
    help=(
        "The second survival table optimizes only through this week. "
        f"The overall table still optimizes through Week {rules.last_week}."
    ),
)

team_names = [
    SEC_TEAMS[team_id][0]
    for team_id in sorted(
        SEC_TEAMS,
        key=lambda tid: SEC_TEAMS[tid][0],
    )
]

expected_previous_picks = rules.picks_between(rules.first_week, int(planning_start_week) - 1)

# The optimizer starts at the beginning of planning_start_week. A historical
# replay therefore needs the teams that were unavailable BEFORE that week, not
# the user's present-day used-team list. Give each replay week its own widget
# state so changing from the live week back to Week 1/5 cannot silently carry
# current-season selections into the counterfactual.
if int(planning_start_week) == rules.first_week:
    already_used_names = []
    st.caption(
        f"A plan from Week {rules.first_week} starts with all 16 SEC teams available. No team can "
        "have been used before the season begins."
    )
elif not rules.once_only:
    already_used_names = []
elif replay_mode:
    already_used_names = st.multiselect(
        f"SEC teams used before replay Week {int(planning_start_week)}",
        options=team_names,
        key=(
            f"_survival_replay_used_"
            f"{int(season)}_{int(planning_start_week)}"
        ),
        help=(
            "For an exact historical continuation, select only teams that had "
            "already been used before the selected replay week. Leave this "
            "empty to model a fresh counterfactual beginning that week."
        ),
    )
else:
    already_used_names = st.multiselect(
        f"SEC teams used before Week {int(planning_start_week)}",
        options=team_names,
        key="_survival_live_used_teams",
        help=(
            "These teams are unavailable to the optimizer because they were "
            "already selected before the planning week."
        ),
    )

already_used_ids = {
    TEAM_NAME_TO_ID[name]
    for name in already_used_names
}

lookback_games = st.slider(
    "Recent games used for rankings/model features",
    min_value=3,
    max_value=15,
    value=DEFAULT_LOOKBACK_GAMES,
)

if rules.once_only and len(already_used_ids) != expected_previous_picks:
    if replay_mode:
        st.warning(
            f"Entering replay Week {int(planning_start_week)}, the league "
            f"format normally implies {expected_previous_picks} previous team "
            f"selections. You selected {len(already_used_ids)}. The replay "
            "will use your list exactly as entered; leaving it empty is a "
            "valid fresh-start counterfactual."
        )
    else:
        st.warning(
            f"Entering Week {int(planning_start_week)}, the league format "
            f"normally implies {expected_previous_picks} previous team "
            f"selections. You selected {len(already_used_ids)} used teams; "
            "your list will be used exactly as entered."
        )

season_slots = rules.picks_between(
    int(planning_start_week),
    rules.last_week,
)
goal_slots = rules.picks_between(
    int(planning_start_week),
    int(goal_week),
)
remaining_teams = len(SEC_TEAMS) - len(already_used_ids)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Unused SEC teams", remaining_teams)
c2.metric(f"Picks to Week {rules.last_week}", season_slots)
c3.metric(f"Picks to goal Week {int(goal_week)}", goal_slots)
c4.metric(
    "Double-pick weeks left",
    sum(
        1
        for week in rules.double_weeks
        if week >= int(planning_start_week)
    ),
)

if rules.once_only and remaining_teams < season_slots:
    st.error(
        "There are fewer unused SEC teams than required remaining pick slots "
        "for the full-season plan. Remove one or more teams from the used list."
    )
    st.stop()

# Older versions of this page retained the trained RandomForest bundle and
# historical feature DataFrame in Streamlit session state. Drop those objects
# once when this version is loaded; persistent features now live on disk.
legacy_survival_result = st.session_state.get("_survival_report_result")
if isinstance(legacy_survival_result, dict) and "bundle" in legacy_survival_result:
    st.session_state.pop("_survival_report_result", None)

legacy_model_cache = st.session_state.pop("_pickem_model_cache", None)
legacy_historical_cache = st.session_state.pop("_pickem_historical_cache", None)
if legacy_model_cache is not None:
    del legacy_model_cache
if legacy_historical_cache is not None:
    del legacy_historical_cache
gc.collect()


run_key = (
    int(season),
    int(planning_start_week),
    int(goal_week),
    int(lookback_games),
    tuple(sorted(already_used_ids)),
    rules,
)

execute = st.button(
    "Run training & build survival report",
    type="primary",
    use_container_width=True,
)

if execute:
    st.session_state["_survival_active_key"] = run_key

    with st.spinner("Loading SportsDataverse play-by-play and schedule..."):
        pbp, schedule = predictor.load_model_data(
            TRAIN_START_SEASON,
            int(season),
        )

    data_progress = st.progress(
        0,
        text="Historical features: preparing...",
    )

    def update_data_progress(value: int, message: str) -> None:
        data_progress.progress(
            min(max(int(value), 0), 100),
            text=message,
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

    # Train only for this explicit report request. The trained forest is not
    # retained in session_state after probabilities/report outputs are built.
    bundle = predictor.train_and_validate_model(
        training_rows,
        progress_callback=update_model_progress,
    )

    model_progress.progress(
        100,
        text=(
            f"Model ready • MAE {bundle.mae:.2f} pts • "
            "forest will be released after report generation"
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

    ranking_progress = st.progress(
        0,
        text="Calculating current SEC rankings...",
    )

    def update_ranking_progress(value: int, message: str) -> None:
        ranking_progress.progress(
            min(max(int(value), 0), 100),
            text=message,
        )

    rankings = build_sec_rankings(
        pbp=pbp,
        season=int(season),
        week=int(planning_start_week),
        lookback_games=int(lookback_games),
        progress_callback=update_ranking_progress,
    )
    ranking_progress.progress(100, text="SEC rankings complete.")

    probability_progress = st.progress(
        0,
        text="Calculating future SEC win probabilities...",
    )

    def update_probability_progress(value: int, message: str) -> None:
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
        include_completed_games=bool(replay_mode),
        progress_callback=update_probability_progress,
    )

    try:
        overall_survival, overall_plan = optimize_plan(
            probabilities=probabilities,
            rules=rules,
            start_week=int(planning_start_week),
            end_week=rules.last_week,
            used_team_ids=already_used_ids,
        )
        goal_survival, goal_plan = optimize_plan(
            probabilities=probabilities,
            rules=rules,
            start_week=int(planning_start_week),
            end_week=int(goal_week),
            used_team_ids=already_used_ids,
        )
    except ValueError as exc:
        st.session_state.pop("_survival_report_result", None)
        st.error(str(exc))
    else:
        overall_recommendations = recommendation_table(
            overall_plan,
            probabilities,
        )
        goal_recommendations = recommendation_table(
            goal_plan,
            probabilities,
        )
        score_predictions = score_prediction_table(
            probabilities,
            int(planning_start_week),
        )
        recommended_score_charts = build_recommended_pick_score_charts(
            probabilities=probabilities,
            plan=overall_plan,
            bundle=bundle,
            planning_start_week=int(planning_start_week),
        )

        report_html = build_print_report(
            season=int(season),
            planning_start_week=int(planning_start_week),
            goal_week=int(goal_week),
            last_week=rules.last_week,
            lookback_games=int(lookback_games),
            already_used_names=list(already_used_names),
            rankings=rankings,
            score_predictions=score_predictions,
            overall_recommendations=overall_recommendations,
            goal_recommendations=goal_recommendations,
            recommended_score_charts=recommended_score_charts,
            overall_survival=overall_survival,
            goal_survival=goal_survival,
            validation_metrics=validation_metrics,
            precision_note=precision_note,
        )

        st.session_state["_survival_report_result"] = {
            "key": run_key,
            "rankings": rankings,
            "score_predictions": score_predictions,
            "probabilities": probabilities,
            "overall_survival": float(overall_survival),
            "goal_survival": float(goal_survival),
            "overall_recommendations": overall_recommendations,
            "goal_recommendations": goal_recommendations,
            "recommended_score_charts": recommended_score_charts,
            "training_rows_count": training_rows_count,
            "validation_metrics": validation_metrics,
            "precision_note": precision_note,
            "feature_store_path": str(feature_store_path),
            "appended_feature_rows": int(appended_feature_rows),
            "report_html": report_html,
        }

    # The report tables and metrics are now materialized, so release the large
    # estimator/training/PBP objects instead of holding them for the session.
    del bundle
    del training_rows
    del pbp
    del schedule

    try:
        predictor.load_model_data.clear()
    except Exception:
        pass

    gc.collect()


result = st.session_state.get("_survival_report_result")

if result is not None and result.get("key") == run_key:
    metrics = result["validation_metrics"]

    st.divider()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Season survival",
        f'{100 * float(result["overall_survival"]):.2f}%',
    )
    m2.metric(
        f"Survive through Week {int(goal_week)}",
        f'{100 * float(result["goal_survival"]):.2f}%',
    )
    m3.metric("Validation MAE", f"{metrics['mae']:.2f} pts")
    m4.metric(
        "Training rows",
        f'{int(result["training_rows_count"]):,}',
    )
    st.caption(
        f"Persistent feature store: `{result['feature_store_path']}` • "
        f"{int(result['appended_feature_rows']):,} new feature rows added this run"
    )

    st.subheader(
        f"1. Current SEC ranking entering Week {int(planning_start_week)}"
    )
    st.dataframe(
        result["rankings"],
        hide_index=True,
        use_container_width=True,
    )

    st.subheader("2. Best overall survival plan")
    st.caption(
        f"Optimized jointly from Week {int(planning_start_week)} through Week {rules.last_week}."
    )
    st.dataframe(
        result["overall_recommendations"],
        hide_index=True,
        use_container_width=True,
    )

    st.subheader(
        f"3. Best choices to make it through goal Week {int(goal_week)}"
    )
    st.caption(
        "This horizon can use strong teams more aggressively because it does "
        "not reserve them for weeks after the selected goal."
    )
    st.dataframe(
        result["goal_recommendations"],
        hide_index=True,
        use_container_width=True,
    )

    st.subheader(
        f"4. Week {int(planning_start_week)} score predictor"
    )
    if result["score_predictions"].empty:
        st.warning(
            f"No SEC-related games were modeled for Week "
            f"{int(planning_start_week)}."
        )
    else:
        st.dataframe(
            result["score_predictions"],
            hide_index=True,
            use_container_width=True,
        )

    st.markdown("#### Recommended pick score distribution")
    score_charts = result.get("recommended_score_charts", [])
    st.caption(
        "Both teams use the same held-out prediction errors as the Score "
        "Predictor. Blue is the model-projected winner; red is "
        "the projected loser."
    )

    def render_score_comparison(chart: dict) -> None:
        winner_team = chart["winner_team"]
        loser_team = chart["loser_team"]

        st.markdown(
            f'**{chart["matchup"]}** — '
            f'🔵 {winner_team} vs 🔴 {loser_team}'
        )
        st.bar_chart(
            chart["comparison_distribution"],
            x="Score",
            y=[winner_team, loser_team],
            color=["#4c78a8", "#d62728"],
            stack=False,
            use_container_width=True,
        )
        st.caption(
            f'🔵 {winner_team}: '
            f'{100 * chart["winner_win_probability"]:.1f}% win • '
            f'expected {chart["winner_expected_score"]:.1f} • '
            f'80% range {chart["winner_p10"]:.0f}–'
            f'{chart["winner_p90"]:.0f}  |  '
            f'🔴 {loser_team}: '
            f'{100 * chart["loser_win_probability"]:.1f}% win • '
            f'expected {chart["loser_expected_score"]:.1f} • '
            f'80% range {chart["loser_p10"]:.0f}–'
            f'{chart["loser_p90"]:.0f}'
        )

    if not score_charts:
        st.warning("No recommended-pick score distributions are available.")
    elif len(score_charts) == 1:
        render_score_comparison(score_charts[0])
    else:
        columns = st.columns(len(score_charts))
        for column, chart in zip(columns, score_charts):
            with column:
                render_score_comparison(chart)

    st.subheader("5. Print-friendly report")
    st.download_button(
        "Download print-friendly HTML report",
        data=result["report_html"].encode("utf-8"),
        file_name=(
            f"sec_pickem_survival_{int(season)}_week_"
            f"{int(planning_start_week)}_to_{int(goal_week)}.html"
        ),
        mime="text/html",
        use_container_width=True,
    )
    st.caption(
        "The report inserts page breaks between Rankings, the two Best Plan "
        "tables, and the Week score predictor + distribution graph(s). Open it "
        "in a browser and use Print → Save as PDF."
    )

    with st.expander("All modeled SEC win probabilities by week"):
        display = result["probabilities"].copy()
        display["Win %"] = (
            100 * display["win_probability"]
        ).round(1)
        display["Expected Score"] = display["expected_points"].round(1)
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

    st.warning(
        "Survival percentages multiply modeled game-level win probabilities "
        "and therefore assume independence across games. Future-week team "
        "features are frozen at the planning week to prevent future-data leakage. "
        + result["precision_note"]
    )

elif not execute:
    st.caption(
        "Set the inputs above, including your goal survival week, then click "
        "**Run training & build survival report**. No model training starts "
        "until you click the button."
    )
