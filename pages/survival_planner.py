from __future__ import annotations

from datetime import datetime, timezone
import html
import math

import pandas as pd
import streamlit as st

import charts
import paper
import predictor_core_gpu as predictor
import score_outcomes
from college_page import (
    accuracy_line,
    college_week,
    load_schedule_only,
    plan_table,
    ranking_table,
    rankings,
    show_probabilities,
    untrained_week,
)
from pickem import optimize_plan, recommendation_table
from pickem_settings import settings_box
from survival_plan import (
    SEC_TEAMS,
    TEAM_NAME_TO_ID,
    build_recommended_pick_score_charts,
    score_prediction_table,
    win_probability_table,
)
from training_box import training_box


def _score_distribution_svg(chart: dict, number: int) -> str:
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
            f'height="{winner_height:.2f}" fill="#257de0" '
            f'fill-opacity="0.90" />'
        )

        loser_height = (
            float(loser_probability) / max_probability
        ) * plot_height
        loser_y = top + plot_height - loser_height
        loser_bars.append(
            f'<rect x="{center_x:.2f}" '
            f'y="{loser_y:.2f}" width="{bar_width:.2f}" '
            f'height="{loser_height:.2f}" fill="#f47230" '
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
        f'fill="#257de0" />'
        f'<text x="{left + 16:.2f}" y="18" font-size="11">'
        f'{winner_label} — projected winner '
        f'({paper.percent(float(chart["winner_win_probability"]), 1)})'
        f'</text>'
        f'<rect x="{left + 300:.2f}" y="8" width="11" height="11" '
        f'fill="#f47230" />'
        f'<text x="{left + 316:.2f}" y="18" font-size="11">'
        f'{loser_label} — projected loser '
        f'({paper.percent(float(chart["loser_win_probability"]), 1)})'
        f'</text>'
    )

    return (
        f'<figure>'
        f'<p class="paper-caption"><b>Figure {number}.</b> {matchup}. '
        f'<strong style="color:#257de0">{winner_label}</strong>: '
        f'expected {float(chart["winner_expected_score"]):.1f}, '
        f'80% range {float(chart["winner_p10"]):.0f}–'
        f'{float(chart["winner_p90"]):.0f} &nbsp;|&nbsp; '
        f'<strong style="color:#f47230">{loser_label}</strong>: '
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
        + "</svg></figure>"
    )


def _recommended_score_charts_html(found: list[dict]) -> str:
    if not found:
        return "<p>No recommended-pick score charts are available.</p>"

    rendered = "".join(_score_distribution_svg(chart, number) for number, chart in enumerate(found, start=1))
    return rendered


# =============================================================================
# Print-friendly report
# =============================================================================

def build_print_report(
    season: int,
    week: int,
    goal_week: int,
    last_week: int,
    already_used_names: list[str],
    rankings: pd.DataFrame,
    score_predictions: pd.DataFrame,
    overall_recommendations: pd.DataFrame,
    goal_recommendations: pd.DataFrame,
    recommended_score_charts: list[dict],
    abstract: str,
    training_line: str,
    precision_note: str,
) -> str:
    used = ", ".join(already_used_names) or "none"
    # With the last week as the goal, both plans are the same.
    same = goal_week == last_week
    tables = [
        (rankings, f"The 16 SEC teams entering Week {week}. Scores are percentiles within the conference, averaged."),
        (overall_recommendations, f"The best plan from Week {week} through Week {last_week}."),
        *([] if same else [(goal_recommendations, f"The best plan to survive through Week {goal_week}.")]),
        (score_predictions, f"Predicted scores for Week {week}."),
    ]
    shown = [
        f'<p class="paper-caption"><b>Table {number}.</b> {html.escape(caption)}</p>'
        + paper.table_html(paper.percents(data), **{name: ".1f" for name in data.select_dtypes("float")})
        for number, (data, caption) in enumerate(tables, start=1)
    ]

    def section(number: int, title: str) -> str:
        return f"<h2><span>{number}</span>{html.escape(title)}</h2>"

    return paper.document(f"SEC Survival Report for Week {week}, {season}", abstract, [
        f"<p>Teams already used: {html.escape(used)}. {html.escape(training_line)}</p>",
        section(1, "Team ranking"), shown[0],
        '<div class="new-page"></div>', section(2, "Recommended plans"), *shown[1:-1],
        '<div class="new-page"></div>', section(3, "Predicted scores"), shown[-1],
        section(4, "Recommended picks in detail"),
        "<p>Each figure shows how often both teams reach each score. Blue is the likelier winner.</p>",
        _recommended_score_charts_html(recommended_score_charts),
        section(5, "Limits"),
        "<p>Later weeks use each team's form as it stood entering the planning week, so later results can't leak in. "
        f"Survival multiplies the win chances, as if games didn't affect each other. {html.escape(precision_note)}</p>",
    ])


# =============================================================================
# Streamlit page
# =============================================================================

head = paper.start("SEC Survival Report")

rules = settings_box("college", 16)
settings = training_box("college")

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
        + (" (two picks)" if week in rules.double_weeks else "")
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

title = f"SEC Survival Report for Week {int(planning_start_week)}, {int(season)}"
head.write(title)
made = college_week(int(season), int(planning_start_week), settings)
if made is None:
    untrained_week(int(season), int(planning_start_week), settings)
    st.stop()
current_rankings = rankings(int(season), int(planning_start_week), settings)
bundle = made.bundle
games = made.games[made.games["week"] <= rules.last_week]
if not replay_mode:
    games = games[~games["completed"]]
probabilities = win_probability_table(games, bundle)

try:
    overall_survival, overall_plan = optimize_plan(
        probabilities, rules, int(planning_start_week), rules.last_week, already_used_ids,
    )
    goal_survival, goal_plan = optimize_plan(
        probabilities, rules, int(planning_start_week), int(goal_week), already_used_ids,
    )
except ValueError as exc:
    st.error(str(exc))
    st.stop()

precision_note = score_outcomes.precision_note(bundle.paired_residuals, bundle.all_residuals)
overall_recommendations = recommendation_table(overall_plan, probabilities)
goal_recommendations = recommendation_table(goal_plan, probabilities)
score_predictions = score_prediction_table(probabilities, int(planning_start_week)).rename(
    columns={"Win %": "Win chance %"}
)
score_charts = build_recommended_pick_score_charts(
    probabilities=probabilities,
    plan=overall_plan,
    bundle=bundle,
    planning_start_week=int(planning_start_week),
)
first_pick = overall_recommendations["Recommended Pick(s)"].iloc[0]
abstract = (
    f"For Week {int(planning_start_week)} we recommend {first_pick}. The best plan survives through Week {rules.last_week} "
    f"with probability {paper.percent(overall_survival, 1)}"
    + ("" if goal_week == rules.last_week else
       f"; planning only as far as Week {int(goal_week)}, {paper.percent(goal_survival, 1)}")
    + f". The model learned from {made.record.rows:,} team scores from games before that week. "
    + accuracy_line(bundle)
)
head.write(title, abstract)
report_html = build_print_report(
    season=int(season),
    week=int(planning_start_week),
    goal_week=int(goal_week),
    last_week=rules.last_week,
    already_used_names=list(already_used_names),
    rankings=current_rankings,
    score_predictions=score_predictions,
    overall_recommendations=overall_recommendations,
    goal_recommendations=goal_recommendations,
    recommended_score_charts=score_charts,
    abstract=abstract,
    training_line=" ".join([
        made.record.line("college") + ".", *made.changes,
        f"Report made {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC.",
    ]),
    precision_note=precision_note,
)

paper.section("Team ranking")
ranking_table(current_rankings)

paper.section("Recommended plans")
plan_table(
    overall_recommendations, f"The best plan from Week {int(planning_start_week)} through Week {rules.last_week}."
)
if goal_week != rules.last_week:
    plan_table(goal_recommendations, (
        f"The best plan to survive through Week {int(goal_week)}. It can use strong teams sooner, because it saves none "
        "for later weeks."
    ))

paper.section("Predicted scores")
if score_predictions.empty:
    st.warning(f"No SEC games were predicted for Week {int(planning_start_week)}.")
else:
    paper.table(
        paper.percents(score_predictions), f"Predicted scores for Week {int(planning_start_week)}.",
        **{name: ".1f" for name in score_predictions.select_dtypes("float")},
    )

paper.section("Recommended picks in detail")
if not score_charts:
    st.warning("No recommended-pick score distributions are available.")
for chart in score_charts:
    spread = chart["comparison_distribution"]
    paper.figure(
        charts.team_scores([(chart[side], spread["Score"], spread[chart[side]]) for side in ("winner_team", "loser_team")]),
        f"{chart['matchup']}. " + " ".join(
            f"{chart[side + '_team']} wins {paper.percent(chart[side + '_win_probability'], 1)} of the time, expects "
            f"{chart[side + '_expected_score']:.1f} points and scores {chart[side + '_p10']:.0f} to "
            f"{chart[side + '_p90']:.0f} in 80% of outcomes."
            for side in ("winner", "loser")
        ),
    )

st.download_button(
    "Download this report for printing",
    data=report_html.encode("utf-8"),
    file_name=(
        f"sec_pickem_survival_{int(season)}_week_"
        f"{int(planning_start_week)}_to_{int(goal_week)}.html"
    ),
    mime="text/html",
    width="stretch",
)

with st.expander("Every win chance by week"):
    show_probabilities(probabilities)

st.warning(
    "Survival percentages multiply modeled game-level win probabilities "
    "and therefore assume independence across games. Future-week team "
    "features are frozen at the planning week to prevent future-data leakage. "
    + precision_note
)
