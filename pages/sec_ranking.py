from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
import streamlit as st

from college_page import season_data
from predictor_core_gpu import get_default_week
from team_stats import get_team_defense, get_team_offense
from training_box import training_box


# =============================================================================
# Configuration
# =============================================================================

DEFAULT_SEASON = datetime.now(timezone.utc).year

# Current SEC membership, keyed by ESPN team id.
SEC_TEAMS = {
    333: ("Alabama", "ALA"),
    8: ("Arkansas", "ARK"),
    2: ("Auburn", "AUB"),
    57: ("Florida", "FLA"),
    61: ("Georgia", "UGA"),
    96: ("Kentucky", "UK"),
    99: ("LSU", "LSU"),
    344: ("Mississippi State", "MSST"),
    142: ("Missouri", "MIZ"),
    201: ("Oklahoma", "OU"),
    145: ("Ole Miss", "MISS"),
    2579: ("South Carolina", "SC"),
    2633: ("Tennessee", "TENN"),
    251: ("Texas", "TEX"),
    245: ("Texas A&M", "TA&M"),
    238: ("Vanderbilt", "VAN"),
}

OFFENSE_QUALITY = {
    "off_epa_per_play": "higher",
    "off_pass_epa_per_play": "higher",
    "off_rush_epa_per_play": "higher",
    "off_success_rate": "higher",
    "off_turnover_rate": "lower",
    "off_points_per_game": "higher",
}

# These are useful descriptors, but are not inherently "good" or "bad",
# so they are displayed without contributing to the offense composite.
OFFENSE_STYLE = [
    "off_pass_rate",
    "off_plays_per_game",
]

DEFENSE_QUALITY = {
    "def_epa_allowed_per_play": "lower",
    "def_pass_epa_allowed_per_play": "lower",
    "def_rush_epa_allowed_per_play": "lower",
    "def_success_rate_allowed": "lower",
    "def_sack_rate": "higher",
    "def_turnover_forced_rate": "higher",
    "def_points_allowed_per_game": "lower",
}

LABELS = {
    "off_epa_per_play": "EPA / Play",
    "off_pass_epa_per_play": "Pass EPA / Play",
    "off_rush_epa_per_play": "Rush EPA / Play",
    "off_success_rate": "Success Rate",
    "off_pass_rate": "Pass Rate",
    "off_turnover_rate": "Turnover Rate",
    "off_points_per_game": "Points / Game",
    "off_plays_per_game": "Plays / Game",
    "def_epa_allowed_per_play": "EPA Allowed / Play",
    "def_pass_epa_allowed_per_play": "Pass EPA Allowed / Play",
    "def_rush_epa_allowed_per_play": "Rush EPA Allowed / Play",
    "def_success_rate_allowed": "Success Rate Allowed",
    "def_sack_rate": "Sack Rate",
    "def_turnover_forced_rate": "Turnovers Forced / Play",
    "def_points_allowed_per_game": "Points Allowed / Game",
}

PERCENT_FEATURES = {
    "off_success_rate",
    "off_pass_rate",
    "off_turnover_rate",
    "def_success_rate_allowed",
    "def_sack_rate",
    "def_turnover_forced_rate",
}

st.set_page_config(
    page_title="SEC Team Rankings",
    page_icon="🏈",
    layout="wide",
)


def build_sec_feature_table(
    context,
    season: int,
    week: int,
    lookback_games: int,
    progress_callback=None,
) -> pd.DataFrame:
    rows = []
    total = len(SEC_TEAMS)

    for index, (team_id, (team_name, abbreviation)) in enumerate(
        SEC_TEAMS.items(),
        start=1,
    ):
        offense = get_team_offense(context, team_id, season, week, lookback_games)
        defense = get_team_defense(context, team_id, season, week, lookback_games)

        rows.append(
            {
                "team_id": team_id,
                "Team": team_name,
                "Abbreviation": abbreviation,
                **offense,
                **defense,
            }
        )

        if progress_callback is not None:
            progress_callback(
                int(100 * index / total),
                f"Calculating {team_name}: {index}/{total} SEC teams",
            )

    return pd.DataFrame(rows)


# =============================================================================
# Ranking
# =============================================================================

def _quality_percentile(
    series: pd.Series,
    direction: str,
) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")

    if direction == "higher":
        return numeric.rank(
            pct=True,
            ascending=True,
            method="average",
        ) * 100

    if direction == "lower":
        return numeric.rank(
            pct=True,
            ascending=False,
            method="average",
        ) * 100

    raise ValueError(
        f"Unknown ranking direction: {direction}"
    )


def _feature_rank(
    series: pd.Series,
    direction: str,
) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")

    return numeric.rank(
        ascending=(direction == "lower"),
        method="min",
    ).astype("Int64")


def add_rankings(
    features: pd.DataFrame,
) -> pd.DataFrame:
    ranked = features.copy()

    offense_percentiles = []
    defense_percentiles = []

    for feature, direction in OFFENSE_QUALITY.items():
        percentile_column = f"{feature}__percentile"
        rank_column = f"{feature}__rank"

        ranked[percentile_column] = _quality_percentile(
            ranked[feature],
            direction,
        )
        ranked[rank_column] = _feature_rank(
            ranked[feature],
            direction,
        )

        offense_percentiles.append(percentile_column)

    for feature, direction in DEFENSE_QUALITY.items():
        percentile_column = f"{feature}__percentile"
        rank_column = f"{feature}__rank"

        ranked[percentile_column] = _quality_percentile(
            ranked[feature],
            direction,
        )
        ranked[rank_column] = _feature_rank(
            ranked[feature],
            direction,
        )

        defense_percentiles.append(percentile_column)

    ranked["Offense Score"] = ranked[
        offense_percentiles
    ].mean(axis=1)

    ranked["Defense Score"] = ranked[
        defense_percentiles
    ].mean(axis=1)

    ranked["Overall Score"] = (
        ranked["Offense Score"]
        + ranked["Defense Score"]
    ) / 2

    ranked["Offense Rank"] = ranked[
        "Offense Score"
    ].rank(
        ascending=False,
        method="min",
    ).astype(int)

    ranked["Defense Rank"] = ranked[
        "Defense Score"
    ].rank(
        ascending=False,
        method="min",
    ).astype(int)

    ranked["Overall Rank"] = ranked[
        "Overall Score"
    ].rank(
        ascending=False,
        method="min",
    ).astype(int)

    # Descriptive ranks. These are shown but do not affect composite scores.
    ranked["Pass Rate Rank"] = ranked[
        "off_pass_rate"
    ].rank(
        ascending=False,
        method="min",
    ).astype(int)

    ranked["Pace Rank"] = ranked[
        "off_plays_per_game"
    ].rank(
        ascending=False,
        method="min",
    ).astype(int)

    return ranked


# =============================================================================
# Display helpers
# =============================================================================

def _format_feature_value(
    feature: str,
    value: float,
) -> str:
    if pd.isna(value):
        return "—"

    if feature in PERCENT_FEATURES:
        return f"{100 * value:.1f}%"

    if feature in {
        "off_points_per_game",
        "off_plays_per_game",
        "def_points_allowed_per_game",
    }:
        return f"{value:.1f}"

    return f"{value:.3f}"


def offense_display_table(
    rankings: pd.DataFrame,
) -> pd.DataFrame:
    table = rankings.sort_values(
        "Offense Rank"
    ).copy()

    columns = {
        "Offense Rank": "Rank",
        "Team": "Team",
        "Offense Score": "Score",
        "off_epa_per_play": "EPA/Play",
        "off_pass_epa_per_play": "Pass EPA",
        "off_rush_epa_per_play": "Rush EPA",
        "off_success_rate": "Success %",
        "off_turnover_rate": "Turnover %",
        "off_points_per_game": "PPG",
        "off_pass_rate": "Pass %",
        "off_plays_per_game": "Plays/Game",
    }

    output = table[list(columns)].rename(
        columns=columns
    )

    output["Score"] = output["Score"].round(1)

    for column in ["EPA/Play", "Pass EPA", "Rush EPA"]:
        output[column] = output[column].round(3)

    for column in ["Success %", "Turnover %", "Pass %"]:
        output[column] = (
            100 * output[column]
        ).round(1)

    for column in ["PPG", "Plays/Game"]:
        output[column] = output[column].round(1)

    return output


def defense_display_table(
    rankings: pd.DataFrame,
) -> pd.DataFrame:
    table = rankings.sort_values(
        "Defense Rank"
    ).copy()

    columns = {
        "Defense Rank": "Rank",
        "Team": "Team",
        "Defense Score": "Score",
        "def_epa_allowed_per_play": "EPA Allowed",
        "def_pass_epa_allowed_per_play": "Pass EPA Allowed",
        "def_rush_epa_allowed_per_play": "Rush EPA Allowed",
        "def_success_rate_allowed": "Success Allowed %",
        "def_sack_rate": "Sack %",
        "def_turnover_forced_rate": "Takeaway %",
        "def_points_allowed_per_game": "Points Allowed",
    }

    output = table[list(columns)].rename(
        columns=columns
    )

    output["Score"] = output["Score"].round(1)

    for column in [
        "EPA Allowed",
        "Pass EPA Allowed",
        "Rush EPA Allowed",
    ]:
        output[column] = output[column].round(3)

    for column in [
        "Success Allowed %",
        "Sack %",
        "Takeaway %",
    ]:
        output[column] = (
            100 * output[column]
        ).round(1)

    output["Points Allowed"] = output[
        "Points Allowed"
    ].round(1)

    return output


def feature_rank_detail(
    row: pd.Series,
    feature_map: dict[str, str],
) -> pd.DataFrame:
    records = []

    for feature, direction in feature_map.items():
        records.append(
            {
                "Metric": LABELS[feature],
                "Value": _format_feature_value(
                    feature,
                    row[feature],
                ),
                "SEC Rank": int(
                    row[f"{feature}__rank"]
                ),
                "Better": (
                    "Higher"
                    if direction == "higher"
                    else "Lower"
                ),
            }
        )

    return pd.DataFrame(records)


# =============================================================================
# Streamlit UI
# =============================================================================

st.title("🏈 SEC Team Rankings")
st.caption(
    "Ranks all 16 SEC teams using recent offensive and defensive "
    "SportsDataverse play-by-play features."
)

lookback_games = training_box("college").lookback_games

with st.sidebar:
    st.header("Ranking settings")

    season = st.number_input(
        "Season",
        min_value=2020,
        max_value=DEFAULT_SEASON + 1,
        value=DEFAULT_SEASON,
        step=1,
    )

with st.spinner("Loading SportsDataverse schedule and play-by-play..."):
    data = season_data(int(season))
schedule = data.schedule

available_weeks = sorted(
    schedule[
        schedule["season"] == int(season)
    ]["week"]
    .dropna()
    .astype(int)
    .unique()
)

if not available_weeks:
    st.error(
        f"No schedule weeks were found for {int(season)}."
    )
    st.stop()

try:
    default_week = get_default_week(
        schedule,
        int(season),
    )
except ValueError:
    default_week = available_weeks[0]

with st.sidebar:
    week = st.selectbox(
        "Rank teams entering Week",
        available_weeks,
        index=(
            available_weeks.index(default_week)
            if default_week in available_weeks
            else 0
        ),
        help=(
            "Week N uses only games before Week N, so the rankings are "
            "leakage-safe."
        ),
    )

st.info(
    f"These rankings represent information available **before "
    f"{int(season)} Week {int(week)}**, using each team's most recent "
    f"**{int(lookback_games)} completed games**."
)

ranking_progress = st.progress(
    0,
    text="Calculating SEC team features...",
)

def update_ranking_progress(
    value: int,
    message: str,
) -> None:
    ranking_progress.progress(
        min(max(value, 0), 100),
        text=message,
    )

feature_table = build_sec_feature_table(
    context=data.context,
    season=int(season),
    week=int(week),
    lookback_games=int(lookback_games),
    progress_callback=update_ranking_progress,
)

rankings = add_rankings(
    feature_table
)

ranking_progress.progress(
    100,
    text="SEC rankings complete.",
)

# Warn if teams have no usable historical signal.
quality_columns = [
    *OFFENSE_QUALITY.keys(),
    *DEFENSE_QUALITY.keys(),
]

no_signal = rankings[
    rankings[quality_columns].abs().sum(axis=1) == 0
]["Team"].tolist()

if no_signal:
    st.warning(
        "No usable historical feature signal was found for: "
        + ", ".join(no_signal)
        + ". Those teams may not have enough PBP before the selected week."
    )

overall_tab, offense_tab, defense_tab, detail_tab, method_tab = st.tabs(
    [
        "Overall",
        "Offense",
        "Defense",
        "Team Detail",
        "Methodology",
    ]
)

with overall_tab:
    st.subheader("SEC Overall Rankings")

    overall = (
        rankings[
            [
                "Overall Rank",
                "Team",
                "Overall Score",
                "Offense Rank",
                "Offense Score",
                "Defense Rank",
                "Defense Score",
            ]
        ]
        .sort_values("Overall Rank")
        .copy()
    )

    for column in [
        "Overall Score",
        "Offense Score",
        "Defense Score",
    ]:
        overall[column] = overall[column].round(1)

    st.dataframe(
        overall,
        hide_index=True,
        use_container_width=True,
    )

    chart = (
        overall[
            [
                "Team",
                "Overall Score",
            ]
        ]
        .set_index("Team")
    )

    st.bar_chart(chart)

with offense_tab:
    st.subheader("SEC Offensive Rankings")
    st.caption(
        "Composite uses EPA/play, pass EPA, rush EPA, success rate, "
        "turnover rate, and points/game. Pass rate and plays/game are "
        "shown as style/pace indicators but are not included in the score."
    )

    st.dataframe(
        offense_display_table(rankings),
        hide_index=True,
        use_container_width=True,
    )

    offense_chart = (
        rankings[
            ["Team", "Offense Score"]
        ]
        .sort_values("Offense Score")
        .set_index("Team")
    )
    st.bar_chart(offense_chart)

with defense_tab:
    st.subheader("SEC Defensive Rankings")
    st.caption(
        "Lower EPA allowed, success allowed, and points allowed are better; "
        "higher sack and turnover-forced rates are better."
    )

    st.dataframe(
        defense_display_table(rankings),
        hide_index=True,
        use_container_width=True,
    )

    defense_chart = (
        rankings[
            ["Team", "Defense Score"]
        ]
        .sort_values("Defense Score")
        .set_index("Team")
    )
    st.bar_chart(defense_chart)

with detail_tab:
    selected_team = st.selectbox(
        "Team",
        rankings.sort_values("Overall Rank")["Team"].tolist(),
    )

    team = rankings[
        rankings["Team"] == selected_team
    ].iloc[0]

    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Overall SEC Rank",
        f'#{int(team["Overall Rank"])}',
        f'{team["Overall Score"]:.1f} / 100',
    )
    c2.metric(
        "Offense SEC Rank",
        f'#{int(team["Offense Rank"])}',
        f'{team["Offense Score"]:.1f} / 100',
    )
    c3.metric(
        "Defense SEC Rank",
        f'#{int(team["Defense Rank"])}',
        f'{team["Defense Score"]:.1f} / 100',
    )

    left, right = st.columns(2)

    with left:
        st.markdown("#### Offensive feature ranks")
        st.dataframe(
            feature_rank_detail(
                team,
                OFFENSE_QUALITY,
            ),
            hide_index=True,
            use_container_width=True,
        )

        st.markdown("#### Offensive style")
        style = pd.DataFrame(
            [
                {
                    "Metric": "Pass Rate",
                    "Value": _format_feature_value(
                        "off_pass_rate",
                        team["off_pass_rate"],
                    ),
                    "SEC Rank": int(
                        team["Pass Rate Rank"]
                    ),
                },
                {
                    "Metric": "Plays / Game",
                    "Value": _format_feature_value(
                        "off_plays_per_game",
                        team["off_plays_per_game"],
                    ),
                    "SEC Rank": int(
                        team["Pace Rank"]
                    ),
                },
            ]
        )
        st.dataframe(
            style,
            hide_index=True,
            use_container_width=True,
        )

    with right:
        st.markdown("#### Defensive feature ranks")
        st.dataframe(
            feature_rank_detail(
                team,
                DEFENSE_QUALITY,
            ),
            hide_index=True,
            use_container_width=True,
        )

with method_tab:
    st.subheader("How the rankings work")

    st.markdown(
        """
Each quality metric is ranked **only against the other 15 SEC teams**.

For a metric where higher is better, such as offensive EPA/play, the best
team receives the highest percentile score. For a metric where lower is
better, such as defensive EPA allowed/play, the direction is reversed.

**Offense Score**
- EPA/play
- Pass EPA/play
- Rush EPA/play
- Success rate
- Turnover rate — lower is better
- Points/game

**Not included in the offense composite**
- Pass rate — offensive style
- Plays/game — pace

**Defense Score**
- EPA allowed/play — lower is better
- Pass EPA allowed/play — lower is better
- Rush EPA allowed/play — lower is better
- Success rate allowed — lower is better
- Sack rate — higher is better
- Turnovers forced/play — higher is better
- Points allowed/game — lower is better

The offense and defense scores are the equal-weight average of their
feature percentile scores. The **Overall Score** is the equal-weight
average of Offense Score and Defense Score.

A 100 score therefore means a team is near the top of the SEC across the
included metrics; it is a relative conference score, not an absolute
football rating.
        """
    )
