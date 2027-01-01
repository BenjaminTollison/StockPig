"""What the SEC pick'em pages show: rankings, win probabilities and score ranges.

No page code here, so the Streamlit pages, the phone app's data export and the
tests use the same calculations. The league rules and the best plan are in pickem.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import predictor_core_gpu as predictor
import rankings
import score_outcomes


# =============================================================================
# League + ranking configuration
# =============================================================================

TRAIN_START_SEASON = predictor.TRAIN_START_SEASON
DEFAULT_LOOKBACK_GAMES = predictor.LOOKBACK_GAMES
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
TEAM_NAME_TO_ID = {name: team_id for team_id, (name, _) in SEC_TEAMS.items()}


# =============================================================================
# Team rankings
# =============================================================================

def team_inputs(context, season: int, week: int, lookback_games: int, teams=SEC_TEAMS) -> pd.DataFrame:
    """Each team's own numbers entering a week, as the score model reads them. By team id."""
    return pd.DataFrame({
        team_id: {
            **predictor.get_team_offense(context, team_id, int(season), int(week), int(lookback_games)),
            **predictor.get_team_defense(context, team_id, int(season), int(week), int(lookback_games)),
        }
        for team_id in teams
    }).T.reindex(columns=[name for name in predictor.FEATURE_COLUMNS if name not in ("is_home", *predictor.RATING_COLUMNS)], fill_value=0.0)


def teams_ranked(context, ratings, season: int, week: int, lookback_games: int, forest, teams=SEC_TEAMS) -> rankings.Ranked:
    """Top-division teams, the SEC's unless others are given, in the order of the forest's predicted scores between them."""
    inputs = team_inputs(context, season, week, lookback_games, teams)
    offence = [name for name in inputs if name.startswith("off_")]
    defence = [name for name in inputs if name.startswith("def_")]
    pairs = [(team, other, home) for team in inputs.index for other in inputs.index if team != other for home in (1.0, 0.0)]
    x = np.column_stack([
        [home for _, _, home in pairs], inputs.loc[[team for team, _, _ in pairs], offence],
        inputs.loc[[other for _, other, _ in pairs], defence],
        [ratings.matchup(team, other) if home else ratings.matchup(other, team)[::-1] for team, other, home in pairs],
    ])
    x = pd.DataFrame(x, columns=["is_home", *offence, *defence, *predictor.RATING_COLUMNS])[predictor.FEATURE_COLUMNS]
    found = pd.DataFrame(pairs, columns=["team", "opponent", "home"]).assign(points=np.maximum(forest.predict(x), 0))
    points = found.groupby(["team", "opponent"])["points"].mean().unstack().reindex(index=inputs.index, columns=inputs.index)
    return rankings.Ranked(
        rankings.order_teams(points), points, rankings.describe(inputs, rankings.SEC_OFFENCE, rankings.SEC_DEFENCE)
    )


def sec_ranking_table(table: pd.DataFrame) -> pd.DataFrame:
    """The model's order for the reports."""
    return pd.DataFrame({
        "Rank": table["rank"], "Team": [SEC_TEAMS[team][0] for team in table.index],
        "Points scored": table["scored"].round(1), "Points allowed": table["allowed"].round(1),
        "Offence rank": table["offence_rank"], "Defence rank": table["defence_rank"], "Would beat": table["beats"],
    }).sort_values(["Rank", "Team"]).reset_index(drop=True)


# =============================================================================
# Future-game probability generation
# =============================================================================

GAME_COLUMNS = [
    "week",
    "game_id",
    "home_id",
    "away_id",
    "home_team",
    "away_team",
    "completed",
    "neutral",
    "expected_home",
    "expected_away",
]


def _team_name(team_id: int, published_name) -> str:
    return SEC_TEAMS[team_id][0] if team_id in SEC_TEAMS else str(published_name)


def predict_remaining_games(
    context,
    ratings,
    schedule: pd.DataFrame,
    model,
    season: int,
    planning_start_week: int,
    last_week: int,
    lookback_games: int,
) -> pd.DataFrame:
    """Expected scores for every SEC, bowl and playoff game from the planning week to the last week."""
    records: list[dict] = []
    feature_rows: list[dict] = []

    for week in range(int(planning_start_week), int(last_week) + 1):
        games = predictor.get_sec_week_games(schedule, int(season), int(week))

        for game in games.itertuples(index=False):
            home_id = int(game.home_id)
            away_id = int(game.away_id)

            # Future features intentionally use planning_start_week rather than
            # the future week so no information from future games can leak in.
            expected = ratings.matchup(home_id, away_id, game.neutral_site, game.home_fbs, game.away_fbs)
            for offense, defense, is_home, points in (
                (home_id, away_id, not game.neutral_site, expected),
                (away_id, home_id, False, expected[::-1]),
            ):
                feature_rows.append(
                    predictor.build_feature_row(
                        context,
                        offense_team=offense,
                        defense_team=defense,
                        is_home=is_home,
                        season=int(season),
                        week=int(planning_start_week),
                        lookback_games=int(lookback_games),
                        expected=points,
                    )
                )

            records.append(
                {
                    "week": int(week),
                    "game_id": int(game.game_id),
                    "home_id": home_id,
                    "away_id": away_id,
                    "home_team": _team_name(home_id, game.home_team),
                    "away_team": _team_name(away_id, game.away_team),
                    "completed": bool(game.completed),
                    "neutral": bool(game.neutral_site),
                }
            )

    if not records:
        return pd.DataFrame(columns=GAME_COLUMNS)

    X = pd.DataFrame(feature_rows, columns=predictor.FEATURE_COLUMNS)
    games = pd.DataFrame(records)
    predicted = np.maximum(model.predict(X).astype(float), 0.0).reshape(-1, 2)
    games["expected_home"] = predicted[:, 0]
    games["expected_away"] = predicted[:, 1]
    return games[GAME_COLUMNS]


def win_probability_table(games: pd.DataFrame, bundle) -> pd.DataFrame:
    """One row per SEC team and game, likeliest winners first within each week.

    ``bundle`` only needs ``paired_residuals`` and ``all_residuals``.
    """
    columns = [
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
    if games.empty:
        return pd.DataFrame(columns=columns)

    home_win, away_win, tie = score_outcomes.game_probabilities_batch(
        *score_outcomes.games_outcomes(
            games["expected_home"], games["expected_away"], bundle
        )
    )

    rows: list[dict] = []
    for index, game in enumerate(games.itertuples(index=False)):
        # College football has no ties, so equal scores count half for each side.
        home = (
            game.home_id, game.home_team, game.expected_home,
            float(home_win[index] + 0.5 * tie[index]), "Home",
        )
        away = (
            game.away_id, game.away_team, game.expected_away,
            float(away_win[index] + 0.5 * tie[index]), "Away",
        )
        for own, other in ((home, away), (away, home)):
            if own[0] not in SEC_TEAMS:
                continue
            rows.append(
                {
                    "week": int(game.week),
                    "team_id": int(own[0]),
                    "team": own[1],
                    "opponent_id": int(other[0]),
                    "opponent": other[1],
                    "location": own[4],
                    "game_id": int(game.game_id),
                    "win_probability": own[3],
                    "expected_points": float(own[2]),
                    "opponent_expected_points": float(other[2]),
                }
            )

    return (
        pd.DataFrame(rows, columns=columns)
        .sort_values(
            ["week", "win_probability", "team"],
            ascending=[True, False, True],
        )
        .reset_index(drop=True)
    )


def score_prediction_table(
    probabilities: pd.DataFrame,
    week: int,
) -> pd.DataFrame:
    """Create one compact score-prediction row per SEC-related game."""
    week_rows = probabilities[
        probabilities["week"] == int(week)
    ].copy()

    output = []
    for game_id, group in week_rows.groupby("game_id", sort=False):
        row = group.iloc[0]

        if row["location"] == "Home":
            home_team = str(row["team"])
            away_team = str(row["opponent"])
            home_score = float(row["expected_points"])
            away_score = float(row["opponent_expected_points"])
            home_win = float(row["win_probability"])
        else:
            away_team = str(row["team"])
            home_team = str(row["opponent"])
            away_score = float(row["expected_points"])
            home_score = float(row["opponent_expected_points"])
            home_win = 1.0 - float(row["win_probability"])

        away_win = 1.0 - home_win
        if home_win >= away_win:
            favorite = home_team
            favorite_probability = home_win
        else:
            favorite = away_team
            favorite_probability = away_win

        output.append(
            {
                "Game": f"{away_team} @ {home_team}",
                "Away Pred.": round(away_score, 1),
                "Home Pred.": round(home_score, 1),
                "Projected Winner": favorite,
                "Win %": round(100 * favorite_probability, 1),
                "Projected Margin": round(abs(home_score - away_score), 1),
                "Projected Total": round(home_score + away_score, 1),
                "_order": favorite_probability,
            }
        )

    if not output:
        return pd.DataFrame(
            columns=[
                "Game",
                "Away Pred.",
                "Home Pred.",
                "Projected Winner",
                "Win %",
                "Projected Margin",
                "Projected Total",
            ]
        )

    return (
        pd.DataFrame(output)
        .sort_values(["_order", "Game"], ascending=[False, True])
        .drop(columns="_order")
        .reset_index(drop=True)
    )



# =============================================================================
# Recommended-pick score distributions
# =============================================================================

def build_recommended_pick_score_charts(
    probabilities: pd.DataFrame,
    plan: list[tuple[int, tuple[int, ...]]],
    bundle: predictor.ModelBundle,
    planning_start_week: int,
) -> list[dict]:
    """Build two-team score distributions for this week's recommended pick(s).

    Uses the same exact outcomes + score_distribution path as
    score_predictor_gpu.py.  The projected winner is labeled blue in the
    display layer and the projected loser red.
    """
    selected_ids: tuple[int, ...] | None = None
    for week, team_ids in plan:
        if int(week) == int(planning_start_week):
            selected_ids = tuple(int(team_id) for team_id in team_ids)
            break

    if not selected_ids:
        return []

    lookup = probabilities.set_index(["week", "team_id"], drop=False)
    charts: list[dict] = []

    for team_id in selected_ids:
        row = lookup.loc[(int(planning_start_week), int(team_id))]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]

        recommended_team = str(row["team"])
        opponent_team = str(row["opponent"])
        recommended_win_probability = float(row["win_probability"])
        opponent_win_probability = 1.0 - recommended_win_probability

        if str(row["location"]) == "Home":
            expected_home = float(row["expected_points"])
            expected_away = float(row["opponent_expected_points"])
            recommended_scores_are_home = True
            matchup_label = f"{opponent_team} @ {recommended_team}"
        else:
            expected_home = float(row["opponent_expected_points"])
            expected_away = float(row["expected_points"])
            recommended_scores_are_home = False
            matchup_label = f"{recommended_team} @ {opponent_team}"

        home_scores, away_scores = score_outcomes.game_outcomes(
            expected_home=expected_home,
            expected_away=expected_away,
            bundle=bundle,
        )

        recommended_scores = (
            home_scores if recommended_scores_are_home else away_scores
        )
        opponent_scores = (
            away_scores if recommended_scores_are_home else home_scores
        )

        recommended_distribution = score_outcomes.score_distribution(
            recommended_scores
        )
        opponent_distribution = score_outcomes.score_distribution(
            opponent_scores
        )

        recommended_p10 = score_outcomes.score_percentile(
            recommended_scores, 10
        )
        recommended_p90 = score_outcomes.score_percentile(
            recommended_scores, 90
        )
        opponent_p10 = score_outcomes.score_percentile(opponent_scores, 10)
        opponent_p90 = score_outcomes.score_percentile(opponent_scores, 90)

        # Merge both distributions onto one score axis so Streamlit and the
        # printable SVG use exactly the same data.
        comparison = (
            recommended_distribution.rename(
                columns={"Probability": recommended_team}
            )
            .merge(
                opponent_distribution.rename(
                    columns={"Probability": opponent_team}
                ),
                on="Score",
                how="outer",
            )
            .fillna(0.0)
            .sort_values("Score")
            .reset_index(drop=True)
        )

        if recommended_win_probability >= opponent_win_probability:
            winner_team = recommended_team
            loser_team = opponent_team
            winner_win_probability = recommended_win_probability
            loser_win_probability = opponent_win_probability
            winner_expected_score = float(row["expected_points"])
            loser_expected_score = float(row["opponent_expected_points"])
            winner_p10 = float(recommended_p10)
            winner_p90 = float(recommended_p90)
            loser_p10 = float(opponent_p10)
            loser_p90 = float(opponent_p90)
        else:
            winner_team = opponent_team
            loser_team = recommended_team
            winner_win_probability = opponent_win_probability
            loser_win_probability = recommended_win_probability
            winner_expected_score = float(row["opponent_expected_points"])
            loser_expected_score = float(row["expected_points"])
            winner_p10 = float(opponent_p10)
            winner_p90 = float(opponent_p90)
            loser_p10 = float(recommended_p10)
            loser_p90 = float(recommended_p90)

        charts.append(
            {
                "team_id": int(team_id),
                "recommended_team": recommended_team,
                "opponent": opponent_team,
                "location": str(row["location"]),
                "matchup": matchup_label,
                "recommended_win_probability": recommended_win_probability,
                "opponent_win_probability": opponent_win_probability,
                "recommended_expected_score": float(row["expected_points"]),
                "opponent_expected_score": float(
                    row["opponent_expected_points"]
                ),
                "recommended_p10": float(recommended_p10),
                "recommended_p90": float(recommended_p90),
                "opponent_p10": float(opponent_p10),
                "opponent_p90": float(opponent_p90),
                "winner_team": winner_team,
                "loser_team": loser_team,
                "winner_win_probability": float(winner_win_probability),
                "loser_win_probability": float(loser_win_probability),
                "winner_expected_score": float(winner_expected_score),
                "loser_expected_score": float(loser_expected_score),
                "winner_p10": float(winner_p10),
                "winner_p90": float(winner_p90),
                "loser_p10": float(loser_p10),
                "loser_p90": float(loser_p90),
                "comparison_distribution": comparison,
            }
        )

    return charts
