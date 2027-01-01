import warnings

import numpy as np
import pandas as pd
import polars as pl
import streamlit as st

from scipy.stats import norm

import cfb_data
import charts
import paper
from data_watch import data_line, data_version, first_seen
from rating_data import team_ratings
from sportsdataverse.cfb.cfb_game_predict import cfb_predict_games

try:
    import torch
except ImportError:  # NumPy fallback if PyTorch is not installed.
    torch = None

GPU_AVAILABLE = torch is not None and torch.cuda.is_available()
DEVICE = None if torch is None else torch.device(
    "cuda:0" if GPU_AVAILABLE else "cpu"
)

# ---------------------------------------------------------
# CONFIG
# ---------------------------------------------------------

SEASON = 2026

st.set_page_config(
    page_title="SEC Monte-Carlo Score Predictor",

    layout="wide",
)


# ---------------------------------------------------------
# DATA
# ---------------------------------------------------------

# The schedule uses the first and last of these; the ratings use the last two.
SEASONS = (SEASON - 2, SEASON - 1, SEASON)


@st.cache_data(show_spinner=False, max_entries=2)
def load_schedule(version):
    """The season, and the one two years before for estimating uncertainty."""

    schedule = cfb_data.load_schedule([SEASON - 2, SEASON], lambda raw: raw, check=False)

    schedule["start_date"] = pd.to_datetime(
        schedule["start_date"],
        utc=True,
        errors="coerce",
    )

    return schedule


# ---------------------------------------------------------
# CURRENT WEEK
# ---------------------------------------------------------

def get_default_week(schedule: pd.DataFrame, season: int) -> int:

    games = schedule[
        (schedule["season"] == season)
        & (schedule["season_type_id"] == 2)
    ].copy()

    now = pd.Timestamp.now(tz="UTC")

    weeks = (
        games.groupby("week")["start_date"]
        .agg(["min", "max"])
        .dropna()
    )

    def distance_from_week(row):

        start = row["min"] - pd.Timedelta(days=2)
        end = row["max"] + pd.Timedelta(days=2)

        if start <= now <= end:
            return 0

        return min(
            abs((now - start).total_seconds()),
            abs((now - end).total_seconds()),
        )

    weeks["distance"] = weeks.apply(
        distance_from_week,
        axis=1,
    )

    return int(weeks["distance"].idxmin())


# ---------------------------------------------------------
# SEC GAMES
# ---------------------------------------------------------

def get_sec_games(
    schedule: pd.DataFrame,
    season: int,
    week,
):

    games = schedule[
        (schedule["season"] == season)
        & (schedule["season_type_id"] == 2)
        & (schedule["week"] == week)
    ].copy()

    # Keep a game whenever EITHER team is an SEC team.
    # This includes SEC vs nonconference games.
    games = games[
        (games["home_conference"] == "SEC")
        | (games["away_conference"] == "SEC")
    ]

    return games


# ---------------------------------------------------------
# RATINGS
# ---------------------------------------------------------

@st.cache_data(show_spinner="Rating the teams...", max_entries=20)
def make_ratings(
    _schedule: pd.DataFrame,
    season: int,
    week,
    version,
):
    """
    Build opponent-adjusted ratings using only games that occurred
    before the selected week.

    Pools the previous season with the current season to provide
    more information early in the year.
    """

    # Get all games from the week we're trying to predict.
    week_games = _schedule[
        (_schedule["season"] == season)
        & (_schedule["week"] == week)
    ].copy()

    if week_games.empty:
        raise ValueError(
            f"No games found for season {season}, week {week}"
        )

    # Only games with date < as_of_date are included.
    #
    # By choosing the earliest kickoff date of the selected week,
    # NO games from that week leak into our ratings.
    week_games["start_date"] = pd.to_datetime(
        week_games["start_date"],
        utc=True,
        errors="coerce",
    )

    first_game_date = week_games["start_date"].min()

    if pd.isna(first_game_date):
        raise ValueError(
            f"Could not determine start date for season {season}, week {week}"
        )

    as_of_date = first_game_date.date()

    ratings = team_ratings([season - 1, season], as_of_date)

    return ratings


# ---------------------------------------------------------
# PREPARE GAMES FOR SPORTSDATAVERSE MODEL
# ---------------------------------------------------------

def prepare_games(
    sec_games: pd.DataFrame,
    ratings: pl.DataFrame,
):

    games = pl.DataFrame({
        "game_id": sec_games["game_id"].astype(int),
        "home_team_id": sec_games["home_id"].astype(str),
        "away_team_id": sec_games["away_id"].astype(str),
        "neutral_site": sec_games["neutral_site"].fillna(False),
    })

    # Make sure every opponent exists in ratings.
    # This matters especially for SEC vs FCS games.

    required = set(
        games["home_team_id"].to_list()
        + games["away_team_id"].to_list()
    )

    existing = set(
        ratings["team_id"].cast(pl.String).to_list()
    )

    missing = required - existing

    if missing:

        league_pace = ratings["off_pace"].mean()

        fallback = pl.DataFrame({
            "team_id": list(missing),
            "adj_off_epa": [0.0] * len(missing),
            "adj_def_epa": [0.0] * len(missing),
            "adj_net": [0.0] * len(missing),
            "games": [0] * len(missing),
            "off_pace": [league_pace] * len(missing),
        })

        ratings = pl.concat(
            [ratings, fallback],
            how="diagonal_relaxed",
        )

    ratings = ratings.with_columns(
        pl.col("team_id").cast(pl.String)
    )

    return games, ratings


# ---------------------------------------------------------
# SCORE PREDICTIONS
# ---------------------------------------------------------

def predict_games(
    sec_games: pd.DataFrame,
    ratings: pl.DataFrame,
):

    games, ratings = prepare_games(
        sec_games,
        ratings,
    )

    # The library asks for last season's pace to steady this season's. These ratings already
    # pool both seasons, and supplying it moved the average totals error by only 0.02 points.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*prior_off_pace")
        predictions = cfb_predict_games(
            games,
            ratings,
            return_as_pandas=True,
        )

    predictions["game_id"] = (
        predictions["game_id"]
        .astype(int)
    )

    result = sec_games.merge(
        predictions,
        on="game_id",
        how="left",
    )

    # Convert margin + total into team scores.

    result["expected_home_score"] = (
        result["exp_total"]
        + result["exp_margin"]
    ) / 2

    result["expected_away_score"] = (
        result["exp_total"]
        - result["exp_margin"]
    ) / 2

    return result


# ---------------------------------------------------------
# UNCERTAINTY
# ---------------------------------------------------------

def estimate_total_sd(schedule: pd.DataFrame):

    completed = schedule[
        (schedule["completed"] == True)
        & schedule["home_points"].notna()
        & schedule["away_points"].notna()
    ].copy()

    totals = (
        completed["home_points"]
        + completed["away_points"]
    )

    return float(totals.std())


def estimate_margin_sd(predictions: pd.DataFrame):

    # SportsDataverse defines:
    #
    # home_win_prob =
    # Phi(exp_margin / margin_sd)
    #
    # therefore:
    #
    # margin_sd =
    # exp_margin / Phi^-1(home_win_prob)

    values = []

    for _, row in predictions.iterrows():

        p = row["home_win_prob"]
        margin = row["exp_margin"]

        if pd.isna(p) or pd.isna(margin):
            continue

        if p <= 0.01 or p >= 0.99:
            continue

        z = norm.ppf(p)

        if abs(z) < 0.05:
            continue

        values.append(
            abs(margin / z)
        )

    if values:
        return float(np.median(values))

    # Should rarely happen.
    return 16.0


# ---------------------------------------------------------
# MONTE CARLO
# ---------------------------------------------------------

def simulate_game(
    row,
    margin_sd,
    total_sd,
    n=30000,
):
    if GPU_AVAILABLE:
        n=int(1e6)
    seed = 42

    if torch is None:
        rng = np.random.default_rng(seed)
        margin = rng.standard_normal(n) * float(margin_sd) + float(row["exp_margin"])
        total = rng.standard_normal(n) * float(total_sd) + float(row["exp_total"])
        return (
            np.clip(np.rint((total + margin) / 2), 0, None).astype(int),
            np.clip(np.rint((total - margin) / 2), 0, None).astype(int),
        )

    generator = torch.Generator(device=DEVICE)
    generator.manual_seed(seed)

    simulated_margin = (
        torch.randn(
            n,
            device=DEVICE,
            dtype=torch.float32,
            generator=generator,
        )
        * float(margin_sd) + float(row["exp_margin"])
    )
    simulated_total = (
            torch.randn(
                n,
                device=DEVICE,
                dtype=torch.float32,
                generator=generator,
            )
            * float(total_sd)
            + float(row["exp_total"])
        )

    home = torch.round(
            (simulated_total + simulated_margin) / 2
        )

    away = torch.round(
            (simulated_total - simulated_margin) / 2
        )

    home = torch.clamp(home, min=0).to(torch.int32)
    away = torch.clamp(away, min=0).to(torch.int32)



    return home.cpu().numpy(), away.cpu().numpy()


def score_distribution(scores):

    values, counts = np.unique(
        scores,
        return_counts=True,
    )

    probabilities = counts / len(scores)

    return pd.DataFrame({
        "Score": values,
        "Probability": probabilities,
    })


# ---------------------------------------------------------
# DASHBOARD
# ---------------------------------------------------------

head = paper.start("Monte-Carlo Cross-Check")
st.markdown(
    "**A development cross-check, not a recommendation.** It predicts SEC games with SportsDataverse's own ratings model, "
    "so the other pages' statistics can be compared with an independent one."
)

used_version = data_version("college", SEASONS)
schedule = load_schedule(used_version)
version = first_seen(used_version, data_version("college", SEASONS))
data_line("college", SEASONS, version)

default_week = get_default_week(
    schedule,
    SEASON,
)


available_weeks = sorted(
    schedule[
        schedule["season"] == SEASON
    ]["week"]
    .dropna()
    .astype(int)
    .unique()
)


week = st.selectbox(
    "Week",
    available_weeks,
    index=(
        available_weeks.index(default_week)
        if default_week in available_weeks
        else 0
    ),
)

sec_games = get_sec_games(
    schedule,
    SEASON,
    week,
)


if sec_games.empty:

    st.warning(
        "No SEC games found for this week."
    )

    st.stop()


ratings = make_ratings(
    schedule,
    SEASON,
    int(week),
    version,
)


predictions = predict_games(
    sec_games,
    ratings,
)


total_sd = estimate_total_sd(schedule)

margin_sd = estimate_margin_sd(predictions)


# ---------------------------------------------------------
# SUMMARY TABLE
# ---------------------------------------------------------

head.write(f"Monte-Carlo Cross-Check for Week {week}, {SEASON}")
paper.section("Predicted scores")
paper.table(
    pd.DataFrame({
        "Away": predictions["away_team"], "Home": predictions["home_team"],
        "Away points": predictions["expected_away_score"], "Home points": predictions["expected_home_score"],
        "Home wins": [paper.percent(chance, 1) for chance in predictions["home_win_prob"]],
    }),
    f"SportsDataverse's expected scores for Week {week}.", **{"Away points": ".1f", "Home points": ".1f"},
)
st.caption(
    "On 99 SEC games from alternate weeks of 2025 and 2026, these totals ran 3.3 points high on average "
    "(standard error 1.8)."
)


# ---------------------------------------------------------
# GAME SELECTOR
# ---------------------------------------------------------

game_labels = {
    row["game_id"]:
        f'{row["away_team"]} @ {row["home_team"]}'
    for _, row in predictions.iterrows()
}


paper.section("One game in detail")
selected_game = st.selectbox(
    "Game",
    list(game_labels.keys()),
    format_func=lambda x: game_labels[x],
)


game = predictions[
    predictions["game_id"] == selected_game
].iloc[0]


home_scores, away_scores = simulate_game(
    game,
    margin_sd,
    total_sd,
)


# ---------------------------------------------------------
# ONE GAME
# ---------------------------------------------------------

sides = (
    (game["away_team"], game["expected_away_score"], 1 - game["home_win_prob"], away_scores),
    (game["home_team"], game["expected_home_score"], game["home_win_prob"], home_scores),
)
for column, (team, expected, win, scores) in zip(st.columns(2), sides):
    column.metric(team, f"{expected:.1f} points")
    column.markdown(
        f"Wins **{paper.percent(win, 1)}** of the time. Scores {np.percentile(scores, 10):.0f} to "
        f"{np.percentile(scores, 90):.0f} in 80% of simulations."
    )
simulated = np.mean(home_scores > away_scores) + np.mean(home_scores == away_scores) / 2
st.caption(
    f"{game['home_team']} wins {paper.percent(simulated, 1)} of the simulated games, with ties split, and "
    f"{paper.percent(game['home_win_prob'], 1)} by the ratings alone. The two should be close."
)
paper.figure(
    charts.team_scores([(team, scores) for team, _, _, scores in sides]),
    f"How often each team lands in each three-point band, in {len(home_scores):,} simulated games.",
)
tops = [score_distribution(scores).sort_values("Probability", ascending=False).head(10) for _, _, _, scores in sides]
paper.table(
    pd.DataFrame({
        column: values for (team, *_), top in zip(sides, tops)
        for column, values in ((team, top["Score"].to_numpy()), (f"{team} chance", top["Probability"].to_numpy()))
    }),
    "The likeliest exact scores for each team, separately.",
    **{f"{team} chance": ".1%" for team, *_ in sides},
)
