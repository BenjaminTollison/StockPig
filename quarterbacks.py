"""Who is assumed to start at quarterback, and what he is worth in points.

A team's recent form was made by the quarterbacks who played in it. When another one is expected,
the forest doesn't know. So each passer gets a rating from his own earlier games, and the difference
between the assumed starter and the team's recent mix is added to the prediction.

Everything is as it was known before kickoff, as far as the files tell. Dated depth charts (since 2025)
are read as they were hours before. Older charts and the injury reports carry no usable time: they are
the week's final ones. No page code and no downloads here: see nfl_data.py. The phone's model/quarterbacks.js
does the same, step by step.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# A passer's earlier games count half as much after this many more.
HALF_LIFE = 16.0
# He is rated as if he had also made this many plays at a replacement's level, in expected points per play.
PULL, REPLACEMENT = 150.0, -0.08
# Pass plays in a game, and the points that a point of difference really moved scores by. The share was
# fitted on the held-out errors of 2016 to 2023, with the starters as assumed here.
PLAYS, SHARE = 35.0, 0.52
# The depth chart is read as it was this long before kickoff.
HOURS = 3
# Earlier seasons whose passing is read.
SEASONS = 8
RULED_OUT = ("Out", "Doubtful")
WEEKS = 22


@dataclass
class Known:
    """What is on file. Teams are today's abbreviations and weeks are in playing order across seasons."""

    # Every passer's games in playing order: id -> (orders, pass plays, expected points added).
    passing: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = field(default_factory=dict)
    names: dict[str, str] = field(default_factory=dict)
    # Depth charts by season and team, oldest first: (when, passers in order). `when` is a time, or a week in older seasons.
    charts: dict[tuple[int, str], list[tuple]] = field(default_factory=dict)
    # Passers ruled out of a game: (season, week, team, id).
    out: set[tuple[int, int, str, str]] = field(default_factory=set)


def read(passers: pd.DataFrame, charts: dict[int, pd.DataFrame], injuries: pd.DataFrame, moved: dict[str, str]) -> Known:
    """Puts nflverse's files in order. ``charts`` is by season; its files changed in 2025."""
    known = Known()
    games = passers[passers["position"] == "QB"].copy()
    games["plays"] = games["attempts"].fillna(0) + games["sacks_suffered"].fillna(0)
    games = games[(games["plays"] > 0) & games["passing_epa"].notna()]
    games["order"] = games["season"] * WEEKS + games["week"]
    for passer, own in games.sort_values(["order"]).groupby("player_id"):
        known.passing[passer] = own["order"].to_numpy(float), own["plays"].to_numpy(float), own["passing_epa"].to_numpy(float)
        known.names[passer] = own["player_display_name"].iloc[-1]
    for season, chart in charts.items():
        dated = "dt" in chart
        if dated:
            chart = chart[chart["pos_abb"] == "QB"].rename(columns={"dt": "when", "pos_rank": "rank", "player_name": "name"})
            chart = chart.assign(when=pd.to_datetime(chart["when"], utc=True).dt.tz_localize(None))
        else:
            chart = chart[(chart["position"] == "QB") & (chart["formation"] == "Offense")]
            chart = chart.rename(columns={"week": "when", "club_code": "team", "depth_team": "rank", "full_name": "name"})
        chart = chart.dropna(subset=["gsis_id", "team"]).assign(rank=lambda c: c["rank"].astype(int), team=lambda c: c["team"].replace(moved))
        for (team, when), listed in chart.sort_values(["when", "rank"], kind="stable").groupby(["team", "when"]):
            order, kept = list(dict.fromkeys(listed["gsis_id"])), known.charts.setdefault((int(season), team), [])
            known.names.update({passer: known.names.get(passer, name) for passer, name in zip(listed["gsis_id"], listed["name"])})
            # Only changes are kept.
            if not kept or kept[-1][1] != order:
                kept.append((when if dated else int(when), order))
    reported = injuries[(injuries["position"] == "QB") & injuries["report_status"].isin(RULED_OUT)]
    known.out = {
        (int(season), int(week), moved.get(team, team), passer)
        for season, week, team, passer in zip(reported["season"], reported["week"], reported["team"], reported["gsis_id"])
    }
    return known


def rating(known: Known, passer: str | None, order: int) -> float:
    """Expected points added per pass play, from his games before a week, pulled towards a replacement's."""
    plays = points = 0.0
    if passer in known.passing:
        orders, all_plays, all_points = known.passing[passer]
        before = int(np.searchsorted(orders, order))
        weight = 0.5 ** (np.arange(before)[::-1] / HALF_LIFE)
        plays, points = float((weight * all_plays[:before]).sum()), float((weight * all_points[:before]).sum())
    return (points + PULL * REPLACEMENT) / (plays + PULL)


def charted(known: Known, season: int, week: int, team: str, before: pd.Timestamp | None) -> list[str]:
    """The newest depth chart from before a time, or of a week at the latest."""
    found: list[str] = []
    for when, order in known.charts.get((season, team), []):
        if when <= week if isinstance(when, int) else before is not None and when < before:
            found = order
    return found


def add_points(
    known: Known, rows: pd.DataFrame, games: pd.DataFrame, target: int, settings, from_order: int, moved: dict[str, str],
    usual: frozenset[str] = frozenset(), chosen: dict[str, tuple] | None = None,
) -> pd.DataFrame:
    """For every row from a week on: who is assumed to start, and the points that adds.

    ``rows`` are nfl_model.team_games's. In games named in ``usual``, each team's most frequent starter
    of the season plays. ``chosen`` names a game's starters instead: {game: (home, away)}, each an id, "" for an
    unnamed backup, or None. Columns: passer (None for an unnamed backup), points, assumed, and others (who can be picked).
    """
    about = games.set_index("game_id").loc[rows["game_id"].unique()]
    starters = {
        side: dict(zip(about.index, about[side + "_qb_id"] if side + "_qb_id" in about else [None] * len(about))) for side in ("home", "away")
    }
    kickoff = dict(zip(about.index, kickoffs(about)))
    fades = 0.5 ** (np.arange(settings.history_games) / settings.half_life_games)
    season, week = divmod(target - 1, WEEKS)
    week += 1
    entering = [when for when, at in zip(about.index.map(kickoff), about["season"] * WEEKS + about["week"]) if at == target and pd.notna(when)]
    latest = max(entering) if entering else None
    played: dict[str, list[tuple[int, str]]] = {}
    rated: dict[tuple, float] = {}

    def rate(passer, order):
        key = passer, order
        if key not in rated:
            rated[key] = rating(known, passer, order)
        return rated[key]

    found = []
    for game, year, number, order, home, team, points in zip(
        rows["game_id"], rows["season"], rows["week"], rows["order"], rows["is_home"], rows["team"], rows["points"]
    ):
        past, passer, gain, assumed, others = played.setdefault(team, []), None, 0.0, None, ()
        if order >= from_order:
            at, ahead = min(order, target), order > target
            own, last = [who for when, who in past if when > year * WEEKS], past[-1][1] if past else None
            when = latest if ahead else kickoff[game]
            chart = charted(known, int(year), int(week if ahead else number), team, when - pd.Timedelta(hours=HOURS) if when is not None and pd.notna(when) else None)
            if game in usual:
                # The latest of those with the most starts.
                passer = max(reversed(own), key=own.count) if own else chart[0] if chart else last
            else:
                # A report is about one week's game. Later weeks have none yet.
                fit = lambda who: ahead or (int(year), int(number), team, who) not in known.out
                able = [who for who in chart if fit(who)]
                passer = able[0] if able else last if not chart and last and fit(last) else None
                others = tuple(chart)
            assumed, wish = passer, ((chosen or {}).get(game) or (None, None))[0 if home else 1]
            if wish is not None:
                passer = wish or None
            # Whoever plays can be picked, also when a newer chart no longer lists him.
            others += tuple(who for who in dict.fromkeys((assumed, passer)) if who and who not in others)
            recent = past[::-1][:settings.history_games]
            if recent:
                weights = fades[:len(recent)]
                mix = float(sum(w * rate(who, at) for w, (_, who) in zip(weights, recent)) / weights.sum())
                gain = SHARE * PLAYS * (rate(passer, at) - mix)
        found.append((passer, gain, assumed, others))
        starter = starters["home" if home else "away"].get(game)
        if not np.isnan(points) and isinstance(starter, str):
            past.append((order, starter))
    passers, gains, assumed, others = zip(*found) if found else ((), (), (), ())
    # As objects, so that None stays None.
    return pd.DataFrame({
        "passer": pd.Series(passers, rows.index, object), "points": pd.Series(gains, rows.index, float),
        "assumed": pd.Series(assumed, rows.index, object), "others": pd.Series(others, rows.index, object),
    })


def kickoffs(games: pd.DataFrame) -> pd.Series:
    """Kickoff in UTC. The schedule's times are Eastern."""
    if "gameday" not in games:
        return pd.Series(pd.NaT, index=games.index)
    clock = games["gametime"].where(games["gametime"].notna(), "13:00")
    when = pd.to_datetime(games["gameday"] + " " + clock, errors="coerce")
    return when.dt.tz_localize("America/New_York").dt.tz_convert("UTC").dt.tz_localize(None)
