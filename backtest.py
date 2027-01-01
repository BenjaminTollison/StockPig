"""Comparing training settings on past games: the reference for the phone's model/backtest.js.

A trial is a list of tested games in date order. Each is a dictionary with ``id``, ``season``, ``week``,
``expected``, ``score``, ``average`` and ``line`` (home, away; the line may be None), ``shown`` and ``even``.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from optimize import normal_below
import score_outcomes

MIN_ERRORS = 20
# Fewer games or weeks than these say nothing about a difference.
MIN_GAMES, MIN_WEEKS = 50, 10


def width(count: int) -> float:
    """How wide a margin has to be for one in twenty to be fooled by chance in any of ``count`` comparisons."""
    low, high = 0.0, 10.0
    while high - low > 1e-9:
        middle = (low + high) / 2
        low, high = (middle, high) if normal_below(middle) < 1 - 0.025 / max(count, 1) else (low, middle)
    return low


def enough(games: pd.DataFrame) -> bool:
    return len(games) >= MIN_GAMES and len(games.groupby(["season", "week"])) >= MIN_WEEKS


def judge(games: list[dict]) -> pd.DataFrame:
    """One row per shown game, by id. Win chances use only the errors of earlier weeks."""
    weeks = [(game["season"], game["week"]) for game in games]
    errors = np.array([np.subtract(game["score"], game["expected"]) for game in games], float).reshape(-1, 2)
    rows = []
    for game, week in zip(games, weeks):
        seen = weeks.index(week)
        if not game["shown"] or seen < MIN_ERRORS:
            continue
        bundle = SimpleNamespace(
            paired_residuals=pd.DataFrame(errors[:seen], columns=["home_residual", "away_residual"]), all_residuals=errors[:seen].ravel()
        )
        if game["even"]:
            bundle = score_outcomes.both_ways(bundle)
        home, _, tie = score_outcomes.game_probabilities(*score_outcomes.game_outcomes(*game["expected"], bundle))
        home += tie / 2
        margin = game["score"][0] - game["score"][1]

        def off(by):
            return float(np.mean(np.abs(np.subtract(game["score"], by))))

        rows.append({
            "id": game["id"], "season": game["season"], "week": game["week"], "score": tuple(game["score"]), "off": off(game["expected"]),
            "right": float(margin > 0 if home >= 0.5 - 1e-9 else margin < 0), "brier": (home - (np.sign(margin) + 1) / 2) ** 2,
            "average": off(game["average"]), "line": off(game["line"]) if game["line"] else np.nan,
        })
    return pd.DataFrame(rows).set_index("id")


def compare(trials: list[list[dict]], base: int, tried: int = 0) -> dict:
    """Every trial on the games they share. The latest season with enough games is only a check.

    ``tried`` counts every setting tested on these games, also those no longer kept.
    """
    judged = [judge(games) for games in trials]
    now = judged[base]
    shared = [game for game in now.index if all(game in games.index and games.at[game, "score"] == now.at[game, "score"] for games in judged)]
    judged = [games.loc[shared] for games in judged]
    now, season = judged[base], judged[base]["season"].to_numpy()
    years = sorted(set(season.tolist()))
    large = [year for year in years if enough(now[season == year])]
    check = large[-1] if large else None
    groups = {"all": season > 0, **{str(year): season == year for year in years}}
    if check is not None:
        groups |= {"earlier": season < check, "check": season >= check}
    groups = {name: inside for name, inside in groups.items() if inside.any()}
    wide = width(max(tried, len(trials) - 1))
    found = []
    for t, games in enumerate(judged):
        figures = {}
        for name, inside in groups.items():
            ours = games[inside]
            by = ours["off"] - now[inside]["off"]
            weekly = (by - by.mean()).groupby([ours["season"], ours["week"]]).sum()
            error = np.sqrt((weekly ** 2).sum() * len(weekly) / (len(weekly) - 1)) / len(ours) if len(weekly) >= MIN_WEEKS else None
            figures[name] = {
                "games": len(ours), "off": ours["off"].mean(), "right": ours["right"].mean(), "brier": ours["brier"].mean(),
                "change": by.mean(), "margin": None if error is None else wide * error,
            }
        if t == base:
            verdict = "current"
        elif "earlier" not in groups or not enough(now[groups["earlier"]]):
            verdict = "unknown"
        elif abs(figures["earlier"]["change"]) <= figures["earlier"]["margin"]:
            verdict = "same"
        elif figures["earlier"]["change"] > 0:
            verdict = "worse"
        else:
            verdict = "better" if figures["check"]["change"] < 0 else "unconfirmed"
        found.append({"figures": figures, "verdict": verdict})
    return {"check": check, "trials": found, "average": {name: now[inside]["average"].mean() for name, inside in groups.items()}}
