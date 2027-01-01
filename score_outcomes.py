"""Exact score outcomes from held-out prediction errors.

A predicted score plus one held-out error is one possible final score, and every
held-out game is equally likely. Drawing errors at random only approximates that
list, so these functions use the whole list: with 71 held-out games, 71 outcomes.

This removes sampling noise. It does not add information: a probability built
from 71 games moves in steps of 1/71, and is as uncertain as 71 games make it.
"""

from __future__ import annotations

import math

from types import SimpleNamespace

import numpy as np
import pandas as pd

MIN_PAIRED_GAMES = 20


def residual_pairs(bundle) -> tuple[np.ndarray, np.ndarray]:
    """Return equally likely (home error, away error) pairs.

    With too few complete games, home and away errors are treated as independent,
    so every combination of two errors is one outcome.
    """
    paired = bundle.paired_residuals
    if len(paired) >= MIN_PAIRED_GAMES:
        return (
            paired["home_residual"].to_numpy(dtype=float),
            paired["away_residual"].to_numpy(dtype=float),
        )

    errors = np.asarray(bundle.all_residuals, dtype=float)
    if errors.size == 0:
        raise ValueError("No validation residuals are available for score outcomes.")
    return np.repeat(errors, errors.size), np.tile(errors, errors.size)


def both_ways(bundle) -> SimpleNamespace:
    """The errors for a bowl at a neutral site: neither side is at home, so each pair counts both ways round."""
    pairs = bundle.paired_residuals[["home_residual", "away_residual"]]
    turned = pairs.set_axis(["away_residual", "home_residual"], axis=1)
    return SimpleNamespace(paired_residuals=pd.concat([pairs, turned], ignore_index=True), all_residuals=bundle.all_residuals)


def _scores(expected, errors: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(expected + errors), 0, None).astype(int)


def game_outcomes(
    expected_home: float, expected_away: float, bundle
) -> tuple[np.ndarray, np.ndarray]:
    """Every equally likely final score for one game, as (home, away) arrays."""
    home_error, away_error = residual_pairs(bundle)
    return (
        _scores(float(expected_home), home_error),
        _scores(float(expected_away), away_error),
    )


def games_outcomes(
    expected_home, expected_away, bundle
) -> tuple[np.ndarray, np.ndarray]:
    """game_outcomes() for many games. Shape is (games, outcomes)."""
    home = np.asarray(expected_home, dtype=float).reshape(-1)
    away = np.asarray(expected_away, dtype=float).reshape(-1)
    if home.shape != away.shape:
        raise ValueError("expected_home and expected_away must have matching shapes")
    home_error, away_error = residual_pairs(bundle)
    return _scores(home[:, None], home_error), _scores(away[:, None], away_error)


def game_probabilities_batch(home, away):
    """Return home-win, away-win and tie probabilities, one per row."""
    home = np.asarray(home)
    away = np.asarray(away)
    return (
        np.mean(home > away, axis=-1),
        np.mean(away > home, axis=-1),
        np.mean(home == away, axis=-1),
    )


def game_probabilities(home, away) -> tuple[float, float, float]:
    home_win, away_win, tie = game_probabilities_batch(home, away)
    return float(home_win), float(away_win), float(tie)


def score_distribution(scores) -> pd.DataFrame:
    values, counts = np.unique(np.asarray(scores), return_counts=True)
    return pd.DataFrame({"Score": values, "Probability": counts / np.size(scores)})


def likely_final_scores(home, away, top_n: int = 12) -> pd.DataFrame:
    """Most common exact finals; equally likely ones are listed by score."""
    outcomes = pd.DataFrame({"Away": np.asarray(away), "Home": np.asarray(home)})
    result = (
        outcomes.groupby(["Away", "Home"]).size().rename("Count").reset_index()
        .sort_values(["Count", "Away", "Home"], ascending=[False, True, True])
        .head(top_n)
        .reset_index(drop=True)
    )
    result["Probability"] = result["Count"] / len(outcomes)
    return result.drop(columns="Count")


def score_percentile(scores, percentile: int) -> float:
    """The lowest score that at least ``percentile`` % of outcomes don't exceed.

    Always one of the listed scores: interpolating between two of them would invent
    a score that no held-out game produced.
    """
    return float(score_percentiles(np.asarray(scores).reshape(1, -1), percentile)[0])


def score_percentiles(scores: np.ndarray, percentile: int) -> np.ndarray:
    """score_percentile() for many games. ``scores`` has one row per game."""
    count = scores.shape[-1]
    place = max(math.ceil(count * int(percentile) / 100), 1) - 1
    return np.partition(scores, place, axis=-1)[..., place]


def chances_and_ranges(expected_home, expected_away, home_errors, away_errors, past) -> np.ndarray:
    """Win chances and 80% ranges for many games, one row each.

    Each game uses only the first ``past`` errors, so a past game can be judged by what
    was known before it. Columns: home and away chances, with equal scores split between
    them, then home low, home high, away low and away high.
    """
    expected_home, expected_away, past = map(np.asarray, (expected_home, expected_away, past))
    out = np.empty((len(past), 6))
    for count in np.unique(past):
        now = past == count
        home = _scores(expected_home[now, None], home_errors[:count])
        away = _scores(expected_away[now, None], away_errors[:count])
        home_win, away_win, tie = game_probabilities_batch(home, away)
        out[now] = np.column_stack([
            home_win + tie / 2, away_win + tie / 2,
            *(score_percentiles(scores, q) for scores in (home, away) for q in (10, 90)),
        ])
    return out


def precision_note(paired_residuals, all_residuals) -> str:
    """Say in plain words how far the percentages can be trusted."""
    paired = len(paired_residuals)
    if paired >= MIN_PAIRED_GAMES:
        source, count = f"{paired} held-out games", paired
    else:
        count = len(all_residuals)
        source = f"{count} held-out team scores"
    if count == 0:
        return "No held-out games are available to estimate uncertainty."
    margin = 100 * 1.96 * math.sqrt(0.25 / count)
    return (
        f"Percentages come from the model's errors in {source}, so the decimals "
        f"are not precision: a win probability near 50% could be off by about "
        f"{margin:.0f} points either way from the small sample alone, and a "
        "100% means it never lost in that sample, not that it can't."
    )


def percent(chance: float, digits: int = 0) -> str:
    """Never "0%" or "100%": a sample of past games can't show that something is certain."""
    text, edge = f"{chance:.{digits}%}", 0.1 ** digits
    if text == f"{0:.{digits}%}":
        return f"under {edge:.{digits}f}%"
    return f"over {100 - edge:.{digits}f}%" if text == f"{1:.{digits}%}" else text
