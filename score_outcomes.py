"""Exact score outcomes from held-out prediction errors.

A predicted score plus one held-out error is one possible final score, and every
held-out game is equally likely. Drawing errors at random only approximates that
list, so these functions use the whole list: with 71 held-out games, 71 outcomes.

This removes sampling noise. It does not add information: a probability built
from 71 games moves in steps of 1/71, and is as uncertain as 71 games make it.
"""

from __future__ import annotations

import math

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
    ordered = np.sort(np.asarray(scores), axis=None)
    rank = math.ceil(ordered.size * int(percentile) / 100)
    return float(ordered[max(rank, 1) - 1])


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
