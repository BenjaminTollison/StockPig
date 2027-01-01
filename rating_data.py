"""SportsDataverse's opponent-adjusted team ratings, worked out from the copies on disk.

Its function downloads whole seasons on every call. Here it reads the files that cfb_data
keeps instead, so the limits on asking the server hold. Its fit also builds a table with a
column per team for every play, about 2 GB. Here the same fit comes from sums per team.
"""

from __future__ import annotations

import datetime as dt
import sys

import numpy as np
import polars as pl
from sportsdataverse.cfb.cfb_ratings import cfb_ratings

import cfb_data

_library = sys.modules[cfb_ratings.__module__]
_library.load_cfb_pbp = lambda seasons: cfb_data.published_frames("pbp", seasons)
_library.load_cfb_schedule = lambda seasons: cfb_data.published_frames("schedule", seasons)


def _fit_opponent_ridge(clean: pl.DataFrame, ridge_lambda: float) -> tuple[pl.DataFrame, pl.DataFrame, float]:
    """The library's dropped_level_ridge, solved from its normal equations.

    Each play has a home-field value, one offence and one defence, and the first team of each
    side is the reference. So every product the fit needs is a sum over plays by team.
    """
    offences, defences = (sorted(clean[name].drop_nulls().unique().to_list()) for name in ("pos_team_id", "def_pos_team_id"))
    n, size = clean.height, len(offences) + len(defences) - 1
    # Column 0 is home field; the reference teams (and a missing team) get column -1, for none.
    offence, defence = (
        clean[name].replace_strict({team: start + place if place else -1 for place, team in enumerate(teams)},
                                   default=-1, return_dtype=pl.Int64).to_numpy()
        for name, teams, start in (("pos_team_id", offences, 0), ("def_pos_team_id", defences, len(offences) - 1))
    )
    home, epa = clean["hfa"].cast(pl.Float64).to_numpy(), clean["EPA"].cast(pl.Float64).to_numpy()
    total, square, side = np.zeros(size), np.zeros((size, size)), np.zeros(size)
    centred = epa - epa.mean()
    total[0], square[0, 0], side[0] = home.sum(), home @ home, home @ centred
    for column in (offence, defence):
        there = column >= 0
        at = column[there]
        count = np.bincount(at, minlength=size).astype(float)
        with_home = np.bincount(at, home[there], minlength=size)
        total += count
        square[np.diag_indices(size)] += count
        square[0] += with_home
        square[:, 0] += with_home
        side += np.bincount(at, centred[there], minlength=size)
    both = (offence >= 0) & (defence >= 0)
    met = np.bincount(offence[both] * size + defence[both], minlength=size * size).reshape(size, size)
    square += met + met.T
    mean = total / n
    square -= n * np.outer(mean, mean)
    spread = np.sqrt(np.maximum(np.diag(square), 0) / n)
    spread[spread == 0] = 1.0
    weights = np.linalg.solve(square / np.outer(spread, spread) + ridge_lambda * n * np.eye(size), side / spread) / spread
    intercept = float(epa.mean() - weights @ mean)
    split = len(offences)
    return (
        pl.DataFrame({"team_id": offences, "adjmodelOff": intercept + np.r_[0.0, weights[1:split]]}),
        pl.DataFrame({"team_id": defences, "adjmodelDef": intercept + np.r_[0.0, weights[split:]]}),
        intercept,
    )


_library._fit_opponent_ridge = _fit_opponent_ridge


def team_ratings(seasons: list[int], before: dt.date) -> pl.DataFrame:
    """Ratings from games played before a date. FCS teams are included, as SEC teams play them."""
    return cfb_ratings(seasons=seasons, as_of_date=before, fbs_only=False, return_as_pandas=False)
