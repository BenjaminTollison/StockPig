"""SportsDataverse's opponent-adjusted team ratings, worked out from the copies on disk.

Its function downloads whole seasons on every call. Here it reads the files that cfb_data
keeps instead, so the limits on asking the server hold and it needs far less memory.
"""

from __future__ import annotations

import datetime as dt
import sys

import polars as pl
from sportsdataverse.cfb.cfb_ratings import cfb_ratings

import cfb_data

_library = sys.modules[cfb_ratings.__module__]
_library.load_cfb_pbp = lambda seasons: cfb_data.published_frames("pbp", seasons)
_library.load_cfb_schedule = lambda seasons: cfb_data.published_frames("schedule", seasons)


def team_ratings(seasons: list[int], before: dt.date) -> pl.DataFrame:
    """Ratings from games played before a date. FCS teams are included, as SEC teams play them."""
    return cfb_ratings(seasons=seasons, as_of_date=before, fbs_only=False, return_as_pandas=False)
