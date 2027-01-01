"""The NFL model's heavier steps in Blood, when the library has been built.

    python blood/build.py --native

nfl_model.py and score_outcomes.py hold the same steps in Python. They are the reference
and are used when there is no library, when it was built from other sources, or when
STOCKPIG_BLOOD=0. tests/test_blood_stats.py checks that both give the same numbers.
"""

from __future__ import annotations

import ctypes
import logging
import os

import numpy as np

from blood import build

log = logging.getLogger(__name__)


def _load() -> ctypes.CDLL | None:
    if os.environ.get("STOCKPIG_BLOOD") == "0" or not build.LIBRARY.exists():
        return None
    if not build.current(build.LIBRARY):
        log.warning("The Blood library is out of date, so Python is used. Run: python blood/build.py --native")
        return None
    try:
        library = ctypes.CDLL(str(build.LIBRARY))
        library.blood_last_trap_code.restype = ctypes.c_int32
        return library
    except (OSError, AttributeError) as error:
        log.warning("The Blood library doesn't load here (%s), so Python is used.", error)
        return None


_library = _load()


def available() -> bool:
    return _library is not None


def _call(name: str, *arguments) -> None:
    passed = []
    for value in arguments:
        if isinstance(value, np.ndarray):
            if not value.flags.c_contiguous:
                raise ValueError("Blood needs arrays stored in one piece")
            passed += [ctypes.c_void_p(value.ctypes.data), ctypes.c_size_t(value.size)]
        elif isinstance(value, float):
            passed.append(ctypes.c_double(value))
        else:
            passed.append(ctypes.c_int64(value))
    function = getattr(_library, name)
    function.restype = None
    function(*passed)
    if code := _library.blood_last_trap_code():
        raise RuntimeError(f"{name} stopped in Blood (code {code})")


def _array(values, kind) -> np.ndarray:
    return np.ascontiguousarray(values, dtype=kind)


def form(team, known, played, weights, minimum: int) -> np.ndarray:
    """nfl_model._past_average: NaN where a team has too few earlier games."""
    out = np.full(played.shape, np.nan)
    _call(
        "stockpig_form", _array(team, np.uint32), _array(known, np.uint8), _array(played, float),
        _array(weights, float), int(np.max(team, initial=-1)) + 1, int(minimum), out,
    )
    return out


def ratings(order, home, team, opponent, points, teams: int, target: int, penalty: float, half_life: float):
    """nfl_model._weekly_ratings"""
    out, solution = np.full(len(order), np.nan), np.zeros(2 + 2 * teams)
    _call(
        "stockpig_ratings", _array(order, np.int64), _array(home, float), _array(team, np.uint32),
        _array(opponent, np.uint32), _array(points, float), int(target), float(penalty), float(half_life),
        out, solution,
    )
    return out, solution


def chances(expected_home, expected_away, home_errors, away_errors, past) -> np.ndarray:
    """score_outcomes.chances_and_ranges"""
    out = np.zeros((len(past), 6))
    _call(
        "stockpig_chances", _array(expected_home, float), _array(expected_away, float),
        _array(home_errors, float), _array(away_errors, float), _array(past, np.uint32), out,
    )
    return out
