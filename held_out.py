"""Past weeks predicted by forests that saw only earlier weeks, kept so each is done once.

Both leagues' win chances come from the errors of these predictions.
"""

from __future__ import annotations

import hashlib
import logging

import joblib
import numpy as np
import sklearn

import training

log = logging.getLogger(__name__)

# One season and set of settings has about 60 weeks in the NFL and 40 in college.
KEEP_WEEKS = 600


def fingerprint(settings: tuple, x: np.ndarray, y: np.ndarray, asked: np.ndarray) -> str:
    """Names one refit by everything that decides its predictions. The forest reads float32."""
    found = hashlib.sha256(repr((*settings, sklearn.__version__, x.shape, asked.shape)).encode())
    for part in (x.astype(np.float32), y.astype(float), asked.astype(np.float32)):
        found.update(np.ascontiguousarray(part))
    return found.hexdigest()


def predict(weeks: list[tuple], settings: tuple, grow, known: dict[str, np.ndarray], progress=None) -> list[np.ndarray]:
    """One prediction array per week, each week given as (past inputs, past points, its inputs).

    ``known`` holds earlier refits by fingerprint and gains the new ones as they finish, so
    a stopped run carries on where it was. ``progress(done, total)`` is told about new refits.
    """
    names = [fingerprint(settings, *week) for week in weeks]
    new = [(name, week) for name, week in zip(names, weeks) if name not in known]
    for done, (name, (x, y, asked)) in enumerate(new):
        if progress:
            progress(done, len(new))
        known[name] = grow(x, y).predict(asked)
    # Also the last chance to stop before anything is saved, even when no week was new.
    if progress:
        progress(len(new), len(new))
    return [known[name] for name in names]


class Kept:
    """``with Kept(league) as known``: the saved weeks, saved again with any new ones.

    Also when training is stopped partway, so the finished weeks needn't be done again.
    """

    def __init__(self, league: str):
        self.path = training.MODELS_DIR / league / "held_out.weeks"

    def __enter__(self) -> dict[str, np.ndarray]:
        try:
            self.known = joblib.load(self.path)
        except FileNotFoundError:
            self.known = {}
        except Exception as error:  # A damaged pickle can raise nearly anything.
            log.warning("Ignoring the unreadable held-out predictions (%s).", error)
            self.known = {}
        self.had = len(self.known)
        return self.known

    def __exit__(self, *_) -> None:
        if len(self.known) == self.had:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.name + ".new")
        joblib.dump(dict(list(self.known.items())[-KEEP_WEEKS:]), temporary)
        temporary.replace(self.path)
