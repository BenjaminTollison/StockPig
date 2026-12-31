"""Training settings for each league, and trained models saved on disk.

Training happens only when the person asks for it. Until then the newest saved model is
used, and status() says what has changed since it was trained. A model may only predict
weeks at or after the one it was trained for, so it never knows a result it predicts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import platform

import joblib
import pandas as pd
import sklearn

log = logging.getLogger(__name__)

DATA = Path(__file__).resolve().parent / "data"
SETTINGS_DIR = DATA / "settings"
MODELS_DIR = DATA / "models"
# Raise a league's number when the same games and settings would now train a different model.
MODEL_VERSION = {"college": 1, "nfl": 2}
# Saved models per league; the oldest go first.
KEEP = 12


# =============================================================================
# Settings
# =============================================================================

@dataclass(frozen=True)
class CollegeTraining:
    # Completed games behind each team's recent form.
    lookback_games: int = 8
    first_season: int = 2024

    def __post_init__(self):
        _within("Games to look back", self.lookback_games, 3, 15)
        _within("First training season", self.first_season, 2018, 2100)

    def describe(self) -> str:
        return f"{self.lookback_games} games back, from {self.first_season}"


@dataclass(frozen=True)
class NflTraining:
    # Most games behind each team's recent form.
    history_games: int = 24
    # A game counts half as much as one this many games later.
    half_life_games: float = 6.0
    # Earlier seasons to learn from, plus the season so far.
    train_seasons: int = 3

    def __post_init__(self):
        _within("Games to look back", self.history_games, 4, 40)
        _within("Half-life", self.half_life_games, 1, 40)
        _within("Seasons to learn from", self.train_seasons, 1, 6)

    def describe(self) -> str:
        return (
            f"{self.history_games} games back, half weight after {self.half_life_games:g} games, "
            f"{self.train_seasons} earlier season{'s' if self.train_seasons > 1 else ''}"
        )


def _within(name: str, value, low, high) -> None:
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}.")


SETTINGS = {"college": CollegeTraining, "nfl": NflTraining}


def _path(league: str) -> Path:
    return SETTINGS_DIR / f"training_{league}.json"


def load_settings(league: str):
    kind = SETTINGS[league]
    try:
        saved = json.loads(_path(league).read_text())
        return kind(**{name: type(default)(saved[name]) for name, default in asdict(kind()).items()})
    except FileNotFoundError:
        pass
    except (OSError, ValueError, KeyError, TypeError) as error:
        log.warning("Ignoring unreadable training settings in %s (%s).", _path(league), error)
    return kind()


def save_settings(league: str, settings) -> None:
    _write_text(_path(league), json.dumps(asdict(settings), indent=2) + "\n")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".new")
    temporary.write_text(text)
    temporary.replace(path)


# =============================================================================
# Saved models
# =============================================================================

def made_with(league: str) -> str:
    """Saved files only load in the versions that wrote them."""
    return f"model {MODEL_VERSION[league]}, scikit-learn {sklearn.__version__}, Python {platform.python_version()}"


@dataclass(frozen=True)
class Record:
    """What a saved model was trained on and how well it did."""

    name: str
    # Trained for this season and week: it has seen only results from before it.
    season: int
    week: int
    settings: dict
    trained_at: str
    seconds: float
    rows: int
    # The newest week it learned from.
    through: str
    # MAE, RMSE, R² and Games on held-out games.
    accuracy: dict
    # Final scores it knows, by game: "season home-away".
    results: dict
    # The settings and accuracy of the model it took over from, if there was one.
    previous: dict | None = None
    made_with: str = ""

    def settings_of(self, league: str):
        return SETTINGS[league](**self.settings)

    def line(self, league: str) -> str:
        when = datetime.fromisoformat(self.trained_at).astimezone()
        return (
            f"Trained {when:%b} {when.day}, {when.year} at {when:%H:%M} on {self.rows:,} rows, "
            f"{self.settings_of(league).describe()}, through {self.through}"
        )


def known_results(games: pd.DataFrame) -> dict[str, str]:
    """Final scores in the form a Record keeps. Needs game_id, season, home and away."""
    return {
        str(game): f"{int(season)} {home:g}-{away:g}"
        for game, season, home, away in zip(games["game_id"], games["season"], games["home"], games["away"])
    }


def save_model(league: str, season: int, week: int, settings, model, *, previous: Record | None = None, **facts) -> Record:
    now = datetime.now(timezone.utc)
    record = Record(
        name=f"{int(season)}_{int(week):02d}_{now:%Y%m%dT%H%M%S%f}", season=int(season), week=int(week),
        settings=asdict(settings), trained_at=now.isoformat(), made_with=made_with(league),
        previous=previous and {"settings": previous.settings, "accuracy": previous.accuracy}, **facts,
    )
    folder = MODELS_DIR / league
    folder.mkdir(parents=True, exist_ok=True)
    model_file = folder / f"{record.name}.joblib"
    temporary = model_file.with_name(model_file.name + ".new")
    joblib.dump(model, temporary, compress=3)
    temporary.replace(model_file)
    # Written last: a model without its record is never used.
    _write_text(folder / f"{record.name}.json", json.dumps(asdict(record)) + "\n")
    for old in _records(league)[KEEP:]:
        delete_model(league, old)
    return record


def delete_model(league: str, record: Record) -> None:
    for ending in (".json", ".joblib"):
        (MODELS_DIR / league / (record.name + ending)).unlink(missing_ok=True)


def load_model(league: str, record: Record):
    return joblib.load(MODELS_DIR / league / f"{record.name}.joblib")


def _records(league: str) -> list[Record]:
    """Every saved model this version can load, newest first."""
    found = []
    for path in (MODELS_DIR / league).glob("*.json"):
        try:
            record = Record(**json.loads(path.read_text()))
        except (OSError, ValueError, TypeError) as error:
            log.warning("Ignoring the unreadable model record %s (%s).", path.name, error)
            continue
        if record.made_with == made_with(league) and path.with_suffix(".joblib").exists():
            found.append(record)
    return sorted(found, key=lambda record: record.trained_at, reverse=True)


def games_from(schedule: pd.DataFrame, season: int, week: int) -> frozenset[str]:
    """Ids of the games in or after a week, as the schedule has them today."""
    at = list(zip(schedule["season"], schedule["week"]))
    return frozenset(
        str(game) for game, when in zip(schedule["game_id"], at) if when >= (int(season), int(week))
    )


def may_predict(record: Record, season: int, week: int, ahead: frozenset[str]) -> bool:
    """Whether the model knows no result from this week or later.

    The week it was trained for isn't enough: a game can be moved to a later week after
    the model has learned its score. ``ahead`` comes from games_from.
    """
    return (record.season, record.week) <= (int(season), int(week)) and ahead.isdisjoint(record.results)


def find_model(league: str, season: int, week: int, settings, ahead: frozenset[str]) -> Record | None:
    """The best saved model that hasn't seen this week's results or later ones.

    The one trained for the latest week wins; among those, one with the current settings,
    then the newest.
    """
    usable = [r for r in _records(league) if may_predict(r, season, week, ahead)]
    return max(
        usable, key=lambda r: ((r.season, r.week), r.settings == asdict(settings), r.trained_at), default=None
    )


def out_of_date(league: str, record: Record, settings, results: dict[str, str]) -> list[str]:
    """What has changed since this model was trained, in plain sentences. Empty when nothing has."""
    # Seasons before the ones it learned from aren't news; they are a changed setting.
    first = min((value.split()[0] for value in record.results.values()), default="")
    current = {game: value for game, value in results.items() if value.split()[0] >= first}
    # Likewise for seasons that this report didn't load.
    loaded = min((value.split()[0] for value in results.values()), default="")
    withdrawn = sum(game not in results and value.split()[0] >= loaded for game, value in record.results.items())
    new = sum(game not in record.results for game in current)
    corrected = sum(record.results.get(game, value) != value for game, value in current.items())
    said = []
    if new:
        said.append(f"New results since you trained: {new} game{'s' if new > 1 else ''}.")
    if corrected:
        said.append(f"Corrected scores since you trained: {corrected} game{'s' if corrected > 1 else ''}.")
    if withdrawn:
        said.append(
            f"Results withdrawn since you trained: {withdrawn} game{'s' if withdrawn > 1 else ''} the model learned from."
        )
    if record.settings != asdict(settings):
        said.append(
            f"Settings changed since you trained: this report still uses {record.settings_of(league).describe()}."
        )
    return said
