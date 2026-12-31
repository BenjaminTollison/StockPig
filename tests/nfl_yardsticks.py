"""The NFL forest beside ridge regression, the betting line and the league average.

Ridge was the model before the forest. It stays here as a yardstick only. Run from the
repository, on the data already on disk: python tests/nfl_yardsticks.py [season] [week]
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import nfl_data  # noqa: E402
import nfl_model  # noqa: E402

RIDGE_PENALTY = 300.0


@dataclass
class Ridge:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    average: float

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray) -> Ridge:
        mean, scale = x.mean(axis=0), x.std(axis=0)
        scale = np.where(scale > 0, scale, 1.0)
        z = (x - mean) / scale
        average = float(y.mean())
        weights = np.linalg.solve(z.T @ z + RIDGE_PENALTY * np.eye(x.shape[1]), z.T @ (y - average))
        return cls(mean, scale, weights, average)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.maximum(self.average + ((x - self.mean) / self.scale) @ self.weights, 0.0)


def ridge_tested(prepared: nfl_model.Prepared, tested: pd.DataFrame) -> pd.DataFrame:
    """The same held-out games, predicted week by week by ridge."""
    with mock.patch.object(nfl_model, "grow_forest", Ridge.fit):
        predicted, _ = nfl_model.walk_forward(
            prepared.rows, prepared.x, prepared.season, prepared.settings.train_seasons
        )
    found = nfl_model._wide(prepared.rows, expected=predicted).set_index("game_id").loc[tested["game_id"]]
    return tested.assign(
        expected_home=found["expected_home"].to_numpy(), expected_away=found["expected_away"].to_numpy()
    )


def main() -> None:
    season, week = (int(value) for value in (sys.argv[1:] or (2026, 17)))
    prepared = nfl_model.prepare(
        nfl_data.load_games(check=False),
        nfl_data.load_plays(nfl_model.seasons_needed(season), check=False), season, week,
    )
    trained = nfl_model.train(prepared)
    ridge = ridge_tested(prepared, trained.tested)
    table = nfl_model._accuracy(trained.tested).replace("This model", "Forest")
    table.loc[len(table)] = nfl_model._accuracy(ridge).iloc[0].replace("This model", "Ridge")
    print(table.round(4).to_string(index=False), "\n")
    seasons = nfl_model.accuracy_by_season(trained.tested).rename(columns=lambda name: name.replace("This model", "Forest"))
    other = nfl_model.accuracy_by_season(ridge)
    seasons.insert(2, "Ridge", other["This model"])
    seasons["Ridge's higher score won"] = other["This model's higher score won"]
    print(seasons.round(4).to_string(index=False), "\n")
    print(trained.calibration.round(3).to_string(index=False), f"\n80% ranges held {trained.range_held:.1%}")
    print({name: round(value, 1) for name, value in trained.seconds.items()})


if __name__ == "__main__":
    main()
