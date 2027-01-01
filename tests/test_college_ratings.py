"""The college ratings may use every result before a week, and nothing after it."""

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import predictor_core_gpu as predictor  # noqa: E402


def schedule() -> pd.DataFrame:
    rng, rows = np.random.default_rng(5), []
    for season in (2024, 2025, 2026):
        for week in range(1, 13):
            teams = rng.permutation(np.arange(1, 13))
            for home, away in zip(teams[::2], teams[1::2]):
                rows.append((len(rows) + 1, season, week, home, away, *rng.integers(3, 45, 2).astype(float), bool(rng.random() < 0.2)))
    games = pd.DataFrame(rows, columns=["game_id", "season", "week", "home_id", "away_id", "home_score", "away_score", "neutral_site"])
    # Teams 11 and 12 come up from a lower division in 2026.
    for side in ("home", "away"):
        games[side + "_fbs"] = (games[side + "_id"] <= 10) | (games["season"] == 2026)
    return games


class CollegeRatingTests(unittest.TestCase):
    def test_a_week_ahead_is_rated_as_it_is_when_looking_back(self):
        games = schedule()
        for season, week in ((2025, 7), (2026, 1), (2026, 9)):
            live, later = predictor.Ratings(games, season, week), predictor.Ratings(games, season, week + 1)
            for game in games[(games["season"] == season) & (games["week"] == week) & (games["home_fbs"] | games["away_fbs"])].itertuples():
                ahead = live.matchup(game.home_id, game.away_id, game.neutral_site, game.home_fbs, game.away_fbs)
                np.testing.assert_allclose(ahead, later.before[game.game_id], atol=1e-9)

    def test_the_newest_week_counts(self):
        games = schedule()
        changed = games.copy()
        changed.loc[(games["season"] == 2026) & (games["week"] == 8), "home_score"] += 30
        ours, theirs = (predictor.Ratings(each, 2026, 9).matchup(1, 2) for each in (games, changed))
        self.assertGreater(abs(ours[0] - theirs[0]) + abs(ours[1] - theirs[1]), 0.1)

    def test_later_seasons_change_nothing_before_them(self):
        games = schedule()
        full, short = predictor.Ratings(games, 2026, 12), predictor.Ratings(games[games["season"] < 2026], 2026, 1)
        self.assertTrue(short.before)
        for game, expected in short.before.items():
            np.testing.assert_allclose(full.before[game], expected, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
