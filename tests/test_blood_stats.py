"""The Blood library must give the same numbers as the Python steps it replaces."""

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import blood_stats  # noqa: E402
import nfl_model  # noqa: E402
import score_outcomes  # noqa: E402


@unittest.skipUnless(blood_stats.available(), "needs: python blood/build.py --native")
class BloodStatsTests(unittest.TestCase):
    def test_recent_form(self):
        rng = np.random.default_rng(1)
        for rows, teams, minimum in ((0, 1, 4), (1, 1, 1), (300, 6, 4), (900, 40, 1)):
            team = rng.integers(0, teams, rows)
            known = rng.random(rows) < 0.8
            played = rng.normal(size=(rows, 5))
            played[~known] = np.nan
            weights = 0.5 ** (np.arange(7) / 3)
            np.testing.assert_allclose(
                blood_stats.form(team, known, played, weights, minimum),
                nfl_model._past_average(team, known, played, weights, minimum), atol=1e-12,
            )

    def test_ratings(self):
        rng = np.random.default_rng(2)
        for weeks, teams, target in ((1, 4, 3), (30, 8, 25), (30, 8, 90), (60, 32, 40)):
            order, team, opponent = [], [], []
            for week in np.sort(rng.choice(np.arange(1, 80), weeks, replace=False)):
                pairs = rng.permutation(teams).reshape(-1, 2)
                order += [week] * teams
                team += pairs.ravel().tolist()
                opponent += pairs[:, ::-1].ravel().tolist()
            order, team, opponent = map(np.array, (order, team, opponent))
            points = rng.integers(0, 45, len(order)).astype(float)
            points[(order >= target) | (rng.random(len(order)) < 0.05)] = np.nan
            values = (order, rng.integers(0, 2, len(order)).astype(float), team, opponent, points, teams, target, 4.0, 10.0)
            for found, expected in zip(blood_stats.ratings(*values), nfl_model._weekly_ratings(*values)):
                np.testing.assert_allclose(found, expected, atol=1e-9)

    def test_win_chances_and_ranges(self):
        rng = np.random.default_rng(3)
        errors = np.round(rng.normal(0, 10, (400, 2)) * 2) / 2
        past = np.r_[1, 9, 10, 11, rng.integers(20, 401, 60)]
        expected = np.round(rng.uniform(0, 45, (len(past), 2)) * 2) / 2
        values = (expected[:, 0], expected[:, 1], errors[:, 0], errors[:, 1], past)
        np.testing.assert_allclose(
            blood_stats.chances(*values), score_outcomes.chances_and_ranges(*values), atol=1e-14
        )

    def test_a_stopped_call_is_an_error_not_a_wrong_answer(self):
        with self.assertRaises(RuntimeError):
            blood_stats.chances([20.0], [20.0], [1.0], [1.0], [5])
        self.assertEqual(blood_stats.chances([20.0], [10.0], [1.0], [1.0], [1])[0, 0], 1.0)


class ChancesTests(unittest.TestCase):
    def test_batches_match_one_game_at_a_time(self):
        rng = np.random.default_rng(4)
        errors = rng.normal(0, 10, (50, 2))
        found = score_outcomes.chances_and_ranges([21.0, 14.0], [17.0, 30.0], errors[:, 0], errors[:, 1], [30, 50])
        for row, home, away, count in zip(found, (21.0, 14.0), (17.0, 30.0), (30, 50)):
            scores = [np.clip(np.rint(e + errors[:count, i]), 0, None) for i, e in enumerate((home, away))]
            win, loss, tie = score_outcomes.game_probabilities(*scores)
            np.testing.assert_allclose(row, [
                win + tie / 2, loss + tie / 2,
                *(score_outcomes.score_percentile(s, q) for s in scores for q in (10, 90)),
            ])


if __name__ == "__main__":
    unittest.main()
