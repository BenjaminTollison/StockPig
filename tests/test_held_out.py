"""College win chances come from weeks predicted by forests that had only seen earlier weeks."""

from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import predictor_core_gpu as predictor  # noqa: E402


class CollegeTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        rows = []
        for game in range(150):
            for is_home in (0.0, 1.0):
                rows.append({
                    **{name: rng.normal() for name in predictor.FEATURE_COLUMNS}, "is_home": is_home, "home_side": bool(is_home), "tested": True, "shown": True,
                    "game_id": game, "season": 2025 + game // 100, "week": 1 + game % 100 // 10,
                    "team_id": 1, "opponent_id": 2, "team_name": "A", "opponent_name": "B",
                    "actual_points": float(rng.integers(60)),
                })
        self.rows = pd.DataFrame(rows)
        patch = mock.patch.object(predictor, "TREES", 3)
        patch.start()
        self.addCleanup(patch.stop)

    def test_every_tested_week_is_predicted_from_earlier_weeks_only(self):
        known = {}
        first = predictor.train_and_validate_model(self.rows, known)
        tested = first.validation_results
        # Ten games a week: the first weeks have too little before them.
        self.assertEqual(tested["game_id"].min(), predictor.EARLIER_GAMES)
        self.assertEqual(len(first.paired_residuals), 150 - predictor.EARLIER_GAMES)
        # Corrected scores in one week can't change that week's predictions or any earlier one's.
        changed = self.rows.copy()
        week = (changed["season"] == 2026) & (changed["week"] == 2)
        changed.loc[week, "actual_points"] += 30
        progress = mock.Mock()
        second = predictor.train_and_validate_model(changed, known, progress).validation_results
        same = tested["predicted_points"] == second["predicted_points"]
        before = tested["season"] * 100 + tested["week"] <= 202602
        self.assertTrue(same[before].all())
        self.assertFalse(same[~before].all())
        # Only the three weeks after it were done again.
        self.assertEqual(progress.call_args.args, (3, 3))
        np.testing.assert_allclose(second["residual"], second["actual_points"] - second["predicted_points"])

    def test_too_little_history_is_refused(self):
        with self.assertRaisesRegex(ValueError, "earlier first season"):
            predictor.train_and_validate_model(self.rows[self.rows["game_id"] < predictor.EARLIER_GAMES])


if __name__ == "__main__":
    unittest.main()
