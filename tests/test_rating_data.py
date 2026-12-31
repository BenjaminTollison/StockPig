"""The lighter fit behind SportsDataverse's ratings gives the library's own answer."""

from pathlib import Path
import sys
import unittest

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import rating_data  # noqa: E402
from sportsdataverse._common.ratings import dropped_level_ridge  # noqa: E402


class FitTests(unittest.TestCase):
    def test_matches_the_library(self):
        rng = np.random.default_rng(3)
        for plays, teams in ((4000, 12), (300, 30), (50, 3)):
            names = np.array([str(100 + 7 * team) for team in range(teams)])
            offence, defence = rng.integers(teams, size=plays), rng.integers(teams, size=plays)
            clean = pl.DataFrame({
                "pos_team_id": names[offence], "def_pos_team_id": names[defence],
                "hfa": rng.choice([-1.0, 0.0, 1.0], plays), "EPA": rng.normal(offence / 20, 1),
            })
            ours, theirs = rating_data._fit_opponent_ridge(clean, 0.02), dropped_level_ridge(clean, 0.02)
            self.assertAlmostEqual(ours[2], theirs[2], places=10)
            for mine, library, column in ((ours[0], theirs[0], "adjmodelOff"), (ours[1], theirs[1], "adjmodelDef")):
                self.assertEqual(mine["team_id"].to_list(), library["team_id"].to_list())
                np.testing.assert_allclose(mine[column], library[column], atol=1e-10)


if __name__ == "__main__":
    unittest.main()
