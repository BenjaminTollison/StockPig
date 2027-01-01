"""Comparing training settings: the phone's figures against the desktop's, and what luck may not do."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import backtest  # noqa: E402


def trials(shifts, seed=4, seasons=(2024, 2025, 2026), weeks=14, games=16) -> list[list[dict]]:
    """Trials that predict the same games. ``shifts``: each one's extra error, by season if a dictionary."""
    rng, made = np.random.default_rng(seed), [[] for _ in shifts]
    for season in seasons:
        for week in range(1, weeks + 1):
            for i in range(games):
                truth = rng.uniform(14, 34, 2)
                score = np.clip(np.rint(truth + rng.normal(0, 10, 2)), 0, None).tolist()
                facts = {
                    "id": f"{season}-{week}-{i}", "season": season, "week": week, "score": score, "average": [24.0, 24.0],
                    "line": None if i == 0 else truth.tolist(), "shown": i % 4 != 3, "even": i == 1,
                }
                for trial, shift in zip(made, shifts):
                    size = shift.get(season, 0) if isinstance(shift, dict) else shift
                    trial.append({**facts, "expected": np.clip(truth + rng.normal(0, 1 + size, 2), 0, None).tolist()})
    return made


class BacktestTests(unittest.TestCase):
    def same_on_the_phone(self, tried, base=0, count=0) -> dict:
        request = json.dumps({"trials": tried, "base": base, "tried": count})
        run = subprocess.run(["node", ROOT / "tests" / "backtest_runner.mjs"], input=request, capture_output=True, text=True, timeout=60)
        self.assertEqual(run.returncode, 0, run.stderr)
        found, ours = json.loads(run.stdout), backtest.compare(tried, base, count)
        self.assertEqual(found["check"], ours["check"])
        for theirs, mine in zip(found["trials"], ours["trials"], strict=True):
            self.assertEqual(theirs["verdict"], mine["verdict"])
            self.assertEqual(set(theirs["figures"]), set(mine["figures"]))
            for name, row in mine["figures"].items():
                for key, value in row.items():
                    if value is None:
                        self.assertIsNone(theirs["figures"][name][key])
                    else:
                        self.assertAlmostEqual(theirs["figures"][name][key], value, places=9)
        for name, value in ours["average"].items():
            self.assertAlmostEqual(found["average"][name], value, places=9)
        return ours

    @unittest.skipUnless(shutil.which("node"), "needs Node")
    def test_the_phone_compares_as_the_desktop_does(self):
        tried = trials([0, 2, 12])
        tried[1] = [game for game in tried[1] if game["week"] > 2 or game["season"] > 2024]
        # A league average can differ between trials: the current settings' one counts. A corrected score can't be compared.
        tried[0] = [{**game, "average": [10, 10]} for game in tried[0]]
        tried[2][-1] = {**tried[2][-1], "score": [99, 0]}
        found = self.same_on_the_phone(tried, base=1, count=7)
        self.assertEqual(found["trials"][0]["figures"]["2026"]["games"], 14 * 12 - 1 + (tried[2][-1]["shown"] is False))
        self.assertEqual(found["average"], backtest.compare([tried[1], tried[1], tried[2]], 1)["average"])

    @unittest.skipUnless(shutil.which("node"), "needs Node")
    def test_too_little_evidence_gives_no_verdict(self):
        def closer(keep):
            """The second trial is a point closer in every game."""
            one = [game for game in trials([0])[0] if keep(game)]
            return [[{**game, "score": [40, 40], "expected": [30 + by, 30 + by]} for game in one] for by in (0, 1)]
        for keep in (
            lambda game: game["season"] == 2024 and game["week"] < 4 or game["season"] == 2025,  # A few weeks, then a season.
            lambda game: game["week"] < 6,  # No season has enough weeks to be the check.
            lambda game: game["season"] == 2026,  # Nothing before the check.
        ):
            found = self.same_on_the_phone(closer(keep))
            self.assertEqual(found["trials"][1]["verdict"], "unknown")
        short = backtest.compare(closer(lambda game: game["week"] < 6), 0)
        self.assertIsNone(short["check"])
        self.assertIsNone(short["trials"][1]["figures"]["2024"]["margin"])
        self.assertEqual(self.same_on_the_phone(closer(lambda game: True))["trials"][1]["verdict"], "better")

    def test_every_setting_tried_widens_the_margin(self):
        tried = trials([3, 3])
        few, many = (backtest.compare(tried, 0, count)["trials"][1]["figures"]["earlier"]["margin"] for count in (1, 20))
        self.assertAlmostEqual(few / backtest.width(1), many / backtest.width(20))
        self.assertAlmostEqual(backtest.width(1), 1.96, places=3)
        self.assertAlmostEqual(backtest.width(10), 2.807, places=3)

    def test_verdicts(self):
        found = backtest.compare(trials([6, 0, 6, 14, {2026: 14}]), 0)
        self.assertEqual([trial["verdict"] for trial in found["trials"]], ["current", "better", "same", "worse", "unconfirmed"])
        self.assertEqual(found["check"], 2026)

    def test_a_season_that_just_began_joins_the_check(self):
        tried = [[game for game in trial if game["season"] < 2026 or game["week"] == 1] for trial in trials([0, 1])]
        found = backtest.compare(tried, 0)
        self.assertEqual(found["check"], 2025)
        figures = found["trials"][0]["figures"]
        self.assertEqual(figures["check"]["games"], figures["2025"]["games"] + figures["2026"]["games"])

    def test_luck_rarely_looks_real(self):
        # Ten equal settings at a time: one set in twenty may show a real difference, rarely more.
        fooled = sum(
            any(trial["verdict"] in ("better", "worse", "unconfirmed") for trial in backtest.compare(trials([3] * 6, seed, weeks=8, games=6), 0)["trials"])
            for seed in range(25)
        )
        self.assertLessEqual(fooled, 5)


if __name__ == "__main__":
    unittest.main()
