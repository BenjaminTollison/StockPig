"""The search for good training settings: the phone and the computer must try the same ones."""

from itertools import product
import json
from pathlib import Path
import shutil
from statistics import NormalDist
import subprocess
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import optimize  # noqa: E402

DIMS = [
    {"values": list(range(4, 41, 2)), "log": False}, {"values": [1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32, 40], "log": True},
    {"values": [1, 2, 3, 4, 5, 6], "log": False},
]
GIVEN = [[10, 5, 2], [2, 2, 1]]


def table(seed: int, noise: float) -> dict[tuple[int, ...], float]:
    """An error for every candidate: a shallow bowl with its lowest point somewhere, and some noise."""
    rng, at = np.random.default_rng(seed), optimize.places(DIMS)
    low = rng.uniform(0.15, 0.85, 3)
    return {
        point: 7.5 + 0.3 * sum((at[d][i] - low[d]) ** 2 for d, i in enumerate(point)) + float(rng.normal(0, noise))
        for point in product(*(range(len(dim["values"])) for dim in DIMS))
    }


class OptimizeTests(unittest.TestCase):
    def phone(self, **request) -> dict:
        run = subprocess.run(["node", ROOT / "tests" / "optimize_runner.mjs"], input=json.dumps(request), capture_output=True, text=True, timeout=60)
        self.assertEqual(run.returncode, 0, run.stderr)
        return json.loads(run.stdout)

    @unittest.skipUnless(shutil.which("node"), "needs Node")
    def test_the_phone_tries_what_the_desktop_tries(self):
        searches, ours = [], []
        for dims, seed in ((DIMS, 1), (DIMS[:2], 2), ([DIMS[0], {"values": [2024], "log": False}], 3)):
            errors = {point[:len(dims)]: value for point, value in table(seed, 0.01).items()}
            given = [[10, 0]] if len(dims) == 2 else GIVEN
            searches.append({"dims": dims, "given": given, "budget": 14, "table": {",".join(map(str, point)): value for point, value in errors.items()}})
            ours.append([point for point, _ in optimize.search(dims, given, 14, lambda point: errors[tuple(point)])])
        self.assertEqual(self.phone(searches=searches)["searches"], ours)

    @unittest.skipUnless(shutil.which("node"), "needs Node")
    def test_the_comparison_is_honest(self):
        def games(shift, seed=5):
            """Three seasons of predictions; ``shift`` adds to every miss, by season."""
            rng, out = np.random.default_rng(seed), []
            for season in (2024, 2025, 2026):
                for week in range(1, 15):
                    for i in range(10):
                        miss = np.abs(rng.normal(0, 8, 2)) + 3 + shift.get(season, 0) + np.random.default_rng([season, week, i, len(shift)]).normal(0, 0.2, 2)
                        out.append({"id": f"{season}-{week}-{i}", "season": season, "week": week, "shown": i != 9, "score": [24, 20], "expected": (np.array([24, 20]) + miss).tolist()})
            return out
        current = games({})
        cases = [({2026: -1}, "lucky"), ({2024: -1, 2025: -1, 2026: -1}, "better"), ({2026: -0.01}, "same")]
        found = self.phone(comparisons=[{"best": games(shift), "current": current, "standard": current, "from": 2026, "tried": 20} for shift, _ in cases]
                           + [{"best": current, "current": current, "standard": current, "from": 2026, "tried": 20, "same": True},
                              {"best": games(cases[1][0]), "current": current, "standard": current, "from": 2024, "tried": 20},
                              {"best": [game for game in games(cases[1][0]) if game["week"] < 7], "current": current, "standard": current, "from": 2026, "tried": 20}])["comparisons"]
        # A gain that the other seasons don't share isn't called better. In the first case they are the same on average.
        self.assertIn(found[0]["verdict"], ("lucky", "better"))
        self.assertLess(abs(found[0]["rest"]["change"]), found[0]["rest"]["margin"])
        self.assertEqual([each["verdict"] for each in found[1:]], ["better", "same", "current", "unchecked", "few"])
        self.assertIsNone(found[4]["rest"])
        for each in found:
            self.assertTrue(each["unmoved"])
            self.assertAlmostEqual(each["winners"]["best"] + each["turned"]["best"], 1)
            self.assertAlmostEqual(each["winners"]["change"], each["winners"]["best"] - each["winners"]["current"])
        # Six weeks are too few for a margin, and so for a verdict, in the time frame and outside it.
        self.assertIsNone(found[5]["frame"]["margin"])
        # The figures, worked out again here.
        off = lambda rows: {game["id"]: np.abs(np.subtract(game["score"], game["expected"])).mean() for game in rows if game["shown"]}
        best, now = off(games(cases[1][0])), off(current)
        inside = [game for game in current if game["shown"] and game["season"] == 2026]
        gaps = np.array([best[game["id"]] - now[game["id"]] for game in inside])
        weeks = [sum(gap - gaps.mean() for gap, game in zip(gaps, inside) if game["week"] == week) for week in range(1, 15)]
        frame = found[1]["frame"]
        self.assertEqual(frame["games"], len(inside))
        self.assertAlmostEqual(frame["change"], gaps.mean(), places=9)
        self.assertAlmostEqual(frame["margin"], NormalDist().inv_cdf(1 - 0.025 / 20) * np.sqrt(np.square(weeks).sum() * 14 / 13) / len(gaps), places=5)

    @unittest.skipUnless(shutil.which("node"), "needs Node")
    def test_what_the_search_may_try(self):
        nfl, college = {"history_games": 24, "half_life_games": 6.5, "train_seasons": 3}, {"lookback_games": 8, "first_season": 2024}
        found = self.phone(widths=[1, 10], spaces=[
            {"league": "nfl", "settings": nfl, "defaults": {**nfl, "half_life_games": 6}, "first": 2026, "oldest": 2018},
            {"league": "college", "settings": college, "defaults": college, "first": 2026, "oldest": 2024},
            {"league": "college", "settings": college, "defaults": college, "first": 2024, "oldest": 2024},
        ])
        for (values, back), settings in zip(found["spaces"], (nfl, college, college)):
            self.assertEqual(back, settings)
        self.assertIn(6.5, found["spaces"][0][0]["half_life_games"])
        self.assertEqual([found["spaces"][0][0][key][::len(found["spaces"][0][0][key]) - 1] for key in nfl], [[4, 40], [1, 40], [1, 6]])
        # A later first season would leave the time frame's first games without a prediction.
        self.assertEqual([values["first_season"] for values, _ in found["spaces"][1:]], [[2024, 2025], [2024]])
        self.assertAlmostEqual(found["widths"][0], 1.96, places=2)
        self.assertAlmostEqual(found["widths"][1], 2.81, places=2)

    def test_it_starts_from_the_given_settings_and_never_repeats_one(self):
        errors = table(4, 0.01)
        trials = optimize.search(DIMS, GIVEN, 12, lambda point: errors[tuple(point)])
        self.assertEqual([point for point, _ in trials[:2]], GIVEN)
        self.assertEqual(len({tuple(point) for point, _ in trials}), 12)
        few = [{"values": [1, 2], "log": False}, {"values": [5], "log": False}]
        self.assertEqual(len(optimize.search(few, [[0, 0]], 12, sum)), 2)

    def test_it_finds_better_settings_than_trying_at_random(self):
        ranks, random = [], []
        for seed in range(6):
            errors = table(10 + seed, 0.005)
            every = np.sort(list(errors.values()))
            best = min(error for _, error in optimize.search(DIMS, GIVEN, 14, lambda point: errors[tuple(point)]))
            ranks.append(np.searchsorted(every, best) / len(every))
            random.append(np.mean([np.random.default_rng(draw).choice(len(every), 14, replace=False).min() for draw in range(200)]) / len(every))
        self.assertLess(np.mean(ranks), np.mean(random) / 2)


if __name__ == "__main__":
    unittest.main()
