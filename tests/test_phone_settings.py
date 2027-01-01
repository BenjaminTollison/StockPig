"""Every extreme of the training settings, trained on the phone's own code and drawn on every page."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import unittest

ROOT = Path(__file__).resolve().parent.parent
RUNS = [(league, moment) for moment in ("regular", "postseason", "later") for league in ("nfl", "college")] + [("college", "optimize")]


def run(case: tuple) -> list[dict]:
    done = subprocess.run(
        ["node", "--max-old-space-size=700", ROOT / "tests" / "settings_runner.mjs", *case], capture_output=True, text=True, timeout=150,
    )
    if done.returncode:
        raise AssertionError(f"{case}: {done.stderr[-2000:]}")
    return json.loads(done.stdout)


@unittest.skipUnless(shutil.which("node") and (ROOT / "android" / "pack" / "nfl-games.json").exists(), "needs Node and the files shipped with the app")
class PhoneSettingsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The college runs need up to 1 GB each, so one at a time, beside the small NFL ones.
        with ThreadPoolExecutor(2) as pool:
            leagues = [[case for case in RUNS if case[0] == league] for league in ("college", "nfl")]
            found = pool.map(lambda cases: [(case, run(case)) for case in cases], leagues)
            cls.results = dict(pair for pairs in found for pair in pairs)

    def test_every_page_is_drawn(self):
        for case, found in self.results.items():
            for each in found:
                with self.subTest(case=case, settings=each["settings"]):
                    self.assertEqual(each["problems"], [])
                    self.assertGreater(each["weeks"], 30)
                    self.assertRegex(each["first"], "We (predict|test)")

    def test_the_settings_reach_their_extremes(self):
        self.assertEqual([len(self.results[league, moment]) for league, moment in RUNS], [8, 4, 8, 4, 1, 2, 1])
        for case, found in self.results.items():
            for each in found:
                self.assertEqual(each["used"], each["settings"], case)
        # The first report from a phone stopped at 5,000 errors.
        self.assertGreater(self.results["college", "postseason"][0]["errors"], 7000)
        self.assertGreater(self.results["college", "later"][1]["errors"], 8000)
        # Regular season and postseason.
        self.assertIn("SEC Football Score Predictor, Week", self.results["college", "regular"][0]["first"])
        self.assertIn("Bowls and Playoffs", self.results["college", "postseason"][0]["first"])
        self.assertIn("Playoffs, 2025", self.results["nfl", "postseason"][0]["first"])
        self.assertEqual([each["season"] for league in ("nfl", "college") for each in self.results[league, "later"]], [2028] * 3)

    def test_a_search_of_earlier_seasons_can_be_used(self):
        found, = self.results["college", "optimize"]
        self.assertTrue(found["said"])
        self.assertLess(found["settings"]["first_season"], 2021)
        self.assertGreater(found["errors"], 5000)
        self.assertEqual(found["settings"], found["best"])


if __name__ == "__main__":
    unittest.main()
