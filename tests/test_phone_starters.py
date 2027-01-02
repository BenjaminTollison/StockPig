"""Choosing another quarterback on the phone: what the model's worker answers, and that nothing is trained."""

import json
from pathlib import Path
import shutil
import subprocess
import unittest

ROOT = Path(__file__).resolve().parent.parent


@unittest.skipUnless(shutil.which("node") and (ROOT / "android" / "pack" / "index.json").exists(), "needs Node.js and the files made for the app")
class StarterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        done = subprocess.run(["node", str(ROOT / "tests" / "starters_runner.mjs")], capture_output=True, text=True, timeout=120)
        assert done.returncode == 0, done.stderr
        cls.found = json.loads(done.stdout)

    def test_another_quarterback_changes_that_team_only(self):
        plain, chosen, other = self.found["plain"], self.found["chosen"], self.found["other"]
        side, was = chosen["passers"][0], plain["passers"][0]
        self.assertEqual([side["passer"], side["name"], side["assumed"]], [*other, was["passer"]])
        self.assertNotIn("assumed", was)
        self.assertAlmostEqual(chosen["expected"][0] - plain["expected"][0], side["points"] - was["points"])
        self.assertGreater(abs(side["points"] - was["points"]), 0.05)
        self.assertEqual(chosen["expected"][1], plain["expected"][1])
        self.assertTrue(self.found["rest"])

    def test_choosing_never_trains(self):
        self.assertEqual(self.found["trained"], [0, True])

    def test_a_choice_stays_until_it_is_taken_back(self):
        plain = self.found["plain"]["passers"]
        self.assertEqual(self.found["reopened"], self.found["other"][0])
        self.assertEqual(self.found["both"], [[self.found["other"][0], plain[0]["passer"]], [None, plain[1]["passer"]]])
        self.assertEqual(self.found["back"], [True, {}])

    def test_a_choice_ends_with_the_game(self):
        self.assertIn(self.found["over"], ("past", [self.found["plain"]["passers"][0]["passer"], True]))

    def test_an_earlier_versions_model_predicts_as_before(self):
        flagged, without, expected, before = self.found["old"]
        self.assertTrue(flagged and without)
        self.assertAlmostEqual(expected, before)


if __name__ == "__main__":
    unittest.main()
