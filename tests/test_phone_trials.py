"""Backtests and searches in the phone's own worker, with its storage and forests stood in for."""

import json
from pathlib import Path
import shutil
import subprocess
import unittest

ROOT = Path(__file__).resolve().parent.parent


@unittest.skipUnless(shutil.which("node") and (ROOT / "android" / "pack" / "nfl-games.json").exists(), "needs Node and the files shipped with the app")
class PhoneTrialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        run = subprocess.run(["node", ROOT / "tests" / "brain_runner.mjs"], capture_output=True, text=True, timeout=90)
        if run.returncode:
            raise AssertionError(run.stderr)
        cls.results = json.loads(run.stdout)

    def test_removed_trials_still_count(self):
        self.assertEqual((self.results["backtest"]["trials"], self.results["backtest"]["tried"]), (2, 1))
        self.assertEqual(self.results["removed"], [2, 2])

    def test_the_model_and_settings_stay(self):
        self.assertEqual(self.results["untouched"], [True, 0])

    def test_an_unreadable_list_is_not_replaced(self):
        shown, why, same = self.results["unreadable"]
        self.assertTrue(shown and same)
        self.assertIn("couldn't read the earlier trials", why)
        self.assertEqual(self.results["cleared"], 0)

    def test_nothing_is_written_after_stop(self):
        self.assertEqual(self.results["stopped"], ["Stopped.", True])
        # Also when every week is known, so that no forest is left to stop.
        self.assertEqual(self.results["stop_when_known"], ["Stopped.", [1, 2, 3], 0])

    def test_a_repeated_search_never_shows_less(self):
        self.assertEqual(self.results["finished_stays"], [None, ["result"], 0])
        self.assertEqual(self.results["longer_stays"], ["Stopped.", [4, 5], 0])

    def test_winners_are_kept_with_the_trials(self):
        found = self.results["winners"]
        self.assertEqual(len(found["shares"]), 8)
        for share in found["shares"]:
            self.assertTrue(0.3 < share < 0.9)
            # A whole number of games.
            self.assertAlmostEqual(share * found["counted"], round(share * found["counted"]), places=9)
        # The first weeks have too few games tested before them in the quick test, not in the full one.
        self.assertLess(found["counted"], found["frame"]["games"])
        self.assertEqual(found["frame"]["games"], found["games"])
        self.assertTrue(found["old"])
        self.assertEqual(found["again"], [True, True])

    def test_a_stopped_search_counts(self):
        self.assertEqual(self.results["counted"], [4, 4])
        unreadable, why, names = self.results["ledger"]
        self.assertTrue(unreadable)
        self.assertIn("how many settings were tried", why)
        self.assertEqual(names, 4)

    def test_only_corrected_results_set_trials_aside(self):
        self.assertEqual(self.results["future"], [2, 0, 2, False])
        self.assertEqual(self.results["numbered"], [2, 0, 2, False])
        self.assertTrue(self.results["check_week"][3])
        self.assertTrue(self.results["old_season"])
        self.assertEqual(self.results["past"], [0, 2, 2, True])

    def test_quarterbacks_count_where_they_moved_a_tested_game(self):
        self.assertEqual(self.results["passers"], [False, True, True, True])

    def test_college_trials_from_before_still_count(self):
        self.assertEqual(self.results["college"], [0, 1])


if __name__ == "__main__":
    unittest.main()
