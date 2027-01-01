"""The phone's rankings of every top-division team and of each conference: what the model's worker answers."""

import json
from pathlib import Path
import shutil
import subprocess
import unittest

ROOT = Path(__file__).resolve().parent.parent


@unittest.skipUnless(shutil.which("node") and (ROOT / "android" / "pack" / "index.json").exists(), "needs Node.js and the files made for the app")
class GroupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        done = subprocess.run(["node", str(ROOT / "tests" / "groups_runner.mjs")], capture_output=True, text=True, timeout=120)
        assert done.returncode == 0, done.stderr
        cls.found = json.loads(done.stdout)

    def test_every_conference_with_enough_teams_is_listed(self):
        self.assertEqual(self.found["groups"], [
            ["all", 138], ["ACC", 17], ["American Athletic", 14], ["Big 12", 16], ["Big Ten", 18], ["Conference USA", 10],
            ["Mid-American", 13], ["Mountain West", 10], ["Pac-12", 8], ["SEC", 16], ["Sun Belt", 14],
        ])

    def test_all_teams(self):
        found = self.found["all"]
        self.assertEqual((found["rows"], found["opponents"], self.found["names"]), (138, 137, 138))
        # Everyone has a record. There are no polls here, and a note says so.
        [[name, places, _, agreement]] = found["yardsticks"]
        self.assertEqual((name, places, found["columns"]), ("Overall record", 138, ["All games"]))
        self.assertTrue(-1 <= agreement <= 1)
        self.assertEqual(len(found["notes"]), 2)

    def test_a_conference(self):
        found = self.found["ten"]
        self.assertEqual((found["rows"], found["opponents"]), (18, 17))
        self.assertEqual([found["yardsticks"][0][:2], found["columns"]], [["Big Ten standing", 18], ["Big Ten record", "All games"]])
        self.assertTrue(self.found["same"])

    def test_a_poll_counts_until_the_group_itself_begins_to_play(self):
        self.assertEqual(self.found["kickoffs"], ["2026-11-04T00:00:00.000Z", "2026-11-04T00:00:00.000Z", "2026-11-07T17:00:00.000Z"])
        self.assertTrue(self.found["bye"])

    def test_everyone_is_compared_with_the_polls_own_places(self):
        self.assertEqual(self.found["places"], [[[1, "1"], [3, "3"], [4, "4"]], [[1, "1 (no. 1)"], [2, "2 (no. 3)"], [3, "3 (no. 4)"]]])

    def test_how_well_each_group_is_predicted(self):
        errors = {name: (games, error) for name, games, error in self.found["errors"]}
        self.assertEqual(list(errors), [name for name, _ in self.found["groups"]])
        for games, error in errors.values():
            self.assertTrue(0 < games <= errors["all"][0])
            self.assertTrue(5 < error < 15)

    def test_it_only_ranks_what_it_can_and_never_trains(self):
        self.assertIn("no trained model", self.found["untrained"])
        self.assertIn("doesn't list these teams", self.found["unknown"][0])
        self.assertIsNotNone(self.found["unknown"][1])
        self.assertEqual(self.found["trained"], [0, True])

    def test_a_ranking_is_kept_until_a_result_changes(self):
        first, again = self.found["times"]
        self.assertLess(again, first / 2)
        self.assertTrue(self.found["corrected"])

    def test_an_earlier_versions_schedule_gets_its_conferences_once_online(self):
        self.assertEqual(self.found["old"], [[["all", 138], ["SEC", 16]], 138])
        self.assertEqual(self.found["replaced"], [True, 11])


if __name__ == "__main__":
    unittest.main()
