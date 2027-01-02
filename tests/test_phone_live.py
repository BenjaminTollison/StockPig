"""Scores of games under way on the phone: matched exactly, only shown, and asked for sparingly."""

import json
from pathlib import Path
import shutil
import subprocess
import unittest

ROOT = Path(__file__).resolve().parent.parent
GAME, LATER, NIGHT = "401874320", "401874342", "2026_17_BAL_CIN"


@unittest.skipUnless(shutil.which("node") and (ROOT / "android" / "pack" / "nfl-games.json").exists(), "needs Node and the files shipped with the app")
class PhoneLiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        done = subprocess.run(["node", ROOT / "tests" / "live_runner.mjs"], capture_output=True, text=True, timeout=120)
        assert done.returncode == 0, done.stderr
        cls.found = json.loads(done.stdout)

    def test_espn_is_asked_once_and_only_when_a_game_is_due(self):
        self.assertEqual(self.found["early"], [{"games": {}, "failed": False, "asked": False}, []])
        self.assertEqual(self.found["asked"], ["/remote/live-college-20270101/json"])
        # A night game belongs to the American day before, and a final score isn't asked about again.
        self.assertEqual(self.found["nfl_asked"], ["/remote/live-nfl-20261231/json"])
        self.assertEqual(self.found["pressed"], "/remote/live-college-20270101/json?pressed=1")

    def test_a_game_under_way(self):
        game = self.found["during"]["games"][GAME]
        # Notre Dame is home in our schedule and led 31 to 21.
        self.assertEqual((game["score"], game["text"], game["live"], game["over"]), ([31, 21], "4th quarter, 6:59 left", True, False))
        self.assertEqual(self.found["during"]["games"][LATER]["text"], "not started yet")
        self.assertEqual(self.found["again"], "4th quarter, 6:59 left")

    def test_live_scores_change_nothing_else(self):
        self.assertEqual(self.found["apart"], [True, True, ["live-college"]])
        self.assertTrue(self.found["still"])

    def test_a_feed_that_fails_or_changes_hides_the_scores(self):
        for games, failed in self.found["broken"]:
            # The page shows none of them once `failed` is set, except final scores.
            self.assertTrue(failed or games == 0)

    def test_espns_final_score_stands_in_until_ours_is_there(self):
        game = self.found["nfl"]["games"][NIGHT]
        self.assertEqual((game["score"], game["text"], game["over"]), ([37, 30], "final, after overtime", True))
        self.assertEqual(self.found["nfl_known"]["games"], {})

    def test_games_are_matched_by_number_and_teams(self):
        self.assertEqual(self.found["guess"], [None] * 5)
        self.assertEqual(self.found["turned"], [31, 21])
        self.assertEqual(self.found["good"], [1, 0, 0, 0, 0])

    def test_every_status_in_words(self):
        words = [found and found[0] for found in self.found["words"]]
        self.assertEqual(words, [
            "not started yet", "1st quarter, 15:00 left", "end of the 1st quarter", "halftime", "end of the 4th quarter", "overtime, 3:10 left", "overtime 2",
            "delayed, 2nd quarter", "delayed", "suspended, 3rd quarter", "postponed", "canceled", "final", "final, after overtime", None, "3rd quarter, 2:00 left"])
        scores = [found and found[1] for found in self.found["words"]]
        # No score before kickoff, or for a game that isn't played.
        self.assertEqual([i for i, score in enumerate(scores) if score is None], [0, 8, 10, 11, 14])
        self.assertEqual([i for i, found in enumerate(self.found["words"]) if found and found[3]], [12, 13])

    def test_the_button_asks_at_once_and_says_what_it_brought(self):
        # Only the season under way, and never the polls.
        self.assertEqual(self.found["waited"], [0, 0, False, ["/remote/college-games-2026/check?pressed=1", "/remote/college-plays-2026/check?pressed=1"]])
        self.assertEqual(self.found["brought"], [1, 1, True, None])
        self.assertEqual(self.found["held"], [0, 60_000, False, "the server is busy (429)"])
        self.assertFalse(self.found["by_itself"])

    def test_an_earlier_versions_schedule_is_replaced_once(self):
        self.assertEqual(self.found["upgrade"], [0, 1, 2, True])

    def test_an_earlier_versions_conferences_are_filled_in_offline(self):
        # All eleven groups, as with a new copy, and nothing is written over the phone's own files. A team with another number
        # counts as a team, but isn't put in the SEC for having a member's name.
        self.assertEqual(self.found["filled"], [11, 16, 1, True, True])


if __name__ == "__main__":
    unittest.main()
