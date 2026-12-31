"""The phone app's page: damaged files are refused whole, and a game can't be picked after kickoff."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import phone_data  # noqa: E402


def league(name: str) -> dict:
    """A small league with four teams playing Weeks 17 and 18."""
    rng = np.random.default_rng(1)
    teams = [f"{name[0].upper()}{n}" for n in range(4)]
    nfl = name == "nfl"
    accuracy = [
        {"Prediction": label, "MAE": 7.0 + i, "RMSE": 9.0 + i, "R²": 0.1, "Games": 30}
        for i, label in enumerate(("This model", "League average"))
    ]
    made = {
        "season": 2026, "week": 17, "replay": False, "week_names": {"17": "Week 17", "18": "Week 18"}, "last_plan_week": 18,
        "rules": {"first_week": 1, "last_week": 18, "once_only": True, "double_weeks": []},
        "teams": [{"id": team, "name": f"Team {team}", "short": team} for team in teams],
        "games": [
            {
                "week": week, "game_id": f"{week}-{i}", "home": teams[home], "away": teams[away], "neutral": False, "regular": True,
                "kickoff": f"2027-01-{week - 14:02}T18:00Z", "expected": [24.0 + home, 20.0 + away], "line": [3.0, 44.5], "final": None,
            }
            for week, pairs in ((17, ((0, 1), (2, 3))), (18, ((1, 2), (3, 0)))) for i, (home, away) in enumerate(pairs)
        ],
        "errors": rng.normal(0, 9, (30, 2)).round(2).tolist(),
        "accuracy": accuracy, "input_names": ["Offence: per rush"], "inputs": {team: [0.1] for team in teams},
        "importance": [["Offence: per rush", 0.5]],
        "training": {"line": "Trained", "trained_at": "x", "through": "2026 Week 16", "stats_through": "2026 Week 16", "changes": [], "settings": {}},
        "seconds": {"Fit": 0.1}, "python_plan_ms": 1.0,
        "model": {"scores": 60, "from": "2025 Week 1", "to": "2026 Week 16", "average_points": 22.0},
    }
    if nfl:
        made["model"] |= {"trees": 500, "min_leaf": 70, "split_inputs": 3, "history_games": 24, "half_life_games": 6.0}
        made["range_held"] = 0.8
        made["by_season"] = [{"Season": "2026", "This model": 7.0, "Betting line": 6.9, "League average": 8.0, "Games": 30}]
        made["calibration"] = [{"Average chance": 0.4, "Actually won": 0.5, "Games": 30}]
    else:
        made["model"]["lookback_games"] = 8
        made["rankings"] = [{"Overall Rank": 1, "Team": "Team", "Overall Score": 80.0, "Offense Score": 70.0, "Defense Score": 90.0}]
    return made


@unittest.skipUnless(shutil.which("node"), "needs Node.js")
class PhonePageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        file = {"version": phone_data.VERSION, "created": "2026-12-31T12:00:00Z", "nfl": league("nfl"), "college": league("college")}
        done = subprocess.run(
            ["node", str(ROOT / "tests" / "page_runner.mjs")], input=json.dumps(file), capture_output=True, text=True, timeout=60,
        )
        assert done.returncode == 0, done.stderr
        cls.results = json.loads(done.stdout)

    def test_each_league_has_its_own_page(self):
        self.assertIn("NFL Predictions for Week 17, 2026", self.results["first"]["nfl"])
        self.assertIn("SEC Football Predictions for Week 17, 2026", self.results["first"]["college"])

    def test_damage_in_either_league_stops_the_whole_file(self):
        self.assertEqual(self.results["accepted_damage"], [])
        self.assertTrue(self.results["unchanged"])

    def test_a_missing_league_keeps_its_old_data(self):
        self.assertEqual(self.results["half"], [2026, 2031, True, True])

    def test_a_damaged_saved_file_falls_back(self):
        self.assertTrue(self.results["fallback"])
        self.assertIn("There is no data yet", self.results["empty"])

    def test_a_game_cannot_be_picked_after_kickoff(self):
        # Two seconds before, one second before, just after; then a timer waits for the next kickoff.
        self.assertEqual(self.results["kickoff"], ["Week 17", "Week 17", "Week 18", 1])
        self.assertEqual(self.results["replay_timers"], 0)

    def test_the_app_and_its_packed_data_share_one_version(self):
        script = (ROOT / "android/app/src/main/assets/app.js").read_text()
        self.assertIn(f"const VERSION = {phone_data.VERSION};", script)
        packed = ROOT / "android/starter/week.json"
        if packed.exists():
            self.assertEqual(json.loads(packed.read_text())["version"], phone_data.VERSION, "Make the starter file again")

    def test_nothing_is_called_certain(self):
        text = self.results["sure"]
        self.assertIn("probability over 99.9%", text)
        self.assertNotRegex(text, r"\b100(\.0)?%[^\d]*(Alive|Wins)|probability 100|\b100\.0%")


if __name__ == "__main__":
    unittest.main()
