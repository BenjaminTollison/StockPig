from itertools import combinations, product
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import pickem  # noqa: E402
from pickem import Rules  # noqa: E402


def season(rng, teams: int, weeks: int, levels=None) -> pd.DataFrame:
    """Random games. A few chance levels make many equally good plans."""
    rows = []
    for week in range(1, weeks + 1):
        order = rng.permutation(teams)
        for game in range(teams // 2):
            chance = float(rng.choice(levels)) if levels else float(rng.uniform(0.05, 0.95))
            if rng.random() < 0.15:
                continue  # a bye for both
            pair = order[2 * game:2 * game + 2]
            for team, other, p in ((pair[0], pair[1], chance), (pair[1], pair[0], 1 - chance)):
                rows.append({
                    "week": week, "team_id": int(team), "team": f"T{team}", "opponent": f"T{other}",
                    "location": "Home", "game_id": f"{week}-{game}", "win_probability": p,
                })
    return pd.DataFrame(rows, columns=[
        "week", "team_id", "team", "opponent", "location", "game_id", "win_probability"
    ])


def every_plan(data: pd.DataFrame, rules: Rules, start: int, end: int, used: set):
    """The first best plan found by trying every legal one, in the documented order."""
    options = []
    for week in range(start, end + 1):
        rows = data[data.week == week].sort_values(["win_probability", "team"], ascending=[False, True])
        options.append([
            choice for choice in combinations(rows.itertuples(), rules.picks(week))
            if len({row.game_id for row in choice}) == len(choice)
        ])
    best, best_plan = -math.inf, None
    for plan in product(*options):
        ids = [row.team_id for choice in plan for row in choice]
        if rules.once_only and (len(set(ids)) < len(ids) or set(ids) & used):
            continue
        total = sum(math.log(max(row.win_probability, 1e-9)) for choice in plan for row in choice)
        if total > best + 1e-9:
            best = total
            best_plan = [
                (start + n, tuple(sorted(row.team_id for row in choice))) for n, choice in enumerate(plan)
            ]
    return best, best_plan


class PlanTests(unittest.TestCase):
    def check(self, data, rules, start, end, used=frozenset()):
        best, plan = every_plan(data, rules, start, end, set(used))
        if plan is None:
            with self.assertRaises(ValueError):
                pickem.optimize_plan(data, rules, start, end, set(used))
            return False
        survival, found = pickem.optimize_plan(data, rules, start, end, set(used))
        self.assertAlmostEqual(survival, math.exp(best), places=9)
        self.assertEqual(found, plan)
        return True

    def test_matches_trying_every_plan(self):
        rng = np.random.default_rng(3)
        solved = 0
        for number in range(60):
            data = season(rng, 6, 4, None if number % 2 else [0.5, 0.7, 1.0])
            rules = Rules(1, 4, ((), (2,), (1, 3))[number % 3], once_only=number % 5 != 0)
            solved += self.check(data, rules, 1, 4 if number % 3 < 2 else 3, {0} if number % 4 == 0 else set())
        self.assertGreater(solved, 30)

    def test_never_both_sides_of_one_game(self):
        # Only A and B are any good, and they play each other.
        data = pd.DataFrame([
            (1, t, t, o, "Home", g, p) for t, o, g, p in (
                ("A", "B", 1, 0.5), ("B", "A", 1, 0.5), ("C", "D", 2, 0.9), ("D", "C", 2, 0.1),
            )
        ], columns=["week", "team_id", "team", "opponent", "location", "game_id", "win_probability"])
        survival, plan = pickem.optimize_plan(data, Rules(1, 1, (1,)), 1, 1, set())
        self.assertEqual(plan, [(1, ("A", "C"))])
        self.assertAlmostEqual(survival, 0.45)
        with self.assertRaises(ValueError):
            pickem.optimize_plan(data, Rules(1, 1, (1,)), 1, 1, {"C", "D"})

    def test_a_plan_that_needs_a_hopeless_pick_is_reported_as_zero(self):
        data = pd.DataFrame([
            (1, t, t, o, "Home", 1, p) for t, o, p in (("A", "B", 1.0), ("B", "A", 0.0))
        ], columns=["week", "team_id", "team", "opponent", "location", "game_id", "win_probability"])
        self.assertEqual(
            pickem.optimize_plan(data, Rules(1, 1), 1, 1, {"A"}), (0.0, [(1, ("B",))])
        )

    def test_a_team_with_two_games_in_a_week_is_shown_with_the_better_one(self):
        data = pd.DataFrame([
            {"week": 1, "team_id": team, "team": f"T{team}", "opponent": f"T{other}", "location": "Home", "game_id": game, "win_probability": p}
            for team, other, game, p in ((1, 2, "x", 0.6), (2, 1, "x", 0.4), (1, 3, "y", 0.8), (3, 1, "y", 0.2))
        ])
        survival, plan = pickem.optimize_plan(data, Rules(1, 1, (), True), 1, 1, set())
        table = pickem.recommendation_table(plan, data)
        self.assertEqual(survival, 0.8)
        self.assertEqual(table["Opponent(s)"].tolist(), ["T3 (vs)"])
        self.assertEqual(table["Cumulative Survival %"].tolist(), [80.0])

    def test_full_nfl_season_is_solved(self):
        data = season(np.random.default_rng(1), 32, 18)
        survival, plan = pickem.optimize_plan(data, pickem.DEFAULTS["nfl"], 1, 18, set())
        picked = [team for _, teams in plan for team in teams]
        self.assertEqual(len(set(picked)), 18)
        table = pickem.recommendation_table(plan, data)
        self.assertAlmostEqual(table["Cumulative Survival %"].iloc[-1], 100 * survival, places=2)


class RulesTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        patch = mock.patch.object(pickem, "SETTINGS_DIR", Path(folder.name) / "settings")
        patch.start()
        self.addCleanup(patch.stop)

    def test_defaults_are_the_leagues_todays_rules(self):
        rules = pickem.load_rules("college")
        self.assertEqual((rules.weeks, rules.double_weeks), (list(range(1, 14)), (1, 6, 7)))
        self.assertEqual(rules.picks_between(1, 13), 16)
        self.assertEqual(rules.picks_between(1, 6), 8)
        self.assertEqual(pickem.load_rules("nfl"), Rules(1, 18))

    def test_each_league_keeps_its_own_settings(self):
        chosen = Rules(2, 15, (9, 4, 4), once_only=False)
        pickem.save_rules("college", chosen)
        self.assertEqual(pickem.load_rules("college"), chosen)
        self.assertEqual(chosen.double_weeks, (4, 9))
        self.assertEqual(pickem.load_rules("nfl"), pickem.DEFAULTS["nfl"])

    def test_damaged_settings_fall_back_to_the_defaults(self):
        pickem.SETTINGS_DIR.mkdir()
        for text in ("{", "[]", '{"first_week": 9, "last_week": 3, "double_weeks": [], "once_only": true}'):
            (pickem.SETTINGS_DIR / "pickem_nfl.json").write_text(text)
            with self.assertLogs(pickem.log):
                self.assertEqual(pickem.load_rules("nfl"), pickem.DEFAULTS["nfl"])

    def test_impossible_rules_are_refused(self):
        for bad in ((5, 4, ()), (0, 4, ()), (1, 4, (5,))):
            with self.assertRaises(ValueError):
                Rules(*bad)


if __name__ == "__main__":
    unittest.main()
