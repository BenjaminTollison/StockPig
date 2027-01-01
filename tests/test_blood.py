"""The Blood planner must give the same answers as the Python it was written from."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import pickem  # noqa: E402
import score_outcomes  # noqa: E402


def ask(calls: list) -> list[dict]:
    done = subprocess.run(
        ["node", str(ROOT / "tests" / "blood_runner.mjs")],
        input=json.dumps(calls), capture_output=True, text=True, timeout=60,
    )
    if done.returncode:
        raise AssertionError(done.stderr)
    return json.loads(done.stdout)


def make_request(games: pd.DataFrame, league_teams, rules, start, goal, used, bundle) -> dict:
    """``games``: week, game_id, home_id, away_id, home, away, neutral, expected_home, expected_away."""
    return {
        "start_week": start, "goal_week": goal, "last_week": rules.last_week,
        "double_weeks": list(rules.double_weeks), "once_only": rules.once_only,
        "teams": [str(team) for team in sorted(league_teams)], "used": [str(team) for team in used],
        "games": json.loads(games.astype({"game_id": str, "home_id": str, "away_id": str}).to_json(
            orient="records", double_precision=15)),
        "residuals": {
            "paired": bundle.paired_residuals[["home_residual", "away_residual"]].to_numpy().tolist(),
            "all": np.asarray(bundle.all_residuals).tolist(),
        },
    }


def python_chances(games: pd.DataFrame, league_teams, bundle) -> pd.DataFrame:
    home, away = score_outcomes.games_outcomes(games["expected_home"], games["expected_away"], bundle)
    home_win, away_win, tie = score_outcomes.game_probabilities_batch(home, away)
    rows = []
    for i, game in enumerate(games.itertuples()):
        for own, other, place, chance in (
            ("home", "away", "Home", home_win[i]), ("away", "home", "Away", away_win[i]),
        ):
            if getattr(game, own + "_id") in league_teams:
                rows.append({
                    "week": game.week, "team_id": getattr(game, own + "_id"), "team": getattr(game, own),
                    "opponent": getattr(game, other), "location": "Neutral" if game.neutral else place,
                    "game_id": game.game_id, "win_probability": chance + 0.5 * tie[i],
                    "expected_points": getattr(game, "expected_" + own),
                    "opponent_expected_points": getattr(game, "expected_" + other),
                })
    return pd.DataFrame(rows).sort_values(
        ["week", "win_probability", "team"], ascending=[True, False, True]
    ).reset_index(drop=True)


def made_up_season(rng):
    """A small season with many equal chances, byes and teams from outside the league."""
    weeks = int(rng.integers(1, 7))
    teams = [f"T{n}" for n in range(int(rng.integers(6, 15)))]
    league = [team for team in teams if rng.random() < 0.85]
    games = []
    for week in range(1, weeks + 1):
        order = rng.permutation(teams)
        for i in range(0, len(order) - 1, 2):
            if rng.random() < 0.85:
                games.append((
                    week, f"g{week}-{i}", order[i], order[i + 1], f"Team {order[i]} \"é\"", f"Team {order[i + 1]} \"é\"",
                    bool(rng.random() < 0.1), float(rng.choice([10, 17.5, 24, 31.25, 60])), float(rng.choice([10, 17.5, 24, 31.25])),
                ))
    games = pd.DataFrame(games, columns=[
        "week", "game_id", "home_id", "away_id", "home", "away", "neutral", "expected_home", "expected_away",
    ])
    errors = rng.normal(0, 9, (int(rng.choice([3, 19, 20, 60])), 2)).round(1)
    bundle = SimpleNamespace(
        paired_residuals=pd.DataFrame(errors, columns=["home_residual", "away_residual"]),
        all_residuals=errors.ravel(),
    )
    rules = pickem.Rules(1, weeks, tuple(w for w in range(1, weeks + 1) if rng.random() < 0.3), bool(rng.random() < 0.8))
    start = int(rng.integers(1, weeks + 1))
    used = [team for team in league if rng.random() < 0.15]
    return games, league, rules, start, int(rng.integers(start, weeks + 1)), used, bundle


@unittest.skipUnless(shutil.which("node"), "node runs the WebAssembly file")
class BloodPlannerTests(unittest.TestCase):
    def assert_same_plan(self, reply, chances, rules, start, end, used):
        try:
            survival, plan = pickem.optimize_plan(chances, rules, start, end, set(used))
        except ValueError:
            self.assertIsNone(reply)
            return False
        found = [(week["week"], tuple(pick["team_id"] for pick in week["picks"])) for week in reply["weeks"]]
        self.assertEqual(found, [(w, tuple(map(str, p))) for w, p in plan])
        self.assertAlmostEqual(reply["survival"], survival, places=12)
        self.assertAlmostEqual(reply["weeks"][-1]["cumulative_survival"], survival, places=12)
        return True

    def test_same_answers_on_made_up_seasons(self):
        rng = np.random.default_rng(11)
        seasons = [s for s in (made_up_season(rng) for _ in range(300)) if len(s[0]) and s[1]]
        replies = ask([["stockpig_plan", make_request(*season)] for season in seasons])
        solved = 0
        for (games, league, rules, start, goal, used, bundle), answer in zip(seasons, replies):
            self.assertTrue(answer["reply"]["ok"], answer["reply"])
            data = answer["reply"]["data"]
            chances = python_chances(games, league, bundle) if games[["home_id", "away_id"]].isin(league).any(axis=None) else None
            if chances is None:
                self.assertEqual(data["probabilities"], [])
                continue
            found = pd.DataFrame(data["probabilities"])
            for column in ("week", "team_id", "team", "opponent", "location", "game_id"):
                self.assertEqual(found[column].tolist(), chances[column].tolist(), column)
            for column in ("win_probability", "expected_points", "opponent_expected_points"):
                np.testing.assert_allclose(found[column], chances[column], rtol=0, atol=1e-15)
            solved += self.assert_same_plan(data["season"], chances, rules, start, rules.last_week, used)
            self.assert_same_plan(data["goal"], chances, rules, start, goal, used)
        self.assertGreater(solved, 100)
        self.assertLess(solved, len(seasons))

    def test_same_score_distributions(self):
        rng = np.random.default_rng(3)
        calls, expected = [], []
        for count in (4, 19, 20, 70, 810):
            errors = rng.normal(0, 10, (count, 2))
            # Halves check that both round to the nearest even number.
            errors[: count // 2] = np.round(errors[: count // 2] * 2) / 2
            bundle = SimpleNamespace(
                paired_residuals=pd.DataFrame(errors, columns=["home_residual", "away_residual"]),
                all_residuals=errors.ravel(),
            )
            for home, away in ((24.0, 17.5), (3.0, 41.25)):
                calls.append(["stockpig_game", {
                    "expected_home": home, "expected_away": away,
                    "residuals": {"paired": errors.tolist(), "all": errors.ravel().tolist()},
                }])
                expected.append((home, away, score_outcomes.game_outcomes(home, away, bundle)))
        for (home, away, outcomes), answer in zip(expected, ask(calls)):
            data = answer["reply"]["data"]
            home_win, away_win, tie = score_outcomes.game_probabilities(*outcomes)
            for side, expected_points, chance, scores, place in (
                ("home", home, home_win, outcomes[0], 1), ("away", away, away_win, outcomes[1], 2),
            ):
                self.assertAlmostEqual(data[side]["win_probability"], chance + 0.5 * tie, places=14)
                self.assertEqual(data[side]["expected"], expected_points)
                self.assertEqual(data[side]["p10"], score_outcomes.score_percentile(scores, 10))
                self.assertEqual(data[side]["p90"], score_outcomes.score_percentile(scores, 90))
                reference = score_outcomes.score_distribution(scores)
                bars = [(bar[0], bar[place]) for bar in data["scores"] if bar[place]]
                self.assertEqual([score for score, _ in bars], reference["Score"].tolist())
                np.testing.assert_allclose([p for _, p in bars], reference["Probability"], atol=1e-15)
            home_scores, away_scores = (np.asarray(side, dtype=int) for side in outcomes)
            for name, values in (("margin", home_scores - away_scores), ("total", home_scores + away_scores)):
                listed, counts = np.unique(values, return_counts=True)
                self.assertEqual([value for value, _ in data[name]["chances"]], listed.tolist())
                np.testing.assert_allclose([p for _, p in data[name]["chances"]], counts / values.size, atol=1e-15)
                for percent in (10, 90):
                    self.assertEqual(data[name][f"p{percent}"], np.percentile(values, percent, method="inverted_cdf"))
            ahead = sum(p for value, p in data["margin"]["chances"] if value > 0)
            self.assertAlmostEqual(ahead + 0.5 * tie, data["home"]["win_probability"], places=12)

    def test_neutral_games_and_many_games_at_once(self):
        """At a neutral site each pair of errors counts both ways round; a whole season is one call."""
        rng = np.random.default_rng(11)
        errors = np.round(rng.normal(0, 10, (9000, 2)) * 2) / 2
        games = [(24.0, 17.5, 0, False), (24.0, 17.5, 0, True), (3.0, 41.25, 20, False), (20.0, 20.0, 777, True), (31.5, 30.5, 9000, True)]
        residuals = {"paired": errors.tolist(), "all": []}
        singles = [["stockpig_game", {"expected_home": home, "expected_away": away, "both_ways": both, "residuals": {"paired": errors[: past or None].tolist(), "all": []}}]
                   for home, away, past, both in games]
        *alone, together = ask([*singles, ["stockpig_outcomes", {"residuals": residuals, "games": games}]])
        for (home, away, past, both), single, chances in zip(games, alone, together["reply"]["data"], strict=True):
            used = errors[: past or None]
            used = np.vstack([used, used[:, ::-1]]) if both else used
            bundle = SimpleNamespace(paired_residuals=pd.DataFrame(used, columns=["home_residual", "away_residual"]), all_residuals=used.ravel())
            outcomes = score_outcomes.game_outcomes(home, away, bundle)
            home_win, away_win, tie = score_outcomes.game_probabilities(*outcomes)
            np.testing.assert_allclose(chances, [home_win + 0.5 * tie, away_win + 0.5 * tie], atol=1e-14)
            data = single["reply"]["data"]
            self.assertEqual(chances, [data["home"]["win_probability"], data["away"]["win_probability"]])
            self.assertEqual(data["home"]["p90"], score_outcomes.score_percentile(outcomes[0], 90))

    def test_far_more_errors_than_any_setting_gives(self):
        """Learning from 2018 gives about 900 errors a season: 100 seasons still work, and quickly."""
        errors = np.random.default_rng(5).normal(0, 10, (90_000, 2)).round(2).tolist()
        season = [[20 + n % 15, 22, 0, n % 9 == 0] for n in range(900)]
        request = {**make_request(*made_up_season(np.random.default_rng(1))), "residuals": {"paired": errors, "all": []}}
        answers = ask([["stockpig_outcomes", {"residuals": request["residuals"], "games": season}], ["stockpig_plan", request]])
        for answer in answers:
            self.assertTrue(answer["reply"]["ok"])
            self.assertLess(answer["ms"], 5000)
        broken = {"residuals": {"paired": errors[:50], "all": []}, "games": [[20, 21, 51, False]]}
        self.assertFalse(ask([["stockpig_outcomes", broken]])[0]["reply"]["ok"])

    def test_hardest_rules_stay_quick(self):
        """Even chances everywhere: the most ties, and two-pick weeks that want both sides of a game."""
        rng = np.random.default_rng(8)
        teams = [f"T{n:02}" for n in range(32)]
        games = []
        for week in range(1, 19):
            order = rng.permutation(teams)
            games += [(week, f"{week}-{i}", order[i], order[i + 1], order[i], order[i + 1], False, 20.0, 20.0) for i in range(0, 32, 2)]
        games = pd.DataFrame(games, columns=[
            "week", "game_id", "home_id", "away_id", "home", "away", "neutral", "expected_home", "expected_away",
        ])
        errors = rng.normal(0, 9, (60, 2))
        bundle = SimpleNamespace(
            paired_residuals=pd.DataFrame(errors, columns=["home_residual", "away_residual"]), all_residuals=errors.ravel(),
        )
        seasons = []
        for spread in (0.0, 14.0):
            uneven = games.assign(expected_home=20 + spread * rng.random(len(games)))
            seasons += [
                (uneven, teams, pickem.Rules(1, 16, tuple(range(1, 17))), 1, 16, [], bundle),
                (uneven, teams, pickem.Rules(1, 18, tuple(range(1, 15))), 1, 18, [], bundle),
                (uneven, teams, pickem.Rules(1, 18, tuple(range(1, 19)), False), 1, 18, [], bundle),
            ]
        answers = ask([["stockpig_plan", make_request(*season)] for season in seasons])
        for (games, league, rules, start, end, used, bundle), answer in zip(seasons, answers):
            chances = python_chances(games, league, bundle)
            self.assertTrue(self.assert_same_plan(answer["reply"]["data"]["season"], chances, rules, start, end, used))
            self.assertLess(answer["ms"], 2000)

    def test_exact_coin_flips_stay_quick(self):
        """A round robin where every team wins exactly half the time: every complete plan ties."""
        teams = [f"T{n:02}" for n in range(32)]
        games = []
        for week in range(1, 17):
            turned = [teams[0], *teams[week:], *teams[1:week]]
            games += [
                (week, f"{week}-{i}", turned[i], turned[31 - i], turned[i], turned[31 - i], False, 20.0, 20.0)
                for i in range(16)
            ]
        games = pd.DataFrame(games, columns=[
            "week", "game_id", "home_id", "away_id", "home", "away", "neutral", "expected_home", "expected_away",
        ])
        errors = np.array([(i, -i) for i in range(-10, 11)], dtype=float)
        bundle = SimpleNamespace(
            paired_residuals=pd.DataFrame(errors, columns=["home_residual", "away_residual"]), all_residuals=errors.ravel(),
        )
        seasons = [
            (games, teams, pickem.Rules(1, 16, tuple(range(1, last + 1))), 1, 16, [], bundle) for last in (16, 15, 12, 8)
        ]
        for (_, league, rules, start, end, used, _), answer in zip(
            seasons, ask([["stockpig_plan", make_request(*season)] for season in seasons])
        ):
            chances = python_chances(games, league, bundle)
            self.assertTrue(self.assert_same_plan(answer["reply"]["data"]["season"], chances, rules, start, end, used))
            self.assertAlmostEqual(answer["reply"]["data"]["season"]["survival"], 0.5 ** (16 + len(rules.double_weeks)))
            self.assertLess(answer["ms"], 2000)

    def test_bad_requests_are_refused_not_crashed(self):
        rng = np.random.default_rng(1)
        good = make_request(*made_up_season(rng))
        bad = [
            "", "{", "[]", "{}", {**good, "teams": []}, {**good, "used": ["nobody"]},
            {**good, "start_week": 9, "goal_week": 2}, {**good, "last_week": 10 ** 9},
            {**good, "residuals": {"paired": [], "all": []}}, {**good, "games": [{"week": 1}]},
            {**good, "games": good["games"] + good["games"][:1]},
            {**good, "games": [{**good["games"][0], "away_id": good["games"][0]["home_id"]}]},
        ]
        answers = ask([*(["stockpig_plan", request] for request in bad), ["stockpig_plan", good]])
        for request, answer in zip(bad, answers):
            self.assertFalse(answer["reply"]["ok"], request)
            self.assertTrue(answer["reply"]["data"]["error"])
        self.assertTrue(answers[-1]["reply"]["ok"])

    def test_wasm_was_built_from_these_sources(self):
        for line in (ROOT / "blood" / "stockpig.wasm.sources").read_text().splitlines():
            digest, name = line.split("  ")
            self.assertEqual(hashlib.sha256((ROOT / "blood" / name).read_bytes()).hexdigest(), digest, name)


if __name__ == "__main__":
    unittest.main()
