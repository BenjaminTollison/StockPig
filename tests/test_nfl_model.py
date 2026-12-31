from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import nfl_model  # noqa: E402

SEASON = 2025
TEAMS = ["OAK", "LV", *[t for t in nfl_model.TEAMS if t != "LV"][:7]]


def made_up_league() -> tuple[pd.DataFrame, pl.DataFrame]:
    """Eight teams, 14 weeks a season. OAK becomes LV in 2022, as real teams have moved."""
    rng = np.random.default_rng(4)
    games, plays = [], []
    for season in nfl_model.seasons_needed(SEASON):
        teams = [t for t in TEAMS if t != ("LV" if season < 2022 else "OAK")]
        for week in range(1, 15):
            order = rng.permutation(teams)
            for home, away in zip(order[:4], order[4:]):
                game = f"{season}_{week:02d}_{away}_{home}"
                played = season < SEASON or week < 12
                home_score, away_score = rng.integers(10, 38, 2)
                games.append({
                    "game_id": game, "season": season, "week": week, "home_team": home,
                    "away_team": away, "location": "Home", "gameday": "2025-01-01",
                    "gametime": "13:00", "stadium": "",
                    "home_score": float(home_score) if played else np.nan,
                    "away_score": float(away_score) if played else np.nan,
                    "spread_line": 1.5, "total_line": 44.5,
                })
                if not played:
                    continue
                for team in (home, away):
                    for _ in range(20):
                        passed = float(rng.random() < 0.6)
                        plays.append({
                            "game_id": game, "posteam": nfl_model.MOVED.get(team, team),
                            "epa": float(rng.normal()), "pass": passed, "rush": 1 - passed,
                            "sack": passed * float(rng.random() < 0.1),
                            "interception": float(rng.random() < 0.03), "fumble_lost": 0.0,
                            "two_point_attempt": 0.0,
                        })
    return pd.DataFrame(games), pl.DataFrame(plays)


class ForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.games, cls.plays = made_up_league()
        cls.result = nfl_model.forecast(cls.games, cls.plays, SEASON, 9)

    def test_nothing_from_the_chosen_week_on_is_used(self):
        games = self.games.copy()
        late = (games["season"] == SEASON) & (games["week"] >= 9)
        games.loc[late, ["home_score", "away_score"]] = 99.0
        ids = set(games.loc[late, "game_id"])
        plays = self.plays.with_columns(
            pl.when(pl.col("game_id").is_in(ids)).then(50.0).otherwise(pl.col("epa")).alias("epa")
        )
        changed = nfl_model.forecast(games, plays, SEASON, 9)
        columns = ["expected_home", "expected_away", "home_win", "home_low", "home_high"]
        pd.testing.assert_frame_equal(changed.games[columns], self.result.games[columns])
        pd.testing.assert_frame_equal(changed.team_stats, self.result.team_stats)
        pd.testing.assert_frame_equal(changed.tested, self.result.tested)

    def test_each_past_prediction_ignores_its_own_and_later_weeks(self):
        games = self.games.copy()
        late = (games["season"] == SEASON) & (games["week"] >= 5)
        games.loc[late, "home_score"] += 30
        changed = nfl_model.forecast(games, self.plays, SEASON, 9).tested
        same = ~((changed["season"] == SEASON) & (changed["week"] > 5))
        for column in ("expected_home", "expected_away", "average_home"):
            np.testing.assert_array_equal(changed[same][column], self.result.tested[same][column])

    def test_every_remaining_game_is_predicted(self):
        games = self.result.games
        self.assertEqual(sorted(games["week"].unique()), [9, 10, 11, 12, 13, 14])
        self.assertEqual(len(games), 24)
        np.testing.assert_allclose(games["home_win"] + games["away_win"], 1)
        self.assertTrue((games["home_low"] <= games["home_high"]).all())

    def test_a_pick_plan_can_be_made_from_the_forecast(self):
        import pickem

        chances = nfl_model.pick_chances(self.result.games)
        self.assertEqual(len(chances), 2 * len(self.result.games))
        rules = pickem.Rules(1, 14, (10,))
        survival, plan = pickem.optimize_plan(chances, rules, 9, 14, {"LV"})
        teams = [team for _, picks in plan for team in picks]
        self.assertEqual((len(teams), len(set(teams))), (7, 7))
        self.assertNotIn("LV", teams)
        self.assertGreater(survival, 0)

    def test_season_accuracy_averages_to_the_whole(self):
        seasons = nfl_model.accuracy_by_season(self.result.tested)
        whole = self.result.accuracy.set_index("Prediction")["MAE"]
        self.assertEqual(seasons["Games"].sum(), len(self.result.tested))
        for name in whole.index:
            self.assertAlmostEqual(np.average(seasons[name], weights=seasons["Games"]), whole[name])

    def test_moved_team_keeps_its_history(self):
        rows = nfl_model.team_games(self.games, nfl_model.game_sums(self.plays), SEASON, 9)
        self.assertNotIn("OAK", set(rows["team"]))
        played = rows[rows["points"].notna()]
        self.assertFalse(played[["o_plays", "d_plays"]].isna().any().any())

    def test_recent_form_by_hand(self):
        rows = nfl_model.team_games(self.games, nfl_model.game_sums(self.plays), SEASON, 9)
        offence, defence = nfl_model.recent_form(rows)
        row = rows.index[(rows["season"] == SEASON) & (rows["week"] == 9)][0]
        past = rows[(rows["team"] == rows["team"][row]) & (rows.index < row)].tail(nfl_model.NflTraining().history_games)
        weights = 0.5 ** (np.arange(len(past))[::-1] / nfl_model.NflTraining().half_life_games)
        form = dict(zip(nfl_model.OFFENCE + nfl_model.DEFENCE, [*offence[row], *defence[row]]))
        self.assertAlmostEqual(form["off_epa"], (weights @ past["o_epa"]) / (weights @ past["o_plays"]))
        self.assertAlmostEqual(form["off_points"], np.average(past["points"], weights=weights))
        self.assertAlmostEqual(form["def_sacks"], (weights @ past["d_sacks"]) / (weights @ past["d_passes"]))
        self.assertAlmostEqual(form["def_points"], np.average(past["allowed"], weights=weights))

    def test_ridge_matches_scikit_learn(self):
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler

        rng = np.random.default_rng(1)
        x, y = rng.normal(5, 3, (300, 6)), rng.normal(22, 9, 300)
        z = StandardScaler().fit(x)
        reference = Ridge(nfl_model.RIDGE_PENALTY).fit(z.transform(x), y).predict(z.transform(x))
        np.testing.assert_allclose(nfl_model.Ridge.fit(x, y).predict(x), reference)

    def test_too_little_history_says_so(self):
        with self.assertRaisesRegex(ValueError, "enough NFL history"):
            nfl_model.forecast(self.games[self.games["season"] == SEASON], self.plays, SEASON, 3)

    def test_playoff_rounds_before_and_after_the_season_grew(self):
        names = [nfl_model.week_name(2020, week) for week in (17, 18, 21)]
        self.assertEqual(names, ["Week 17", "Wild Card", "Super Bowl"])
        names = [nfl_model.week_name(2021, week) for week in (18, 19, 22)]
        self.assertEqual(names, ["Week 18", "Wild Card", "Super Bowl"])

    def test_default_week_is_the_first_unfinished_one(self):
        self.assertEqual(nfl_model.default_week(self.games, SEASON), 12)
        self.assertEqual(nfl_model.default_week(self.games, 2024), 14)


if __name__ == "__main__":
    unittest.main()
