from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import stat_processing  # noqa: E402
import team_stats  # noqa: E402

TEAMS = [2, 8, 57, 61, 96, 99]


def made_up_plays() -> pd.DataFrame:
    """Plays with the awkward cases: missing values, no-plays, unplayed and score-only games."""
    rng = np.random.default_rng(5)
    rows, game = [], 0
    for season in (2025, 2026):
        for week in range(1, 11):
            order = rng.permutation(TEAMS)
            for home, away in zip(order[:3], order[3:]):
                game += 1
                played = not (season == 2026 and week > 8)
                scores = rng.integers(0, 50, 2) if played else (np.nan, np.nan)
                for _ in range(25):
                    offence, defence = (home, away) if rng.random() < 0.5 else (away, home)
                    is_pass = rng.random() < 0.5
                    rows.append({
                        "game_id": game, "season": season, "week": week,
                        "homeTeamId": home, "awayTeamId": away,
                        "homeTeamAbbrev": f"T{home}", "awayTeamAbbrev": f"T{away}",
                        "homeScore": scores[0], "awayScore": scores[1],
                        "status_type_completed": played and game % 7 != 0,
                        "pos_team": np.nan if rng.random() < 0.04 else offence,
                        "def_pos_team": np.nan if rng.random() < 0.04 else defence,
                        "EPA": np.nan if rng.random() < 0.1 else rng.normal(),
                        "pass": is_pass, "rush": not is_pass and rng.random() < 0.8,
                        "sack": is_pass and rng.random() < 0.1,
                        "turnover_vec": rng.random() < 0.05,
                        "penalty_no_play": rng.random() < 0.05,
                    })
    return pd.DataFrame(rows)


class TeamStatsTests(unittest.TestCase):
    def test_same_numbers_as_stat_processing(self):
        plays = made_up_plays()
        for data in (plays, plays.drop(columns="penalty_no_play")):
            context = team_stats.make_feature_context(data)
            for team in (*TEAMS, 12345):
                for season, week, games in ((2025, 1, 8), (2025, 4, 8), (2026, 1, 5), (2026, 10, 8), (2026, 10, 40)):
                    for new, reference in (
                        (team_stats.get_team_offense, stat_processing.get_offensive_team_stats_past_n_games),
                        (team_stats.get_team_defense, stat_processing.get_defensive_team_stats_past_n_games),
                    ):
                        expected = reference(team, games, data, season, week)
                        found = new(context, team, season, week, games)
                        self.assertEqual(list(found), list(expected))
                        np.testing.assert_allclose(
                            list(found.values()), list(expected.values()), rtol=1e-12, atol=1e-12
                        )


if __name__ == "__main__":
    unittest.main()
